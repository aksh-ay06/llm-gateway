"""Choose an upstream, retry it, fail over to the next, and (if the app allows) to a fallback model.

Order of candidates: every upstream for the requested model, in config order, then every
upstream for each fallback model. For each candidate:

- skip it if it can't serve the request faithfully, or its circuit is open;
- try it up to `attempts_per_upstream` times, waiting `retry-after` or a jittered backoff;
- don't wait longer than `max_retry_after_s`: move to the next candidate instead;
- stop at once on an error that is the request's own fault (400, 413, 422): every upstream would
  refuse it, and retrying only adds latency.
"""

from __future__ import annotations

import asyncio
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Mapping

from .config import AppConfig, RoutingConfig
from .errors import GatewayError
from .resilience import CircuitBreaker, backoff_delay
from .sse import SSEParser
from .upstreams.base import Completion, StreamHandle, Upstream, UpstreamError

# Failures that say something about the upstream's health. 404 (doesn't have that model) and
# request faults don't open the circuit.
_HEALTH_STATUSES = {None, 401, 403, 408, 409, 429, 500, 502, 503, 504, 529}


@dataclass
class Attempt:
    upstream: str
    model: str
    status: int | None
    kind: str
    message: str
    latency_ms: float
    waited_s: float = 0.0


@dataclass
class RouteInfo:
    upstream: str
    model: str
    model_fallback: bool
    attempts: list[Attempt] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)


class NoRoute(Exception):
    def __init__(self, error: GatewayError, info: RouteInfo):
        super().__init__(error.message)
        self.error = error
        self.info = info


class Router:
    def __init__(self, upstreams: list[Upstream], routing: RoutingConfig,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
                 rng: random.Random | None = None):
        self.upstreams = [u for u in upstreams if u.cfg.enabled]
        self.routing = routing
        self.clock = clock
        self.sleep = sleep
        self.rng = rng or random.Random()
        self.breakers = {u.name: CircuitBreaker(routing.breaker.failure_threshold, routing.breaker.cooldown_s, clock)
                         for u in self.upstreams}

    def models_for(self, model: str, app: AppConfig) -> list[str]:
        chain = [model]
        if app.allow_model_fallback:
            chain += [m for m in self.routing.model_fallbacks.get(model, []) if app.allows_model(m)]
        return chain

    async def create(self, body: dict[str, Any], headers: Mapping[str, str], app: AppConfig, *,
                     pin: str | None = None, model_fallback: bool = True) -> tuple[Completion, RouteInfo]:
        return await self._route(body, headers, app, stream=False, pin=pin, model_fallback=model_fallback)

    async def open_stream(self, body: dict[str, Any], headers: Mapping[str, str], app: AppConfig, *,
                          pin: str | None = None, model_fallback: bool = True) -> tuple[StreamHandle, RouteInfo]:
        return await self._route(body, headers, app, stream=True, pin=pin, model_fallback=model_fallback)

    async def count_tokens(self, body: dict[str, Any], headers: Mapping[str, str]) -> tuple[bytes, dict[str, str], str]:
        last: UpstreamError | None = None
        for up in self.upstreams:
            if up.cfg.kind != "anthropic" or up.ineligible_reason(body) or not self.breakers[up.name].allow():
                continue
            try:
                _, content, hdrs = await up.count_tokens(body, headers)
                self.breakers[up.name].release_probe()
                return content, hdrs, up.name
            except UpstreamError as e:
                self.breakers[up.name].release_probe()
                if not e.failover:
                    raise GatewayError(e.status or 502, e.message, error_type=e.error_type()) from e
                last = e
        msg = last.message if last else "no upstream can count tokens for this request"
        raise GatewayError(502 if last else 503, msg, retryable=last is not None)

    def report_stream_failure(self, upstream: str) -> None:
        """A stream that opened fine and then broke counts against the upstream's health."""
        b = self.breakers.get(upstream)
        if b:
            b.record_failure()

    async def _route(self, body: dict[str, Any], headers: Mapping[str, str], app: AppConfig, stream: bool,
                     pin: str | None = None, model_fallback: bool = True):
        """`pin`: try only this upstream (a thread lives on the upstream that created it)."""
        requested = body["model"]
        info = RouteInfo(upstream="", model=requested, model_fallback=False)
        last: UpstreamError | None = None
        tried_any = False
        models = self.models_for(requested, app) if model_fallback else [requested]
        upstreams = [u for u in self.upstreams if u.name == pin] if pin else self.upstreams
        for model in models:
            candidate_body = body if model == requested else {**body, "model": model}
            for up in upstreams:
                key = f"{up.name}/{model}"
                reason = up.ineligible_reason(candidate_body)
                if reason:
                    info.skipped[key] = reason
                    continue
                breaker = self.breakers[up.name]
                if not breaker.allow():
                    info.skipped[key] = f"circuit open, retry in {breaker.retry_in():.1f}s"
                    continue
                tried_any = True
                for attempt in range(self.routing.attempts_per_upstream):
                    t0 = self.clock()
                    try:
                        result = await (self._open_stream(up, candidate_body, headers) if stream
                                        else up.create(candidate_body, headers))
                    except UpstreamError as e:
                        last = e
                        rec = Attempt(up.name, model, e.status, e.kind, e.message, (self.clock() - t0) * 1000)
                        info.attempts.append(rec)
                        if not e.failover and not e.retryable:
                            breaker.release_probe()
                            raise NoRoute(_client_error(e), info) from e
                        if e.status in _HEALTH_STATUSES or e.kind in ("connect", "timeout", "protocol", "stream"):
                            breaker.record_failure()
                        else:
                            breaker.release_probe()
                        if not e.retryable or attempt + 1 >= self.routing.attempts_per_upstream:
                            break
                        if not breaker.allow():  # this failure just opened the circuit
                            break
                        if e.retry_after is not None:
                            if e.retry_after > self.routing.max_retry_after_s:
                                break  # don't wait: the next upstream may answer now
                            wait = e.retry_after
                        else:
                            wait = backoff_delay(attempt, self.routing.backoff_base_s, self.routing.backoff_max_s, self.rng)
                        rec.waited_s = wait
                        if wait > 0:
                            await self.sleep(wait)
                        continue
                    except BaseException:
                        # Cancelled (client went away) or a bug: free a half-open probe slot, or
                        # this upstream would be skipped forever.
                        breaker.release_probe()
                        raise
                    breaker.record_success()
                    info.upstream, info.model, info.model_fallback = up.name, model, model != requested
                    return result, info
        raise NoRoute(self._exhausted(requested, last, tried_any, info), info)

    async def _open_stream(self, up: Upstream, body: dict[str, Any], headers: Mapping[str, str]) -> StreamHandle:
        """Open a stream and read up to its first event before committing to this upstream.

        An overloaded API can answer 200 and then send an `error` event first. Until a byte goes
        to the client that is still a failure we can fail over from.
        """
        handle = await up.stream(body, headers)
        parser = SSEParser()
        buffered: list[bytes] = []
        it = handle.chunks.__aiter__()
        try:
            while True:
                try:
                    chunk = await it.__anext__()
                except StopAsyncIteration:
                    await handle.close()
                    raise UpstreamError(up.name, None, "stream ended before any event", retryable=True,
                                        failover=True, kind="stream")
                buffered.append(chunk)
                events = parser.feed(chunk)
                if events:
                    break
        except BaseException:
            await handle.close()
            raise
        event, data = events[0]
        if event == "error":
            await handle.close()
            err = UpstreamError(up.name, 529, "upstream sent an error event before the stream began",
                                body=data.encode(), retryable=True, failover=True, kind="stream")
            if '"overloaded_error"' not in data:
                err.status = 500
            raise err

        async def replay():
            for b in buffered:
                yield b
            async for c in it:
                yield c

        return StreamHandle(replay(), handle.headers, handle.close, handle.upstream_model)

    def _exhausted(self, model: str, last: UpstreamError | None, tried_any: bool, info: RouteInfo) -> GatewayError:
        if not tried_any:
            if any("circuit open" in r for r in info.skipped.values()):
                wait = min((b.retry_in() for b in self.breakers.values() if b.state == CircuitBreaker.OPEN), default=1.0)
                return GatewayError(529, "every upstream for this model is failing; circuits are open",
                                    headers={"retry-after": str(max(1, round(wait)))}, retryable=True)
            reasons = "; ".join(f"{k}: {v}" for k, v in info.skipped.items())
            return GatewayError(404, f"no configured upstream can serve model {model} for this request ({reasons})",
                                retryable=False)
        assert last is not None
        if last.status in (401, 403):
            return GatewayError(502, f"upstream {last.upstream} rejected the gateway's credential", retryable=False)
        if last.status == 404:
            return GatewayError(404, last.message, error_type=last.error_type(), retryable=False)
        if last.status == 429:
            h = {"retry-after": str(max(1, round(last.retry_after)))} if last.retry_after is not None else {}
            return GatewayError(429, last.message, headers=h, retryable=True)
        if last.status == 529:
            return GatewayError(529, last.message, retryable=True)
        if last.kind == "timeout":
            return GatewayError(504, f"upstream timed out: {last.message}", retryable=True)
        if last.status is None:
            return GatewayError(502, last.message, retryable=True)
        return GatewayError(502 if last.status < 500 else last.status, last.message, error_type=last.error_type(), retryable=True)


def _client_error(e: UpstreamError) -> GatewayError:
    """Pass the upstream's own 4xx through: its message tells the client what to fix."""
    # Keep the provider's request-id, so the app can quote it to the provider's support.
    rid = {k: v for k, v in e.headers.items() if k.lower() == "request-id"}
    err = GatewayError(e.status or 400, e.message, error_type=e.error_type(), headers=rid, retryable=False)
    err.raw_body = e.body  # type: ignore[attr-defined]
    return err

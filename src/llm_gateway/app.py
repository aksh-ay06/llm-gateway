"""The gateway's HTTP app.

Request path for `POST /v1/messages`:

    auth -> validate -> model allowed? -> rate limit -> prompt registry -> exact cache ->
    semantic cache -> budget reservation -> router (retries, failover) -> cost -> settle budget ->
    cache write -> ledger, metrics, trace

Streams are passed through as they arrive and parsed on the side, so a streamed answer is costed,
cached and logged like any other. If the client disconnects or the upstream breaks mid-stream,
the budget is still settled with whatever usage arrived.
"""

from __future__ import annotations

import asyncio
import copy
import hashlib
import json
import logging
import time
import uuid
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from .budget import BudgetManager, RateLimiter, Reservation
from .cache.embed import HashingEmbedder, SentenceTransformerEmbedder
from .cache.exact import ExactCache
from .cache.policy import exact_key, request_uses_live_tools, response_cacheable, semantic_query_text, semantic_scope
from .cache.semantic import SemanticCache
from .config import AppConfig, GatewayConfig
from .errors import GatewayError, error_body, error_response, sse_error_event
from .ledger import Ledger, UsageRecord, utc_day
from .prompts import PromptRegistry, apply_prompt, fingerprint
from .pricing import PriceTable
from .router import NoRoute, RouteInfo, Router
from .sse import MessageAccumulator, SSEParser, StreamIncomplete, synthesize_stream
from .telemetry import Telemetry
from .upstreams.anthropic import AnthropicUpstream
from .upstreams.base import Upstream, UpstreamError
from .upstreams.openai_compat import OpenAICompatUpstream
from .upstreams.transport import upstream_client

log = logging.getLogger("llm_gateway")

CACHE_MODES = {"default", "bypass", "refresh"}


def usage_tokens(usage: dict[str, Any] | None) -> tuple[int, int, int, int]:
    u = usage or {}

    def n(k: str) -> int:
        try:
            return max(0, int(u.get(k) or 0))
        except (TypeError, ValueError):
            return 0

    return n("input_tokens"), n("output_tokens"), n("cache_read_input_tokens"), n("cache_creation_input_tokens")


@dataclass
class Ctx:
    """Everything known about one request, for headers, the ledger and the trace."""

    request_id: str
    t0: float
    app: AppConfig | None = None
    body: dict[str, Any] = field(default_factory=dict)
    stream: bool = False
    cache: str = "miss"
    prompt: str | None = None
    prompt_version: str | None = None
    similarity: float | None = None
    route: RouteInfo | None = None
    reservation: Reservation | None = None
    span: Any = None
    thread: bool = False  # the request creates or continues a server-side message thread

    def headers(self, **extra: Any) -> dict[str, str]:
        h = {"x-gateway-request-id": self.request_id, "x-gateway-cache": self.cache}
        if self.app:
            h["x-gateway-app"] = self.app.name
        if self.prompt_version:
            h["x-gateway-prompt-version"] = self.prompt_version
        if self.route:
            h["x-gateway-attempts"] = str(len(self.route.attempts) + (1 if self.route.upstream else 0))
            if self.route.upstream:
                h["x-gateway-upstream"] = self.route.upstream
                h["x-gateway-model"] = self.route.model
            if self.route.model_fallback:
                h["x-gateway-model-fallback"] = "true"
        if self.similarity is not None:
            h["x-gateway-similarity"] = f"{self.similarity:.4f}"
        h.update({k: str(v) for k, v in extra.items() if v is not None})
        return h


class Gateway:
    def __init__(self, cfg: GatewayConfig, *, transport: httpx.AsyncBaseTransport | None = None,
                 clock=time.time, monotonic=time.monotonic):
        self.cfg = cfg
        self.clock = clock
        self.monotonic = monotonic
        # One client per upstream, with its own bounded queue (see upstreams/transport.py for why
        # the queue is ours and not httpcore's).
        self.clients = {u.name: upstream_client(cfg.server.upstream_max_connections, transport,
                                             cfg.server.upstream_http) for u in cfg.upstreams}
        self.upstreams: list[Upstream] = [
            (OpenAICompatUpstream if u.kind == "openai_compat" else AnthropicUpstream)(u, self.clients[u.name])
            for u in cfg.upstreams
        ]
        self.router = Router(self.upstreams, cfg.routing)
        # Message threads live on the upstream that created them: reply id -> upstream name.
        self.thread_upstreams: OrderedDict[str, str] = OrderedDict()
        self.max_threads = 100_000
        self.prices = PriceTable(cfg.pricing)
        self.budgets = BudgetManager(cfg.apps, self.prices, clock=clock)
        self.ratelimits = RateLimiter(cfg.apps, clock=monotonic)
        self.exact = ExactCache(cfg.cache.exact.ttl_s, cfg.cache.exact.max_entries)
        sem = cfg.cache.semantic
        self.embedder = (SentenceTransformerEmbedder(sem.embedder_model) if sem.embedder == "sentence-transformers"
                         else HashingEmbedder(sem.dims))
        self.semantic = SemanticCache(self.embedder, sem.ttl_s, sem.max_entries_per_scope)
        self.prompts = PromptRegistry(cfg.prompts_dir, cfg.prompts)
        self.ledger = Ledger(cfg.server.ledger_path, cfg.server.log_path)
        self.telemetry = Telemetry(cfg.server.service_name, cfg.server.otlp_endpoint)
        self.telemetry.bind_gateway(self)
        self._apps_by_hash: dict[str, AppConfig] = {}
        self.refresh_keys()

    def refresh_keys(self) -> None:
        for problem in self.cfg.check_runtime_keys():
            log.warning(problem)
        self._apps_by_hash = {h: a for a in self.cfg.apps if (h := a.key_hash())}

    async def start(self) -> None:
        self.ledger.start()
        today = utc_day(self.clock())
        self.budgets.load_day(today, await asyncio.to_thread(self.ledger.day_totals, today))

    async def stop(self) -> None:
        await self.ledger.close()
        for c in self.clients.values():
            await c.aclose()
        self.telemetry.shutdown()

    # --- auth ----------------------------------------------------------------------------------

    def authenticate(self, request: Request) -> AppConfig:
        key = request.headers.get("x-api-key")
        if not key:
            auth = request.headers.get("authorization", "")
            if auth.lower().startswith("bearer "):
                key = auth[7:].strip()
        if not key:
            raise GatewayError(401, "missing gateway key: send it as x-api-key (ANTHROPIC_API_KEY in the SDK)", retryable=False)
        app = self._apps_by_hash.get(hashlib.sha256(key.encode()).hexdigest())
        if app is None:
            raise GatewayError(401, "invalid gateway key", retryable=False)
        return app

    def check_admin(self, request: Request) -> None:
        env = self.cfg.server.admin_key_env
        if not env:
            return
        import os

        expected = os.environ.get(env)
        given = request.headers.get("x-api-key") or request.headers.get("authorization", "").removeprefix("Bearer ").strip()
        if not expected or not given or not _consteq(given, expected):
            raise GatewayError(401, "admin key required", retryable=False)

    # --- the main path -------------------------------------------------------------------------

    async def messages(self, request: Request) -> Response:
        ctx = Ctx(request_id=f"gw_{uuid.uuid4().hex[:24]}", t0=self.monotonic())
        with self.telemetry.span("gateway.request", ctx) as span:
            try:
                return await self._messages(request, ctx, span)
            except GatewayError as e:
                return self._fail(ctx, e, span)
            except NoRoute as e:
                ctx.route = e.info
                return self._fail(ctx, e.error, span)

    async def _messages(self, request: Request, ctx: Ctx, span) -> Response:
        app = ctx.app = self.authenticate(request)
        body = ctx.body = await self._read_json(request)
        model = body.get("model")
        if not isinstance(model, str) or not model:
            raise GatewayError(400, "model: a model ID string is required")
        thread = body.get("thread")
        ctx.thread = thread is not None
        continue_from = None
        if isinstance(thread, dict) and thread.get("type") == "continue":
            continue_from = thread.get("previous_message_id")
            if not isinstance(continue_from, str) or not continue_from:
                raise GatewayError(400, "thread.previous_message_id: a message ID string is required")
        # A thread `continue` sends only what the server lacks, which may be nothing (after pause_turn).
        if not isinstance(body.get("messages"), list) or (not body["messages"] and continue_from is None):
            raise GatewayError(400, "messages: a non-empty list is required")
        stream = body.get("stream", False)
        if not isinstance(stream, bool):
            raise GatewayError(400, "stream: must be true or false")
        ctx.stream = stream
        if not app.allows_model(model):
            raise GatewayError(403, f"app {app.name} may not use model {model}", retryable=False)
        self.ratelimits.check(app.name)

        # Prompt registry
        prompt_header = request.headers.get("x-gateway-prompt")
        if prompt_header and continue_from is None:  # a continue may not resend `system`: the thread holds it
            sticky = request.headers.get("x-gateway-prompt-key") or (body.get("metadata") or {}).get("user_id")
            pv = self.prompts.resolve(prompt_header, sticky)
            body = ctx.body = apply_prompt(body, pv)
            ctx.prompt, ctx.prompt_version = pv.name, f"{pv.version}:{pv.sha}"
        else:
            ctx.prompt_version = fingerprint(body.get("system"))

        headers = dict(request.headers)
        mode = request.headers.get("x-gateway-cache", "default").strip().lower()
        if mode not in CACHE_MODES:
            raise GatewayError(400, f"x-gateway-cache must be one of {sorted(CACHE_MODES)}")
        # Threaded requests are never cached: a continue depends on state the API holds, and a reply
        # served from the cache has an id the API has no thread for.
        live = request_uses_live_tools(body) or ctx.thread
        use_exact = self.cfg.cache.exact.enabled and app.cache.exact and not live
        use_sem = self.cfg.cache.semantic.enabled and app.cache.semantic and not live
        if mode == "bypass" or (not use_exact and not use_sem):
            ctx.cache = "bypass" if mode == "bypass" else "off"
        ekey = exact_key(app.name, body, headers) if use_exact else None
        qtext = semantic_query_text(body) if use_sem else None
        scope = semantic_scope(app.name, body, headers) if qtext else None
        qvec = None

        if mode == "default":
            with self.telemetry.span("gateway.cache_lookup", ctx) as cs:
                if ekey:
                    entry = self.exact.get(ekey)
                    if entry:
                        ctx.cache = "exact"
                        cs.set_attribute("gateway.cache", "exact")
                        return self._serve_cached(ctx, entry.message, entry.cost_usd)
                if qtext and scope:
                    qvec = await self._embed(qtext)
                    threshold = app.cache.semantic_threshold or self.cfg.cache.semantic.threshold
                    hit = self.semantic.lookup(scope, qtext, threshold, vec=qvec)
                    if hit:
                        ctx.cache, ctx.similarity = "semantic", hit.similarity
                        cs.set_attribute("gateway.cache", "semantic")
                        return self._serve_cached(ctx, hit.message, hit.cost_usd)

        ctx.reservation = self.budgets.admit(app.name, body, model)

        async def store(message: dict[str, Any], cost: float | None) -> None:
            if mode == "bypass" or not response_cacheable(message):
                return
            if ekey:
                self.exact.put(ekey, message, cost, ctx.route.upstream if ctx.route else None)
            if qtext and scope:
                vec = qvec if qvec is not None else await self._embed(qtext)
                self.semantic.add(scope, qtext, message, cost, vec=vec)

        # A continue goes to the upstream holding its thread. A thread is created on one model, so
        # threaded requests never fall back to another one.
        route_opts = {"pin": self.thread_upstreams.get(continue_from) if continue_from else None,
                      "model_fallback": not ctx.thread}
        try:
            if not stream:
                with self.telemetry.span("gateway.upstream", ctx):
                    completion, ctx.route = await self._route_thread_aware(
                        self.router.create, body, headers, app, route_opts)
                message = completion.message
                cost = self._finish(ctx, message)
                self._remember_thread(ctx, message)
                await store(message, cost)
                return JSONResponse(message, headers={**completion.headers,
                                                      **ctx.headers(**{"x-gateway-cost-usd": _fmt(cost)})})
            with self.telemetry.span("gateway.upstream", ctx):
                handle, ctx.route = await self._route_thread_aware(
                    self.router.open_stream, body, headers, app, route_opts)
        except BaseException:
            if ctx.reservation:
                self.budgets.release(ctx.reservation)
            raise
        return StreamingResponse(self._relay(ctx, handle, store), media_type="text/event-stream",
                                 headers={**handle.headers, **ctx.headers(), "cache-control": "no-cache"})

    async def _route_thread_aware(self, call, body, headers, app, opts):
        try:
            return await call(body, headers, app, **opts)
        except NoRoute as e:
            if opts["pin"] and getattr(e.error, "raw_body", None) is None:
                # The upstream holding the thread can't answer. Say the thread is gone: the SDK then
                # replays the whole conversation as a new thread, which any upstream can take.
                err = GatewayError(404, f"the upstream holding this thread ({opts['pin']}) is unavailable: "
                                        f"{e.error.message}; replay the conversation as a new thread",
                                   details={"error_code": "thread_not_found"}, retryable=False)
                raise NoRoute(err, e.info) from e
            raise

    def _remember_thread(self, ctx: Ctx, message: dict[str, Any]) -> None:
        mid = message.get("id")
        if not ctx.thread or not isinstance(mid, str) or not ctx.route or not ctx.route.upstream:
            return
        self.thread_upstreams[mid] = ctx.route.upstream
        self.thread_upstreams.move_to_end(mid)
        while len(self.thread_upstreams) > self.max_threads:
            self.thread_upstreams.popitem(last=False)

    async def _relay(self, ctx: Ctx, handle, store) -> AsyncIterator[bytes]:
        parser, acc = SSEParser(), MessageAccumulator()
        ttft: float | None = None
        ctx.span = self.telemetry.start_span("gateway.stream", ctx.span)
        outcome = "ok"
        try:
            async for chunk in handle.chunks:
                for ev, data in parser.feed(chunk):
                    acc.add(ev, data)
                    if ttft is None and ev == "content_block_delta":
                        ttft = (self.monotonic() - ctx.t0) * 1000
                yield chunk
            for ev, data in parser.flush():
                acc.add(ev, data)
        except UpstreamError as e:
            outcome = "upstream_broke"
            self.router.report_stream_failure(e.upstream)
            yield sse_error_event("api_error" if e.status != 529 else "overloaded_error",
                                  f"upstream {e.upstream} failed mid-stream: {e.message}")
        except (asyncio.CancelledError, GeneratorExit):
            outcome = "client_disconnected"
            raise
        except Exception as e:  # anything else from the upstream connection
            outcome = "upstream_broke"
            log.warning("stream relay failed: %r", e)
            if ctx.route and ctx.route.upstream:
                self.router.report_stream_failure(ctx.route.upstream)
            yield sse_error_event("api_error", f"stream from upstream failed: {e.__class__.__name__}")
        finally:
            await _quietly(handle.close())
            try:
                message = acc.result()
            except StreamIncomplete:
                message = None
            if message is not None and outcome == "ok":
                cost = self._finish(ctx, message, ttft=ttft)
                self._remember_thread(ctx, message)
                if acc.json_ok:
                    await _quietly(store(message, cost))
            else:
                # Settle with whatever usage arrived; an incomplete answer is never cached.
                partial = acc.message or {"usage": {}}
                if outcome == "ok":
                    outcome = "incomplete"
                # 499: the client closed the connection (nginx's convention).
                self._finish(ctx, partial, ttft=ttft, status=499 if outcome == "client_disconnected" else 502,
                             error_type=outcome)
            ctx.span.end()

    def _finish(self, ctx: Ctx, message: dict[str, Any], *, ttft: float | None = None, status: int = 200,
                error_type: str | None = None) -> float | None:
        assert ctx.app is not None
        model = message.get("model") or (ctx.route.model if ctx.route else ctx.body.get("model"))
        usage = message.get("usage") or {}
        inp, out, cr, cw = usage_tokens(usage)
        cost = self.prices.cost(str(model), usage) if usage else 0.0
        if ctx.reservation:
            self.budgets.settle(ctx.reservation, inp + out + cr + cw, cost)
        self._record(ctx, status=status, error_type=error_type, model=model, tokens=(inp, out, cr, cw),
                     cost=cost, ttft=ttft)
        return cost

    def _serve_cached(self, ctx: Ctx, message: dict[str, Any], original_cost: float | None) -> Response:
        message = copy.deepcopy(message)
        source_id = message.get("id")
        message["id"] = f"msg_gwcache_{uuid.uuid4().hex[:20]}"
        self._record(ctx, status=200, model=message.get("model"), tokens=(0, 0, 0, 0), cost=0.0,
                     saved=original_cost, ttft=None)
        headers = ctx.headers(**{"x-gateway-cost-usd": "0", "x-gateway-cache-source-id": source_id,
                                 "x-gateway-saved-usd": _fmt(original_cost)})
        if ctx.stream:
            return StreamingResponse(iter(list(synthesize_stream(message))), media_type="text/event-stream",
                                     headers={**headers, "cache-control": "no-cache"})
        return JSONResponse(message, headers=headers)

    def _fail(self, ctx: Ctx, err: GatewayError, span) -> Response:
        span.set_attribute("error.type", err.error_type)
        if ctx.app is not None:
            self._record(ctx, status=err.status, error_type=err.error_type, model=None, tokens=(0, 0, 0, 0), cost=None)
        raw = getattr(err, "raw_body", None)
        if raw:
            try:
                json.loads(raw)
                return Response(raw, status_code=err.status, media_type="application/json",
                                headers={**err.headers, **ctx.headers()})
            except ValueError:
                pass
        return error_response(err, ctx.request_id, ctx.headers())

    def _record(self, ctx: Ctx, *, status: int, model: Any, tokens: tuple[int, int, int, int], cost: float | None,
                error_type: str | None = None, saved: float | None = None, ttft: float | None = None) -> None:
        assert ctx.app is not None
        r = ctx.route
        rec = UsageRecord(
            id=ctx.request_id, ts=self.clock(), app=ctx.app.name,
            requested_model=str(ctx.body.get("model") or ""), model=str(model) if model else None,
            upstream=r.upstream if r and r.upstream else None, status=status, error_type=error_type,
            stream=ctx.stream, cache=ctx.cache, prompt=ctx.prompt, prompt_version=ctx.prompt_version,
            input_tokens=tokens[0], output_tokens=tokens[1], cache_read_tokens=tokens[2], cache_write_tokens=tokens[3],
            cost_usd=cost, saved_usd=saved, latency_ms=round((self.monotonic() - ctx.t0) * 1000, 2), ttft_ms=ttft,
            attempts=(len(r.attempts) + (1 if r.upstream else 0)) if r else 0,
            failover=bool(r and r.upstream and any(a.upstream != r.upstream for a in r.attempts)),
            model_fallback=bool(r and r.model_fallback), similarity=ctx.similarity,
        )
        self.ledger.record(rec)
        self.telemetry.observe(rec, r, ctx.span)

    async def _embed(self, text: str):
        if getattr(self.embedder, "slow", False):
            return await asyncio.to_thread(self.embedder.embed, text)
        return self.embedder.embed(text)

    async def _read_json(self, request: Request) -> dict[str, Any]:
        limit = self.cfg.server.max_body_bytes
        cl = request.headers.get("content-length")
        if cl and cl.isdigit() and int(cl) > limit:
            raise GatewayError(413, f"request body over {limit} bytes", retryable=False)
        raw = bytearray()
        async for chunk in request.stream():
            raw += chunk
            if len(raw) > limit:
                raise GatewayError(413, f"request body over {limit} bytes", retryable=False)
        try:
            body = json.loads(raw)
        except (ValueError, UnicodeDecodeError):
            raise GatewayError(400, "request body is not valid JSON", retryable=False)
        if not isinstance(body, dict):
            raise GatewayError(400, "request body must be a JSON object", retryable=False)
        return body

    async def count_tokens(self, request: Request) -> Response:
        rid = f"gw_{uuid.uuid4().hex[:24]}"
        try:
            app = self.authenticate(request)
            body = await self._read_json(request)
            if not isinstance(body.get("model"), str) or not app.allows_model(body["model"]):
                raise GatewayError(403 if isinstance(body.get("model"), str) else 400,
                                   f"app {app.name} may not use model {body.get('model')}", retryable=False)
            if request.headers.get("x-gateway-prompt"):
                body = apply_prompt(body, self.prompts.resolve(request.headers["x-gateway-prompt"], None))
            content, hdrs, upstream = await self.router.count_tokens(body, dict(request.headers))
        except GatewayError as e:
            return error_response(e, rid, {"x-gateway-request-id": rid})
        return Response(content, media_type="application/json",
                        headers={**hdrs, "x-gateway-request-id": rid, "x-gateway-upstream": upstream})

    def status(self) -> dict[str, Any]:
        return {
            "upstreams": {u.name: {"kind": u.cfg.kind, "state": self.router.breakers[u.name].state,
                                   "failures": self.router.breakers[u.name].failures,
                                   "times_opened": self.router.breakers[u.name].times_opened,
                                   "retry_in_s": round(self.router.breakers[u.name].retry_in(), 1),
                                   "in_flight": getattr(self.clients[u.name]._transport, "in_flight", None)}
                          for u in self.router.upstreams},
            "budgets": {a.name: self.budgets.snapshot(a.name) for a in self.cfg.apps},
            "cache": {"exact_entries": len(self.exact), "exact_evictions": self.exact.evictions,
                      "semantic_entries": len(self.semantic), "semantic_guard_rejections": self.semantic.guard_rejections},
            "ledger_write_errors": self.ledger.write_errors,
        }


def _fmt(v: float | None) -> str | None:
    return None if v is None else f"{v:.8f}".rstrip("0").rstrip(".") or "0"


def _consteq(a: str, b: str) -> bool:
    import hmac

    return hmac.compare_digest(a.encode(), b.encode())


async def _quietly(aw) -> None:
    try:
        await aw
    except Exception:  # closing a broken connection can itself fail
        pass


def create_app(cfg: GatewayConfig, **kwargs: Any) -> FastAPI:
    gw = Gateway(cfg, **kwargs)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await gw.start()
        try:
            yield
        finally:
            await gw.stop()

    app = FastAPI(title="LLM Gateway", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.gateway = gw

    @app.exception_handler(StarletteHTTPException)
    async def http_error(_req: Request, exc: StarletteHTTPException):
        status = exc.status_code if exc.status_code in (404, 405) else 400
        return JSONResponse(error_body("not_found_error" if status == 404 else "invalid_request_error",
                                       str(exc.detail)), status_code=status)

    @app.exception_handler(Exception)
    async def unexpected(_req: Request, exc: Exception):  # pragma: no cover - defensive
        log.exception("unhandled error")
        return JSONResponse(error_body("api_error", "internal gateway error"), status_code=500)

    @app.post("/v1/messages")
    async def messages(request: Request) -> Response:
        return await gw.messages(request)

    @app.post("/v1/messages/count_tokens")
    async def count_tokens(request: Request) -> Response:
        return await gw.count_tokens(request)

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok"}

    @app.get("/readyz")
    async def readyz() -> Response:
        st = {n: s["state"] for n, s in gw.status()["upstreams"].items()}
        ok = any(v != "open" for v in st.values())
        return JSONResponse({"ready": ok, "upstreams": st}, status_code=200 if ok else 503)

    @app.get("/admin/status")
    async def admin_status(request: Request) -> Response:
        try:
            gw.check_admin(request)
        except GatewayError as e:
            return error_response(e, None)
        return JSONResponse(gw.status())

    @app.get("/admin/summary")
    async def admin_summary(request: Request, hours: float = 24) -> Response:
        try:
            gw.check_admin(request)
        except GatewayError as e:
            return error_response(e, None)
        await gw.ledger.flush()
        hours = min(max(hours, 0.01), 24 * 90)
        data = await asyncio.to_thread(gw.ledger.summary, gw.clock() - hours * 3600)
        return JSONResponse({**data, **gw.status()})

    @app.get("/admin/prompts")
    async def admin_prompts(request: Request) -> Response:
        try:
            gw.check_admin(request)
        except GatewayError as e:
            return error_response(e, None)
        return JSONResponse(gw.prompts.listing())

    @app.post("/admin/prompts/reload")
    async def admin_reload(request: Request) -> Response:
        try:
            gw.check_admin(request)
            return JSONResponse(gw.prompts.reload())
        except GatewayError as e:
            return error_response(e, None)

    @app.post("/admin/cache/clear")
    async def admin_cache_clear(request: Request) -> Response:
        try:
            gw.check_admin(request)
        except GatewayError as e:
            return error_response(e, None)
        gw.exact.clear()
        gw.semantic.clear()
        return JSONResponse({"cleared": True})

    dashboard = (Path(__file__).parent / "static" / "dashboard.html").read_bytes()

    @app.get("/dashboard")
    async def dashboard_page() -> Response:
        # The page itself holds no data; it asks for the admin key before reading /admin/summary.
        return Response(dashboard, media_type="text/html; charset=utf-8",
                        headers={"cache-control": "no-store", "x-frame-options": "DENY",
                                 "content-security-policy": "default-src 'self'; style-src 'unsafe-inline'; "
                                                            "script-src 'unsafe-inline'; img-src 'self' data:"})

    gw.telemetry.mount(app, gw)
    return app

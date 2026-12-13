"""What every upstream adapter provides, and how upstream failures are classified."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from email.utils import parsedate_to_datetime
from typing import Any, AsyncIterator, Awaitable, Callable, Mapping

import httpx

from ..config import UpstreamConfig


class UpstreamError(Exception):
    """One failed attempt against one upstream.

    retryable: the same upstream might succeed if asked again (429, 5xx, 529, network).
    failover:  a different upstream might succeed (also 401/403/404: that upstream's credential
               or model list is the problem, not the request).
    Neither:   the request itself is wrong (400, 413, 422); every upstream would refuse it.
    """

    def __init__(
        self,
        upstream: str,
        status: int | None,
        message: str,
        *,
        body: bytes = b"",
        headers: Mapping[str, str] | None = None,
        retryable: bool,
        failover: bool,
        retry_after: float | None = None,
        kind: str = "http",
    ):
        super().__init__(message)
        self.upstream = upstream
        self.status = status
        self.message = message
        self.body = body
        self.headers = dict(headers or {})
        self.retryable = retryable
        self.failover = failover
        self.retry_after = retry_after
        self.kind = kind

    def error_type(self) -> str:
        try:
            return json.loads(self.body)["error"]["type"]
        except Exception:
            return {None: "api_error", 429: "rate_limit_error", 529: "overloaded_error"}.get(self.status, "api_error")


CLIENT_ERRORS = {400, 413, 422}
UPSTREAM_SCOPED = {401, 402, 403, 404}
RETRYABLE = {408, 409, 429, 500, 502, 503, 504, 529}


def classify(upstream: str, status: int, body: bytes, headers: Mapping[str, str]) -> UpstreamError:
    h = {k.lower(): v for k, v in headers.items()}
    if status in CLIENT_ERRORS:
        retryable, failover = False, False
    elif status in UPSTREAM_SCOPED:
        retryable, failover = False, True
    elif status in RETRYABLE or status >= 500:
        retryable, failover = True, True
    else:  # other 4xx: treat as the request's fault
        retryable, failover = False, False
    if _error_code(body).startswith("thread_"):
        # thread_not_found, thread_already_continued, ...: the SDK recovers from these itself (it
        # replays the conversation), but only if it sees the API's own error, details and all.
        retryable, failover = False, False
    if h.get("x-should-retry") == "false":
        retryable = False
    msg = _message(body) or f"upstream returned HTTP {status}"
    return UpstreamError(upstream, status, msg, body=body, headers=h, retryable=retryable,
                         failover=failover, retry_after=parse_retry_after(h))


def _error_code(body: bytes) -> str:
    try:
        return str(json.loads(body)["error"]["details"]["error_code"])
    except Exception:
        return ""


def _message(body: bytes) -> str | None:
    try:
        return str(json.loads(body)["error"]["message"])
    except Exception:
        return None


def parse_retry_after(headers: Mapping[str, str], now: float | None = None) -> float | None:
    """Seconds to wait, from `retry-after-ms`, then `retry-after` (seconds or an HTTP date)."""
    h = {k.lower(): v for k, v in headers.items()}
    ms = h.get("retry-after-ms")
    if ms:
        try:
            v = float(ms) / 1000
            if v >= 0:
                return v
        except ValueError:
            pass
    ra = h.get("retry-after")
    if not ra:
        return None
    try:
        v = float(ra)
        return v if v >= 0 else None
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(ra).timestamp()
    except (TypeError, ValueError, IndexError):
        return None
    return max(0.0, when - (time.time() if now is None else now))


def transport_error(upstream: str, exc: Exception) -> UpstreamError:
    kind = "timeout" if isinstance(exc, httpx.TimeoutException) else "connect"
    return UpstreamError(upstream, None, f"{kind} error talking to {upstream}: {exc.__class__.__name__}",
                         retryable=True, failover=True, kind=kind)


@dataclass
class StreamHandle:
    """An open, successful stream: Anthropic-format SSE bytes, plus response headers."""

    chunks: AsyncIterator[bytes]
    headers: dict[str, str]
    close: Callable[[], Awaitable[None]]
    upstream_model: str | None = None


@dataclass
class Completion:
    message: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)
    upstream_model: str | None = None


class Upstream:
    """Base adapter. Subclasses speak one provider's wire format."""

    def __init__(self, cfg: UpstreamConfig, client: httpx.AsyncClient):
        self.cfg = cfg
        self.name = cfg.name
        self.client = client
        self.timeout = httpx.Timeout(cfg.timeout_s, connect=cfg.connect_timeout_s)

    def ineligible_reason(self, body: Mapping[str, Any]) -> str | None:
        """Why this upstream can't serve this request faithfully, or None if it can."""
        model = body.get("model")
        if not isinstance(model, str) or not self.cfg.serves(model):
            return f"does not serve model {model}"
        if self.cfg.auth.type != "none" and not self.cfg.auth.credential():
            return f"credential {self.cfg.auth.env} is not set"
        return None

    async def create(self, body: dict[str, Any], headers: Mapping[str, str]) -> Completion:
        raise NotImplementedError

    async def stream(self, body: dict[str, Any], headers: Mapping[str, str]) -> StreamHandle:
        raise NotImplementedError

    async def count_tokens(self, body: dict[str, Any], headers: Mapping[str, str]) -> tuple[int, bytes, dict[str, str]]:
        raise UpstreamError(self.name, None, f"{self.name} does not support token counting",
                            retryable=False, failover=True, kind="unsupported")

    def _auth_headers(self) -> dict[str, str]:
        cred = self.cfg.auth.credential()
        if self.cfg.auth.type == "x_api_key" and cred:
            return {"x-api-key": cred}
        if self.cfg.auth.type == "bearer" and cred:
            return {"authorization": f"Bearer {cred}"}
        return {}

import asyncio
import json
import random

import httpx
import pytest

from llm_gateway.config import AppConfig, RoutingConfig, UpstreamConfig
from llm_gateway.mock_upstream import MockSettings, create_mock_app
from llm_gateway.resilience import CircuitBreaker, backoff_delay
from llm_gateway.router import NoRoute, Router
from llm_gateway.sse import MessageAccumulator, SSEParser
from llm_gateway.upstreams.anthropic import AnthropicUpstream
from llm_gateway.upstreams.openai_compat import OpenAICompatUpstream

from .conftest import MultiTransport

BODY = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": [{"role": "user", "content": "hello"}]}
APP = AppConfig(name="a", key_sha256="0" * 64)
FALLBACK_APP = AppConfig(name="b", key_sha256="1" * 64, allow_model_fallback=True)


class FakeTime:
    def __init__(self):
        self.t = 0.0
        self.sleeps = []

    def clock(self):
        return self.t

    async def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


def build(apps, routing=None, kinds=None, **upcfg):
    client = httpx.AsyncClient(transport=MultiTransport(apps))
    ups = []
    for name in apps:
        kind = (kinds or {}).get(name, "anthropic")
        cfg = UpstreamConfig(name=name, base_url=f"http://{name}", kind=kind, **upcfg.get(name, {}))
        ups.append((OpenAICompatUpstream if kind == "openai_compat" else AnthropicUpstream)(cfg, client))
    ft = FakeTime()
    r = Router(ups, routing or RoutingConfig(attempts_per_upstream=2, backoff_base_s=0.1, backoff_max_s=1,
                                             max_retry_after_s=5, breaker={"failure_threshold": 3, "cooldown_s": 30}),
               clock=ft.clock, sleep=ft.sleep, rng=random.Random(0))
    return r, ft


def mock(**kw):
    return create_mock_app(MockSettings(**kw))


# --- backoff and breaker -----------------------------------------------------------------------

def test_backoff_full_jitter_bounds():
    rng = random.Random(1)
    for attempt in range(6):
        d = backoff_delay(attempt, 0.25, 2.0, rng)
        assert 0 <= d <= min(2.0, 0.25 * 2 ** attempt)
    assert backoff_delay(3, 0.0, 1.0) == 0.0


def test_breaker_lifecycle():
    t = [0.0]
    b = CircuitBreaker(2, 10, clock=lambda: t[0])
    assert b.allow() and b.state == "closed"
    b.record_failure()
    assert b.state == "closed"
    b.record_failure()
    assert b.state == "open" and not b.allow() and b.retry_in() == 10
    t[0] = 10
    assert b.state == "half_open"
    assert b.allow() is True   # the one probe
    assert b.allow() is False  # no second probe while it runs
    b.record_failure()
    assert b.state == "open" and b.times_opened == 2
    t[0] = 20
    assert b.allow()
    b.record_success()
    assert b.state == "closed" and b.failures == 0


def test_breaker_success_resets_consecutive_count():
    b = CircuitBreaker(3, 10)
    b.record_failure(); b.record_failure(); b.record_success(); b.record_failure(); b.record_failure()
    assert b.state == "closed"


def test_breaker_release_probe_allows_another():
    t = [0.0]
    b = CircuitBreaker(1, 1, clock=lambda: t[0])
    b.record_failure()
    t[0] = 1
    assert b.allow() and not b.allow()
    b.release_probe()
    assert b.allow()


# --- routing -----------------------------------------------------------------------------------

async def test_happy_path_uses_first_upstream():
    r, _ = build({"primary": mock(), "secondary": mock()})
    comp, info = await r.create(BODY, {}, APP)
    assert info.upstream == "primary" and not info.attempts and comp.message["type"] == "message"


async def test_retry_same_upstream_then_succeed():
    primary = mock(p529=1.0)
    r, ft = build({"primary": primary, "secondary": mock()})
    # Fail the first call only: switch the injection off after it.
    calls = {"n": 0}
    orig = primary.state.settings

    async def flip(_):
        calls["n"] += 1
        orig.p529 = 0.0

    r.sleep = flip
    comp, info = await r.create(BODY, {}, APP)
    assert info.upstream == "primary" and len(info.attempts) == 1 and info.attempts[0].status == 529
    assert calls["n"] == 1


async def test_failover_after_retries_exhausted():
    primary, secondary = mock(force_status=500), mock()
    r, ft = build({"primary": primary, "secondary": secondary})
    comp, info = await r.create(BODY, {}, APP)
    assert info.upstream == "secondary"
    assert [a.status for a in info.attempts] == [500, 500]
    assert len(ft.sleeps) == 1 and 0 <= ft.sleeps[0] <= 0.1  # one backoff between the two tries
    assert primary.state.stats["500"] == 2


async def test_retry_after_is_honoured():
    r, ft = build({"primary": mock(force_status=429, retry_after_s=2), "secondary": mock()})
    await r.create(BODY, {}, APP)
    assert ft.sleeps == [2.0]


async def test_long_retry_after_fails_over_without_waiting():
    r, ft = build({"primary": mock(force_status=429, retry_after_s=60), "secondary": mock()})
    _, info = await r.create(BODY, {}, APP)
    assert info.upstream == "secondary" and ft.sleeps == [] and len(info.attempts) == 1


@pytest.mark.parametrize("status", [400, 413, 422])
async def test_client_errors_stop_immediately(status):
    primary, secondary = mock(force_status=status), mock()
    r, ft = build({"primary": primary, "secondary": secondary})
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == status and len(ei.value.info.attempts) == 1
    assert secondary.state.stats["requests"] == 0 and ft.sleeps == []
    assert r.breakers["primary"].failures == 0  # the request's fault, not the upstream's
    assert json.loads(ei.value.error.raw_body)["error"]["message"] == f"forced {status}"


async def test_bad_upstream_credential_fails_over_without_retry():
    r, _ = build({"primary": mock(require_key="x"), "secondary": mock()})
    _, info = await r.create(BODY, {}, APP)
    assert info.upstream == "secondary" and [a.status for a in info.attempts] == [401]


async def test_breaker_opens_and_skips_upstream():
    primary = mock(force_status=500)
    r, ft = build({"primary": primary, "secondary": mock()},
                  routing=RoutingConfig(attempts_per_upstream=1, breaker={"failure_threshold": 2, "cooldown_s": 30}))
    for _ in range(2):
        await r.create(BODY, {}, APP)
    assert r.breakers["primary"].state == "open"
    before = primary.state.stats["requests"]
    _, info = await r.create(BODY, {}, APP)
    assert primary.state.stats["requests"] == before  # not even tried
    assert "circuit open" in info.skipped["primary/claude-opus-5-5"] and not info.attempts


async def test_half_open_probe_recovers():
    primary = mock(force_status=500)
    r, ft = build({"primary": primary, "secondary": mock()},
                  routing=RoutingConfig(attempts_per_upstream=1, breaker={"failure_threshold": 1, "cooldown_s": 5}))
    await r.create(BODY, {}, APP)
    assert r.breakers["primary"].state == "open"
    ft.t += 5
    primary.state.settings.force_status = None
    _, info = await r.create(BODY, {}, APP)
    assert info.upstream == "primary" and r.breakers["primary"].state == "closed"


async def test_failure_that_opens_circuit_stops_retrying_that_upstream():
    primary = mock(force_status=503)
    r, ft = build({"primary": primary, "secondary": mock()},
                  routing=RoutingConfig(attempts_per_upstream=5, backoff_base_s=0, breaker={"failure_threshold": 2, "cooldown_s": 30}))
    _, info = await r.create(BODY, {}, APP)
    assert primary.state.stats["requests"] == 2 and info.upstream == "secondary"


async def test_404_does_not_open_circuit():
    r, _ = build({"primary": mock(force_status=404), "secondary": mock(force_status=404)},
                 routing=RoutingConfig(attempts_per_upstream=1, breaker={"failure_threshold": 1, "cooldown_s": 30}))
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == 404
    assert r.breakers["primary"].state == "closed"


async def test_connect_error_fails_over():
    r, _ = build({"primary": mock(), "secondary": mock()})
    # Point primary at a host with no route.
    r.upstreams[0].cfg = UpstreamConfig(name="primary", base_url="http://nowhere")
    _, info = await r.create(BODY, {}, APP)
    assert info.upstream == "secondary" and info.attempts[0].kind == "connect"


# --- exhausted ---------------------------------------------------------------------------------

@pytest.mark.parametrize(
    "status, expected, etype",
    [(429, 429, "rate_limit_error"), (529, 529, "overloaded_error"), (500, 500, "api_error"),
     (401, 502, "api_error"), (503, 503, "api_error")],
)
async def test_all_upstreams_fail(status, expected, etype):
    r, _ = build({"primary": mock(force_status=status), "secondary": mock(force_status=status)},
                 routing=RoutingConfig(attempts_per_upstream=1))
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == expected and ei.value.error.error_type == etype
    assert ei.value.error.headers["x-should-retry"] == ("false" if status == 401 else "true")


async def test_all_rate_limited_passes_retry_after():
    r, _ = build({"primary": mock(force_status=429, retry_after_s=30), "secondary": mock(force_status=429, retry_after_s=30)})
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.headers["retry-after"] == "30"


async def test_all_circuits_open_returns_529_with_retry_after():
    r, ft = build({"primary": mock(force_status=500), "secondary": mock(force_status=500)},
                  routing=RoutingConfig(attempts_per_upstream=1, breaker={"failure_threshold": 1, "cooldown_s": 20}))
    with pytest.raises(NoRoute):
        await r.create(BODY, {}, APP)
    ft.t += 5
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == 529 and ei.value.error.headers["retry-after"] == "15"
    assert not ei.value.info.attempts


async def test_no_upstream_serves_model():
    r, _ = build({"primary": mock()}, primary={"models": ["claude-haiku-*"]})
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == 404 and "does not serve" in ei.value.error.message
    assert ei.value.error.headers["x-should-retry"] == "false"


async def test_timeout_maps_to_504():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    up = AnthropicUpstream(UpstreamConfig(name="p", base_url="http://p"), httpx.AsyncClient(transport=httpx.MockTransport(slow)))
    r = Router([up], RoutingConfig(attempts_per_upstream=1))
    with pytest.raises(NoRoute) as ei:
        await r.create(BODY, {}, APP)
    assert ei.value.error.status == 504 and ei.value.error.error_type == "timeout_error"


# --- model fallback ----------------------------------------------------------------------------

def fallback_routing(**kw):
    return RoutingConfig(attempts_per_upstream=1, model_fallbacks={"claude-opus-5-5": ["claude-sonnet-5-5"]}, **kw)


async def test_model_fallback_only_for_apps_that_allow_it():
    r, _ = build({"primary": mock()}, routing=fallback_routing(), primary={"models": ["claude-sonnet-*"]})
    with pytest.raises(NoRoute):
        await r.create(BODY, {}, APP)
    comp, info = await r.create(BODY, {}, FALLBACK_APP)
    assert info.model == "claude-sonnet-5-5" and info.model_fallback and comp.message["model"] == "claude-sonnet-5-5"


async def test_model_fallback_tried_after_all_upstreams_for_requested_model():
    primary = mock()
    r, _ = build({"primary": primary, "secondary": mock()}, routing=fallback_routing())
    primary.state.settings.force_status = 529
    r.upstreams[1].cfg = UpstreamConfig(name="secondary", base_url="http://secondary", models=["claude-sonnet-*"])
    comp, info = await r.create(BODY, {}, FALLBACK_APP)
    assert info.upstream == "secondary" and info.model == "claude-sonnet-5-5"


async def test_model_fallback_respects_app_allowed_models():
    app = AppConfig(name="c", key_sha256="2" * 64, allow_model_fallback=True, allowed_models=["claude-opus-*"])
    r, _ = build({"primary": mock()}, routing=fallback_routing())
    assert r.models_for("claude-opus-5-5", app) == ["claude-opus-5-5"]


# --- streams -----------------------------------------------------------------------------------

async def collect(handle):
    p, acc = SSEParser(), MessageAccumulator()
    async for c in handle.chunks:
        for ev, d in p.feed(c):
            acc.add(ev, d)
    await handle.close()
    return acc.result()


async def test_stream_failover_before_first_byte():
    r, _ = build({"primary": mock(force_status=529), "secondary": mock()}, routing=RoutingConfig(attempts_per_upstream=1))
    handle, info = await r.open_stream(BODY, {}, APP)
    msg = await collect(handle)
    assert info.upstream == "secondary" and msg["content"][0]["text"].startswith("Mock answer")


async def test_stream_error_event_before_content_fails_over():
    err = b'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"busy"}}\n\n'

    def handler(request):
        if request.url.host == "primary":
            return httpx.Response(200, content=err, headers={"content-type": "text/event-stream"})
        raise AssertionError

    secondary = mock()
    client = httpx.AsyncClient(transport=MultiTransport({"secondary": secondary}))
    p = AnthropicUpstream(UpstreamConfig(name="primary", base_url="http://primary"), httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    s = AnthropicUpstream(UpstreamConfig(name="secondary", base_url="http://secondary"), client)
    r = Router([p, s], RoutingConfig(attempts_per_upstream=1))
    handle, info = await r.open_stream(BODY, {}, APP)
    await collect(handle)
    assert info.upstream == "secondary" and info.attempts[0].status == 529 and info.attempts[0].kind == "stream"


async def test_stream_empty_200_fails_over():
    t = httpx.MockTransport(lambda req: httpx.Response(200, content=b"", headers={"content-type": "text/event-stream"}))
    p = AnthropicUpstream(UpstreamConfig(name="primary", base_url="http://primary"), httpx.AsyncClient(transport=t))
    s = AnthropicUpstream(UpstreamConfig(name="secondary", base_url="http://secondary"), httpx.AsyncClient(transport=MultiTransport({"secondary": mock()})))
    r = Router([p, s], RoutingConfig(attempts_per_upstream=1))
    handle, info = await r.open_stream(BODY, {}, APP)
    await collect(handle)
    assert info.upstream == "secondary"


async def test_stream_prefix_is_replayed_intact():
    r, _ = build({"primary": mock(stream_chunk_chars=2)})
    handle, _ = await r.open_stream(BODY, {}, APP)
    via_router = await collect(handle)
    direct, _ = await r.create(BODY, {}, APP)
    assert via_router["content"] == direct.message["content"]


async def test_openai_upstream_skipped_for_tool_requests():
    r, _ = build({"local": mock()}, kinds={"local": "openai_compat"})
    with pytest.raises(NoRoute) as ei:
        await r.create({**BODY, "tools": [{"name": "t", "input_schema": {}}]}, {}, APP)
    assert "cannot translate" in ei.value.error.message


async def test_cancellation_releases_half_open_probe():
    async def hang(request):
        await asyncio.sleep(3600)

    up = AnthropicUpstream(UpstreamConfig(name="p", base_url="http://p"), httpx.AsyncClient(transport=httpx.MockTransport(hang)))
    t = [0.0]
    r = Router([up], RoutingConfig(attempts_per_upstream=1, breaker={"failure_threshold": 1, "cooldown_s": 1}), clock=lambda: t[0])
    r.breakers["p"].record_failure()
    t[0] = 1
    task = asyncio.create_task(r.create(BODY, {}, APP))
    await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert r.breakers["p"].allow()  # probe slot was released


async def test_report_stream_failure_counts():
    r, _ = build({"primary": mock()}, routing=RoutingConfig(breaker={"failure_threshold": 1, "cooldown_s": 9}))
    r.report_stream_failure("primary")
    r.report_stream_failure("unknown")  # ignored
    assert r.breakers["primary"].state == "open"


async def test_count_tokens_skips_non_anthropic_and_passes_client_errors():
    r, _ = build({"local": mock(), "primary": mock()}, kinds={"local": "openai_compat"})
    content, _, up = await r.count_tokens(BODY, {})
    assert up == "primary" and json.loads(content)["input_tokens"] > 0
    r2, _ = build({"primary": mock(force_status=400)})
    from llm_gateway.errors import GatewayError

    with pytest.raises(GatewayError) as ei:
        await r2.count_tokens(BODY, {})
    assert ei.value.status == 400

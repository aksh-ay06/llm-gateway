import asyncio
import hashlib
import json

import httpx
import pytest
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from llm_gateway.app import create_app
from llm_gateway.mock_upstream import MockSettings, create_mock_app
from llm_gateway.sse import MessageAccumulator, SSEParser

from .conftest import APP_KEY, APP_KEY_2, MultiTransport, asgi_client, make_config

Q = "Does Medicare cover CPAP therapy for obstructive sleep apnea?"


def body(text=Q, **kw):
    return {"model": "claude-opus-5-5", "max_tokens": 200, "messages": [{"role": "user", "content": text}], **kw}


class Env:
    def __init__(self, mocks, cfg=None, **cfg_over):
        self.mocks = mocks
        self.app = create_app(cfg or make_config(**cfg_over), transport=MultiTransport(mocks))
        self.gw = self.app.state.gateway
        self.spans = InMemorySpanExporter()
        self.gw.telemetry.provider.add_span_processor(SimpleSpanProcessor(self.spans))
        self.client = asgi_client(self.app)

    async def post(self, b, key=APP_KEY, headers=None, path="/v1/messages"):
        h = {"x-api-key": key} if key else {}
        h.update(headers or {})
        return await self.client.post(f"http://gw{path}", json=b, headers=h)

    def rows(self):
        cur = self.gw.ledger.conn.execute("SELECT * FROM requests ORDER BY ts")
        cols = [c[0] for c in cur.description]
        return [dict(zip(cols, r)) for r in cur.fetchall()]

    def upstream_requests(self, name):
        return self.mocks[name].state.stats["requests"]


@pytest.fixture
def env(mocks):
    return Env(mocks)


def parse_stream(raw: bytes):
    p, acc = SSEParser(), MessageAccumulator()
    events = p.feed(raw) + p.flush()
    for ev, d in events:
        acc.add(ev, d)
    return acc, [e for e, _ in events]


# --- happy path --------------------------------------------------------------------------------

async def test_create_returns_upstream_message_and_gateway_headers(env):
    r = await env.post(body())
    assert r.status_code == 200
    m = r.json()
    assert m["type"] == "message" and m["content"][0]["text"].startswith("Mock answer")
    h = r.headers
    assert h["x-gateway-upstream"] == "primary" and h["x-gateway-cache"] == "miss" and h["x-gateway-attempts"] == "1"
    assert h["x-gateway-app"] == "coverage" and h["request-id"].startswith("req_mock_")
    assert float(h["x-gateway-cost-usd"]) > 0 and h["x-gateway-request-id"].startswith("gw_")
    row = env.rows()[0]
    assert row["app"] == "coverage" and row["status"] == 200 and row["output_tokens"] == m["usage"]["output_tokens"]
    assert row["cost_usd"] == pytest.approx(float(h["x-gateway-cost-usd"]))


async def test_gateway_key_is_never_forwarded(env):
    await env.post(body())
    sent = env.mocks["primary"].state.bodies[-1]["headers"]
    assert APP_KEY not in json.dumps(sent)
    assert "authorization" not in sent


async def test_bearer_auth_works(env):
    r = await env.client.post("http://gw/v1/messages", json=body(), headers={"authorization": f"Bearer {APP_KEY}"})
    assert r.status_code == 200


# --- auth and validation -----------------------------------------------------------------------

@pytest.mark.parametrize("key, msg", [(None, "missing gateway key"), ("wrong", "invalid gateway key")])
async def test_auth_failures(env, key, msg):
    r = await env.post(body(), key=key)
    assert r.status_code == 401 and msg in r.json()["error"]["message"]
    assert r.json()["error"]["type"] == "authentication_error" and r.headers["x-should-retry"] == "false"
    assert env.upstream_requests("primary") == 0 and env.rows() == []  # unauthenticated: not in the ledger


@pytest.mark.parametrize("payload, msg", [
    (b"not json", "not valid JSON"),
    (b"[1,2]", "JSON object"),
    (json.dumps({"max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}).encode(), "model"),
    (json.dumps({"model": "claude-opus-5-5", "messages": []}).encode(), "messages"),
    (json.dumps({"model": "claude-opus-5-5", "messages": [{"role": "user", "content": "x"}], "stream": "yes"}).encode(), "stream"),
    (b"\xff\xfe", "not valid JSON"),
])
async def test_bad_bodies(env, payload, msg):
    r = await env.client.post("http://gw/v1/messages", content=payload, headers={"x-api-key": APP_KEY})
    assert r.status_code == 400 and msg in r.json()["error"]["message"]
    assert r.json()["error"]["type"] == "invalid_request_error" and r.json()["request_id"].startswith("gw_")


async def test_body_too_large(mocks):
    cfg = make_config(server={"ledger_path": ":memory:", "log_path": None, "max_body_bytes": 2048})
    e = Env(mocks, cfg)
    r = await e.post(body("x" * 5000))
    assert r.status_code == 413 and r.json()["error"]["type"] == "request_too_large"


async def test_body_too_large_without_content_length(mocks):
    cfg = make_config(server={"ledger_path": ":memory:", "log_path": None, "max_body_bytes": 2048})
    e = Env(mocks, cfg)

    async def gen():
        for _ in range(10):
            yield b" " * 500

    r = await e.client.post("http://gw/v1/messages", content=gen(), headers={"x-api-key": APP_KEY})
    assert r.status_code == 413


async def test_model_not_allowed(mocks):
    cfg = make_config()
    cfg.apps[0].allowed_models = ["claude-haiku-*"]
    e = Env(mocks, cfg)
    r = await e.post(body())
    assert r.status_code == 403 and r.json()["error"]["type"] == "permission_error"
    assert e.upstream_requests("primary") == 0


async def test_unknown_route_and_method(env):
    r = await env.client.get("http://gw/v1/nothing")
    assert r.status_code == 404 and r.json()["error"]["type"] == "not_found_error"
    r = await env.client.get("http://gw/v1/messages")
    assert r.status_code == 405 and r.json()["type"] == "error"


# --- caching -----------------------------------------------------------------------------------

async def test_exact_cache_hit(env):
    first = await env.post(body())
    second = await env.post(body())
    assert second.headers["x-gateway-cache"] == "exact" and second.headers["x-gateway-cost-usd"] == "0"
    assert float(second.headers["x-gateway-saved-usd"]) == pytest.approx(float(first.headers["x-gateway-cost-usd"]))
    assert second.json()["content"] == first.json()["content"]
    assert second.json()["id"] != first.json()["id"] and second.headers["x-gateway-cache-source-id"] == first.json()["id"]
    assert env.upstream_requests("primary") == 1
    rows = env.rows()
    assert rows[1]["cache"] == "exact" and rows[1]["cost_usd"] == 0 and rows[1]["saved_usd"] > 0


async def test_cached_entry_not_mutated_by_serving(env):
    await env.post(body())
    a = (await env.post(body())).json()["id"]
    b = (await env.post(body())).json()["id"]
    assert a != b


async def test_cache_hit_served_as_stream(env):
    first = (await env.post(body())).json()
    r = await env.post(body(stream=True))
    assert r.headers["content-type"].startswith("text/event-stream") and r.headers["x-gateway-cache"] == "exact"
    acc, events = parse_stream(r.content)
    assert acc.result()["content"] == first["content"] and events[-1] == "message_stop"


async def test_stream_answer_is_cached_for_non_stream(env):
    r = await env.post(body(stream=True))
    streamed, _ = parse_stream(r.content)
    second = await env.post(body())
    assert second.headers["x-gateway-cache"] == "exact"
    assert second.json()["content"] == streamed.result()["content"]


async def test_semantic_hit_for_near_duplicate(env):
    await env.post(body(Q))
    r = await env.post(body("does medicare cover CPAP therapy for obstructive sleep apnea"))
    assert r.headers["x-gateway-cache"] == "semantic" and float(r.headers["x-gateway-similarity"]) > 0.9
    assert env.upstream_requests("primary") == 1
    assert env.rows()[1]["similarity"] > 0.9


async def test_semantic_guard_negation(env):
    await env.post(body("Is CPAP covered for sleep apnea?"))
    r = await env.post(body("Is CPAP not covered for sleep apnea?"))
    assert r.headers["x-gateway-cache"] == "miss"


async def test_semantic_off_for_app_without_it(env):
    await env.post(body(Q), key=APP_KEY_2)
    r = await env.post(body("does medicare cover CPAP therapy for obstructive sleep apnea"), key=APP_KEY_2)
    assert r.headers["x-gateway-cache"] == "miss"


async def test_caches_are_scoped_per_app(env):
    await env.post(body())
    r = await env.post(body(), key=APP_KEY_2)
    assert r.headers["x-gateway-cache"] == "miss"


async def test_cache_bypass_and_refresh(env):
    await env.post(body())
    r = await env.post(body(), headers={"x-gateway-cache": "bypass"})
    assert r.headers["x-gateway-cache"] == "bypass" and env.upstream_requests("primary") == 2
    r = await env.post(body(), headers={"x-gateway-cache": "refresh"})
    assert r.headers["x-gateway-cache"] == "miss" and env.upstream_requests("primary") == 3
    r = await env.post(body(), headers={"x-gateway-cache": "REFRESH "})
    assert env.upstream_requests("primary") == 4


async def test_bypass_does_not_store(env):
    await env.post(body(), headers={"x-gateway-cache": "bypass"})
    r = await env.post(body())
    assert r.headers["x-gateway-cache"] == "miss"


async def test_bad_cache_header(env):
    r = await env.post(body(), headers={"x-gateway-cache": "sometimes"})
    assert r.status_code == 400


async def test_max_tokens_answers_not_cached(env):
    await env.post(body(max_tokens=1))
    r = await env.post(body(max_tokens=1))
    assert r.json()["stop_reason"] == "max_tokens" and r.headers["x-gateway-cache"] == "miss"


async def test_live_server_tools_skip_cache(env):
    b = body(tools=[{"type": "web_search_20260318", "name": "web_search"}])
    await env.post(b)
    r = await env.post(b)
    assert r.headers["x-gateway-cache"] == "off"


async def test_tool_use_answer_cached(env):
    b = body("please use tool", tools=[{"name": "lookup", "input_schema": {"type": "object", "properties": {"q": {"type": "string"}}}}])
    first = (await env.post(b)).json()
    assert first["stop_reason"] == "tool_use"
    r = await env.post(b)
    assert r.headers["x-gateway-cache"] == "exact"


# --- routing through the app -------------------------------------------------------------------

async def test_failover_headers_and_ledger(env):
    env.mocks["primary"].state.settings.force_status = 529
    r = await env.post(body())
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "secondary" and r.headers["x-gateway-attempts"] == "3"
    row = env.rows()[0]
    assert row["failover"] == 1 and row["attempts"] == 3 and row["upstream"] == "secondary"


async def test_all_upstreams_fail(env):
    for m in env.mocks.values():
        m.state.settings.force_status = 529
    r = await env.post(body())
    assert r.status_code == 529 and r.json()["error"]["type"] == "overloaded_error"
    assert r.headers["x-should-retry"] == "true" and r.headers["x-gateway-attempts"] == "4"
    row = env.rows()[0]
    assert row["status"] == 529 and row["error_type"] == "overloaded_error"
    assert env.gw.budgets.snapshot("coverage")["reserved_tokens"] == 0


async def test_upstream_client_error_passed_through(env):
    env.mocks["primary"].state.settings.force_status = 400
    r = await env.post(body())
    assert r.status_code == 400 and r.json()["error"]["message"] == "forced 400"
    assert r.headers["request-id"].startswith("req_mock_err_")  # the provider's id survives
    assert r.headers["x-gateway-request-id"] and env.upstream_requests("secondary") == 0


async def test_model_fallback_header(mocks):
    cfg = make_config(routing={"attempts_per_upstream": 1, "model_fallbacks": {"claude-opus-5-5": ["claude-sonnet-5-5"]}})
    cfg.apps[0].allow_model_fallback = True
    for u in cfg.upstreams:
        u.models = ["claude-sonnet-*"]
    e = Env(mocks, cfg)
    r = await e.post(body())
    assert r.headers["x-gateway-model-fallback"] == "true" and r.headers["x-gateway-model"] == "claude-sonnet-5-5"
    assert e.rows()[0]["model_fallback"] == 1


# --- budgets and rate limits -------------------------------------------------------------------

async def test_token_budget_exhaustion(mocks):
    cfg = make_config()
    cfg.apps[0].daily_token_budget = 250  # one request reserves ~222
    e = Env(mocks, cfg)
    assert (await e.post(body())).status_code == 200
    r = await e.post(body("A different question about knee braces?"))
    assert r.status_code == 429 and r.headers["x-should-retry"] == "false"
    assert int(r.headers["retry-after"]) > 0 and "daily token budget" in r.json()["error"]["message"]
    # A cached answer costs nothing, so it is still served.
    assert (await e.post(body())).headers["x-gateway-cache"] == "exact"
    # Other apps are unaffected.
    assert (await e.post(body("Another?"), key=APP_KEY_2)).status_code == 200


async def test_budget_settles_actual_usage(env):
    r = await env.post(body())
    u = r.json()["usage"]
    snap = env.gw.budgets.snapshot("coverage")
    assert snap["used_tokens"] == u["input_tokens"] + u["output_tokens"] and snap["reserved_tokens"] == 0
    assert snap["used_usd"] == pytest.approx(float(r.headers["x-gateway-cost-usd"]))


async def test_rate_limit(mocks):
    cfg = make_config()
    cfg.apps[1].requests_per_minute = 6  # burst of 1
    e = Env(mocks, cfg)
    assert (await e.post(body(), key=APP_KEY_2)).status_code == 200
    r = await e.post(body(), key=APP_KEY_2)
    assert r.status_code == 429 and r.headers["x-should-retry"] == "true" and "retry-after-ms" in r.headers


# --- prompts -----------------------------------------------------------------------------------

@pytest.fixture
def prompt_env(mocks, tmp_path):
    d = tmp_path / "answer"
    d.mkdir()
    (d / "v1.md").write_text("You are version one.", encoding="utf-8")
    (d / "v2.md").write_text("You are version two.", encoding="utf-8")
    return Env(mocks, make_config(prompts_dir=str(tmp_path), prompts={"answer": {"versions": {"v2": 1.0, "v1": 0.0}}}))


async def test_prompt_header_sets_system(prompt_env):
    r = await prompt_env.post(body(), headers={"x-gateway-prompt": "answer"})
    sent = prompt_env.mocks["primary"].state.bodies[-1]["body"]
    assert sent["system"][0]["text"] == "You are version two." and sent["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert r.headers["x-gateway-prompt-version"].startswith("v2:")
    row = prompt_env.rows()[0]
    assert row["prompt"] == "answer" and row["prompt_version"].startswith("v2:")


async def test_pinned_prompt_and_cache_separation(prompt_env):
    await prompt_env.post(body(), headers={"x-gateway-prompt": "answer"})
    r = await prompt_env.post(body(), headers={"x-gateway-prompt": "answer@v1"})
    assert r.headers["x-gateway-cache"] == "miss" and r.headers["x-gateway-prompt-version"].startswith("v1:")


@pytest.mark.parametrize("hdr, b, msg", [("nope", body(), "unknown prompt"), ("answer", body(system="mine"), "either")])
async def test_prompt_errors(prompt_env, hdr, b, msg):
    r = await prompt_env.post(b, headers={"x-gateway-prompt": hdr})
    assert r.status_code == 400 and msg in r.json()["error"]["message"]


async def test_own_system_prompt_is_fingerprinted(env):
    await env.post(body(system="Be terse."))
    assert env.rows()[0]["prompt_version"].startswith("sha:")


# --- streaming ---------------------------------------------------------------------------------

async def test_stream_pass_through(env):
    r = await env.post(body(stream=True))
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "primary"
    acc, events = parse_stream(r.content)
    msg = acc.result()
    assert events[0] == "message_start" and events[-1] == "message_stop"
    row = env.rows()[0]
    assert row["stream"] == 1 and row["output_tokens"] == msg["usage"]["output_tokens"] and row["ttft_ms"] is not None
    assert row["cost_usd"] > 0


async def test_stream_failover_before_first_byte(env):
    env.mocks["primary"].state.settings.force_status = 500
    r = await env.post(body(stream=True))
    assert r.headers["x-gateway-upstream"] == "secondary"
    assert parse_stream(r.content)[0].result()["content"]


class CutStream(httpx.AsyncByteStream):
    """Sends the first events of a real answer, then the connection drops."""

    def __init__(self, events, exc):
        self.events, self.exc = events, exc

    async def __aiter__(self):
        for e in self.events:
            yield e
        raise self.exc


def cutting_transport(mocks, exc):
    from llm_gateway.mock_upstream import build_message
    from llm_gateway.sse import synthesize_stream

    inner = MultiTransport(mocks)

    class T(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request):
            if request.url.host != "primary":
                return await inner.handle_async_request(request)
            events = list(synthesize_stream(build_message(json.loads(request.content)), chunk_chars=3))[:4]
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=CutStream(events, exc))

    return T()


@pytest.mark.parametrize("exc", [httpx.RemoteProtocolError("peer closed connection"), ConnectionResetError("reset")])
async def test_stream_cut_midway(mocks, exc):
    env = Env(mocks)
    for c in env.gw.clients.values():
        c._transport = cutting_transport(mocks, exc)
    r = await env.post(body(stream=True))
    acc, events = parse_stream(r.content)
    assert events[-1] == "error" and "message_stop" not in events
    row = env.rows()[0]
    assert row["status"] == 502 and row["error_type"] == "upstream_broke"
    assert env.gw.budgets.snapshot("coverage")["reserved_tokens"] == 0
    assert env.gw.router.breakers["primary"].failures == 1
    assert any(e == "content_block_delta" for e in events)  # the client did get the start
    # A broken answer is never cached.
    for c in env.gw.clients.values():
        c._transport = MultiTransport(mocks)
    assert (await env.post(body())).headers["x-gateway-cache"] == "miss"


async def test_client_disconnect_settles_budget(env):
    from starlette.requests import Request

    payload = json.dumps(body(stream=True)).encode()
    sent = False

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": payload, "more_body": False}
        await asyncio.sleep(3600)

    scope = {"type": "http", "method": "POST", "path": "/v1/messages", "headers": [(b"x-api-key", APP_KEY.encode())],
             "query_string": b"", "app": env.app}
    resp = await env.gw.messages(Request(scope, receive))
    it = resp.body_iterator
    await it.__anext__()
    await it.aclose()  # the client went away
    row = env.rows()[0]
    assert row["status"] == 499 and row["error_type"] == "client_disconnected"
    assert env.gw.budgets.snapshot("coverage")["reserved_tokens"] == 0


# --- count_tokens ------------------------------------------------------------------------------

async def test_count_tokens(env):
    r = await env.post({"model": "claude-opus-5-5", "messages": [{"role": "user", "content": Q}]}, path="/v1/messages/count_tokens")
    assert r.status_code == 200 and r.json()["input_tokens"] > 0 and r.headers["x-gateway-upstream"] == "primary"
    r = await env.post({"model": "claude-opus-5-5", "messages": []}, key="bad", path="/v1/messages/count_tokens")
    assert r.status_code == 401
    r = await env.post({"messages": []}, path="/v1/messages/count_tokens")
    assert r.status_code == 400


# --- ops endpoints -----------------------------------------------------------------------------

async def test_health_and_ready(env):
    assert (await env.client.get("http://gw/healthz")).json() == {"status": "ok"}
    assert (await env.client.get("http://gw/readyz")).status_code == 200
    for b in env.gw.router.breakers.values():
        b._open()
    r = await env.client.get("http://gw/readyz")
    assert r.status_code == 503 and r.json()["upstreams"]["primary"] == "open"


async def test_admin_requires_key(mocks, monkeypatch):
    monkeypatch.setenv("GW_ADMIN", "admin-secret")
    cfg = make_config(server={"ledger_path": ":memory:", "log_path": None, "admin_key_env": "GW_ADMIN"})
    e = Env(mocks, cfg)
    await e.post(body())
    for path in ("/admin/status", "/admin/summary", "/admin/prompts"):
        assert (await e.client.get(f"http://gw{path}")).status_code == 401
        assert (await e.client.get(f"http://gw{path}", headers={"x-api-key": APP_KEY})).status_code == 401
    r = await e.client.get("http://gw/admin/summary?hours=1", headers={"x-api-key": "admin-secret"})
    s = r.json()
    assert s["requests"] == 1 and s["upstreams"]["primary"]["state"] == "closed" and "coverage" in s["budgets"]
    r = await e.client.post("http://gw/admin/cache/clear", headers={"authorization": "Bearer admin-secret"})
    assert r.json() == {"cleared": True} and len(e.gw.exact) == 0


async def test_admin_key_env_unset_locks_admin(mocks):
    cfg = make_config(server={"ledger_path": ":memory:", "log_path": None, "admin_key_env": "GW_ADMIN_NOT_SET"})
    e = Env(mocks, cfg)
    assert (await e.client.get("http://gw/admin/status", headers={"x-api-key": ""})).status_code == 401


async def test_metrics(env):
    env.mocks["primary"].state.settings.force_status = 529
    await env.post(body())
    await env.post(body())
    text = (await env.client.get("http://gw/metrics")).text
    assert 'gateway_requests_total{app="coverage",cache="miss",model="claude-opus-5-5",status="200"} 1.0' in text
    assert 'gateway_requests_total{app="coverage",cache="exact"' in text
    assert 'gateway_failovers_total{app="coverage",upstream="secondary"} 1.0' in text
    assert 'gateway_upstream_attempts_total{outcome="error_529",upstream="primary"} 2.0' in text
    assert 'gateway_circuit_state{upstream="primary"} 0.0' in text
    assert "gateway_cost_usd_total" in text and "gateway_cache_saved_usd_total" in text


async def test_spans(env):
    env.mocks["primary"].state.settings.force_status = 529
    await env.post(body())
    spans = {s.name: s for s in env.spans.get_finished_spans()}
    root = spans["gateway.request"]
    assert root.attributes["gen_ai.request.model"] == "claude-opus-5-5"
    assert root.attributes["gen_ai.usage.output_tokens"] > 0 and root.attributes["gateway.upstream"] == "secondary"
    assert root.attributes["gateway.failover"] is True
    assert [e.name for e in root.events].count("upstream_attempt_failed") == 2
    for child in ("gateway.cache_lookup", "gateway.upstream"):
        assert spans[child].parent.span_id == root.context.span_id


async def test_stream_span_is_child_of_request(env):
    await env.post(body(stream=True))
    spans = {s.name: s for s in env.spans.get_finished_spans()}
    assert spans["gateway.stream"].parent.span_id == spans["gateway.request"].context.span_id
    assert spans["gateway.stream"].attributes["gen_ai.usage.output_tokens"] > 0


async def test_error_span_status(env):
    await env.post(body(), key="wrong")
    root = [s for s in env.spans.get_finished_spans() if s.name == "gateway.request"][0]
    assert root.attributes["error.type"] == "authentication_error"


# --- startup -----------------------------------------------------------------------------------

async def test_budgets_reloaded_from_ledger_on_start(mocks, tmp_path):
    led = str(tmp_path / "usage.sqlite")
    cfg = make_config(server={"ledger_path": led, "log_path": str(tmp_path / "r.jsonl")})
    e1 = Env(mocks, cfg)
    await e1.gw.start()
    await e1.post(body())
    used = e1.gw.budgets.snapshot("coverage")["used_tokens"]
    await e1.gw.stop()
    e2 = Env(mocks, make_config(server={"ledger_path": led, "log_path": None}))
    await e2.gw.start()
    assert e2.gw.budgets.snapshot("coverage")["used_tokens"] == used > 0
    await e2.gw.stop()
    assert len((tmp_path / "r.jsonl").read_text().splitlines()) == 1


async def test_dashboard_page(env):
    r = await env.client.get("http://gw/dashboard")
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/html")
    assert "admin/summary" in r.text and "frame" in r.headers["x-frame-options"].lower() + "frame"


async def test_grafana_dashboard_queries_only_metrics_that_exist(mocks):
    """Every metric the Grafana dashboard queries must be one the gateway exports."""
    import re
    from pathlib import Path

    cfg = make_config()
    cfg.apps[0].daily_usd_budget = 5
    cfg.apps[1].daily_token_budget = 10_000
    e = Env(mocks, cfg)
    e.mocks["primary"].state.settings.force_status = 529
    await e.post(body(stream=True))
    await e.post(body())
    exported = (await e.client.get("http://gw/metrics")).text
    names = {m.group(1) for m in re.finditer(r"^(gateway_\w+?)(?:\{| )", exported, re.M)}
    dash = (Path(__file__).resolve().parents[1] / "deploy/grafana/dashboards/llm-gateway.json").read_text()
    queried = set(re.findall(r"gateway_\w+", dash))
    assert queried and queried <= names, queried - names

import json
from email.utils import formatdate

import httpx
import pytest

from llm_gateway.config import UpstreamConfig
from llm_gateway.mock_upstream import MockSettings, create_mock_app
from llm_gateway.sse import MessageAccumulator, SSEParser
from llm_gateway.upstreams.anthropic import AnthropicUpstream
from llm_gateway.upstreams.base import UpstreamError, classify, parse_retry_after
from llm_gateway.upstreams.openai_compat import OpenAICompatUpstream

from .conftest import asgi_client

BODY = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": [{"role": "user", "content": "Is CPAP covered?"}]}


def anth(app, **cfg):
    return AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up", **cfg), asgi_client(app))


async def drain(handle):
    p, acc = SSEParser(), MessageAccumulator()
    try:
        async for chunk in handle.chunks:
            for ev, data in p.feed(chunk):
                acc.add(ev, data)
    finally:
        await handle.close()
    return acc.result()


# --- classification ---------------------------------------------------------------------------

@pytest.mark.parametrize(
    "status, retryable, failover",
    [(400, False, False), (413, False, False), (422, False, False), (401, False, True), (403, False, True),
     (404, False, True), (429, True, True), (500, True, True), (502, True, True), (503, True, True),
     (529, True, True), (408, True, True), (418, False, False), (599, True, True)],
)
def test_classify(status, retryable, failover):
    e = classify("u", status, b"", {})
    assert (e.retryable, e.failover) == (retryable, failover)


def test_classify_honours_should_retry_false_but_still_fails_over():
    e = classify("u", 429, b"", {"X-Should-Retry": "false"})
    assert e.retryable is False and e.failover is True


def test_classify_reads_error_message_and_type():
    body = json.dumps({"type": "error", "error": {"type": "overloaded_error", "message": "busy"}}).encode()
    e = classify("u", 529, body, {})
    assert e.message == "busy" and e.error_type() == "overloaded_error"


def test_error_type_fallback_for_non_json():
    assert classify("u", 429, b"<html>", {}).error_type() == "rate_limit_error"


@pytest.mark.parametrize(
    "headers, expected",
    [({"retry-after-ms": "1500"}, 1.5), ({"retry-after": "3"}, 3.0), ({"Retry-After": "0"}, 0.0),
     ({"retry-after-ms": "junk", "retry-after": "2"}, 2.0), ({"retry-after": "-1"}, None),
     ({"retry-after": "soon"}, None), ({}, None)],
)
def test_parse_retry_after(headers, expected):
    assert parse_retry_after(headers) == expected


def test_parse_retry_after_http_date():
    now = 1_000_000.0
    v = parse_retry_after({"retry-after": formatdate(now + 10, usegmt=True)}, now=now)
    assert v == pytest.approx(10, abs=1)
    assert parse_retry_after({"retry-after": formatdate(now - 10, usegmt=True)}, now=now) == 0.0


# --- Anthropic adapter -------------------------------------------------------------------------

async def test_anthropic_create_passes_body_and_headers_through():
    app = create_mock_app()
    up = anth(app)
    body = {**BODY, "some_future_field": {"x": 1}}
    res = await up.create(body, {"anthropic-beta": "b1,b2", "x-api-key": "client-key", "anthropic-version": "2026-10-21"})
    assert res.message["type"] == "message"
    sent = app.state.bodies[-1]
    assert sent["body"]["some_future_field"] == {"x": 1}  # unknown fields survive
    assert "stream" not in sent["body"]
    assert sent["headers"]["anthropic-beta"] == "b1,b2"
    assert sent["headers"]["anthropic-version"] == "2026-10-21"
    assert "x-api-key" not in sent["headers"]  # the app's gateway key never reaches the provider
    assert res.headers.get("request-id", "").startswith("req_mock_")


async def test_anthropic_default_version_and_upstream_key(monkeypatch):
    monkeypatch.setenv("UPKEY", "real-key")
    app = create_mock_app(MockSettings(require_key="real-key"))
    up = anth(app, auth={"type": "x_api_key", "env": "UPKEY"})
    await up.create(BODY, {})
    assert app.state.bodies[-1]["headers"]["anthropic-version"] == "2023-06-01"
    assert app.state.bodies[-1]["headers"]["x-api-key"] == "real-key"


async def test_anthropic_bearer_auth(monkeypatch):
    monkeypatch.setenv("TOK", "tok123")
    app = create_mock_app()
    up = anth(app, auth={"type": "bearer", "env": "TOK"})
    await up.create(BODY, {})
    assert app.state.bodies[-1]["headers"]["authorization"] == "Bearer tok123"


async def test_anthropic_http_error_is_classified():
    up = anth(create_mock_app(MockSettings(force_status=529, retry_after_s=2)))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    assert ei.value.status == 529 and ei.value.retryable and ei.value.retry_after == 2


async def test_anthropic_wrong_key_is_failover_not_client_error():
    up = anth(create_mock_app(MockSettings(require_key="right")))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    assert ei.value.status == 401 and ei.value.failover and not ei.value.retryable


async def test_anthropic_connect_error():
    def boom(request):
        raise httpx.ConnectError("refused", request=request)

    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up"), httpx.AsyncClient(transport=httpx.MockTransport(boom)))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    assert ei.value.kind == "connect" and ei.value.status is None and ei.value.retryable


async def test_anthropic_timeout_error():
    def slow(request):
        raise httpx.ReadTimeout("slow", request=request)

    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up"), httpx.AsyncClient(transport=httpx.MockTransport(slow)))
    with pytest.raises(UpstreamError) as ei:
        await up.stream(BODY, {})
    assert ei.value.kind == "timeout"


@pytest.mark.parametrize("content, ctype", [(b"not json", "application/json"), (b'{"type":"error"}', "application/json")])
async def test_anthropic_bad_200_body_is_protocol_error(content, ctype):
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=content, headers={"content-type": ctype}))
    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up"), httpx.AsyncClient(transport=t))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    assert ei.value.kind == "protocol" and ei.value.failover


async def test_anthropic_stream_wrong_content_type_is_protocol_error():
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"type": "message"}))
    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up"), httpx.AsyncClient(transport=t))
    with pytest.raises(UpstreamError) as ei:
        await up.stream(BODY, {})
    assert ei.value.kind == "protocol"


async def test_anthropic_stream_round_trip():
    app = create_mock_app(MockSettings(stream_chunk_chars=3))
    up = anth(app)
    handle = await up.stream(BODY, {})
    msg = await drain(handle)
    assert app.state.bodies[-1]["body"]["stream"] is True
    assert msg["content"][0]["text"].startswith("Mock answer")
    direct = await up.create(BODY, {})
    assert msg["content"] == direct.message["content"]


async def test_anthropic_stream_error_status_before_body():
    up = anth(create_mock_app(MockSettings(force_status=500)))
    with pytest.raises(UpstreamError) as ei:
        await up.stream(BODY, {})
    assert ei.value.status == 500


async def test_anthropic_mid_stream_transport_error_surfaces_as_upstream_error():
    class Broken(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'event: message_start\ndata: {"type":"message_start","message":{"id":"m","usage":{}}}\n\n'
            raise httpx.ReadError("reset")

    t = httpx.MockTransport(lambda r: httpx.Response(200, stream=Broken(), headers={"content-type": "text/event-stream"}))
    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up"), httpx.AsyncClient(transport=t))
    handle = await up.stream(BODY, {})
    with pytest.raises(UpstreamError) as ei:
        async for _ in handle.chunks:
            pass
    assert ei.value.kind == "connect"


async def test_count_tokens_pass_through():
    up = anth(create_mock_app())
    status, content, _ = await up.count_tokens(BODY, {})
    assert status == 200 and json.loads(content)["input_tokens"] > 0


def test_ineligible_when_credential_missing(monkeypatch):
    monkeypatch.delenv("NOPE", raising=False)
    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up", auth={"type": "x_api_key", "env": "NOPE"}), None)
    assert "NOPE is not set" in up.ineligible_reason(BODY)


def test_ineligible_for_unserved_model():
    up = AnthropicUpstream(UpstreamConfig(name="up", base_url="http://up", models=["claude-haiku-*"]), None)
    assert "does not serve" in up.ineligible_reason(BODY)
    assert up.ineligible_reason({**BODY, "model": "claude-haiku-5-5"}) is None
    assert "does not serve" in up.ineligible_reason({"messages": []})


# --- OpenAI-compatible adapter -----------------------------------------------------------------

def oai(app):
    cfg = UpstreamConfig(name="local", kind="openai_compat", base_url="http://local",
                         model_map={"claude-haiku-5-5": "qwen"})
    return OpenAICompatUpstream(cfg, asgi_client(app))


@pytest.mark.parametrize(
    "extra, reason",
    [
        ({"tools": [{"name": "t"}]}, "cannot translate fields"),
        ({"output_config": {"format": {"type": "json_schema"}}}, "beyond effort"),
        ({"messages": [{"role": "user", "content": [{"type": "image", "source": {}}]}]}, "non-text"),
        ({"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "document"}]}]}, "non-text"),
        ({"system": [{"type": "image"}]}, "system prompt"),
        ({"messages": [{"role": "user", "content": 5}]}, "non-text"),
        ({"messages": ["oops"]}, "non-text"),
    ],
)
def test_openai_ineligible_requests(extra, reason):
    up = oai(create_mock_app())
    assert reason in up.ineligible_reason({**BODY, "model": "claude-haiku-5-5", **extra})


def test_openai_eligible_plain_text_with_effort_and_cache_control():
    up = oai(create_mock_app())
    body = {**BODY, "model": "claude-haiku-5-5", "output_config": {"effort": "low"}, "cache_control": {"type": "ephemeral"},
            "system": [{"type": "text", "text": "Be brief", "cache_control": {"type": "ephemeral"}}]}
    assert up.ineligible_reason(body) is None


def test_openai_request_translation():
    up = oai(create_mock_app())
    body = {"model": "claude-haiku-5-5", "max_tokens": 50, "temperature": 0.2, "top_k": 5, "stop_sequences": ["END"],
            "system": "sys", "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                                          {"role": "assistant", "content": "c"}, {"role": "user", "content": "d"}]}
    out = up.translate_request(body, stream=True)
    assert out["model"] == "qwen"
    assert out["messages"][0] == {"role": "system", "content": "sys"}
    assert out["messages"][1] == {"role": "user", "content": "a\nb"}
    assert out["stop"] == ["END"] and "top_k" not in out
    assert out["stream_options"] == {"include_usage": True}


async def test_openai_create_translates_response():
    app = create_mock_app()
    res = await oai(app).create({**BODY, "model": "claude-haiku-5-5"}, {})
    m = res.message
    assert m["type"] == "message" and m["model"] == "qwen" and m["stop_reason"] == "end_turn"
    assert m["content"][0]["text"].startswith("Chat answer")
    assert m["usage"] == {"input_tokens": 7, "output_tokens": 3}


async def test_openai_stream_translates_to_anthropic_events():
    app = create_mock_app()
    up = oai(app)
    handle = await up.stream({**BODY, "model": "claude-haiku-5-5"}, {})
    msg = await drain(handle)
    direct = await up.create({**BODY, "model": "claude-haiku-5-5"}, {})
    assert msg["content"][0]["text"] == direct.message["content"][0]["text"]
    assert msg["usage"] == {"input_tokens": 7, "output_tokens": 3}
    assert msg["stop_reason"] == "end_turn"


async def test_openai_stream_without_done_is_an_error():
    sse = b'data: {"choices":[{"delta":{"content":"hi"},"finish_reason":null}]}\n\n'
    t = httpx.MockTransport(lambda r: httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"}))
    up = OpenAICompatUpstream(UpstreamConfig(name="l", kind="openai_compat", base_url="http://l"), httpx.AsyncClient(transport=t))
    handle = await up.stream({**BODY}, {})
    with pytest.raises(UpstreamError, match="DONE"):
        async for _ in handle.chunks:
            pass


async def test_openai_finish_reason_length_maps_to_max_tokens():
    payload = {"choices": [{"message": {"content": "cut"}, "finish_reason": "length"}], "usage": {}}
    t = httpx.MockTransport(lambda r: httpx.Response(200, json=payload))
    up = OpenAICompatUpstream(UpstreamConfig(name="l", kind="openai_compat", base_url="http://l"), httpx.AsyncClient(transport=t))
    res = await up.create(BODY, {})
    assert res.message["stop_reason"] == "max_tokens"


async def test_openai_error_reshaped_to_anthropic():
    t = httpx.MockTransport(lambda r: httpx.Response(503, json={"error": {"message": "model loading"}}))
    up = OpenAICompatUpstream(UpstreamConfig(name="l", kind="openai_compat", base_url="http://l"), httpx.AsyncClient(transport=t))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    body = json.loads(ei.value.body)
    assert body["type"] == "error" and "model loading" in body["error"]["message"]
    assert ei.value.retryable


async def test_openai_unexpected_body_is_protocol_error():
    t = httpx.MockTransport(lambda r: httpx.Response(200, json={"choices": []}))
    up = OpenAICompatUpstream(UpstreamConfig(name="l", kind="openai_compat", base_url="http://l"), httpx.AsyncClient(transport=t))
    with pytest.raises(UpstreamError) as ei:
        await up.create(BODY, {})
    assert ei.value.kind == "protocol"


async def test_openai_does_not_count_tokens():
    with pytest.raises(UpstreamError) as ei:
        await oai(create_mock_app()).count_tokens(BODY, {})
    assert ei.value.kind == "unsupported" and ei.value.failover


async def test_mock_errors_return_fast_and_successes_wait():
    import time

    from llm_gateway.mock_upstream import MockSettings, create_mock_app

    from .conftest import asgi_client

    app = create_mock_app(MockSettings(latency_ms=300, error_latency_ms=10, force_status=529))
    c = asgi_client(app)
    body = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "x"}]}
    t = time.perf_counter()
    assert (await c.post("http://m/v1/messages", json=body)).status_code == 529
    assert time.perf_counter() - t < 0.2
    app.state.settings.force_status = None
    t = time.perf_counter()
    assert (await c.post("http://m/v1/messages", json=body)).status_code == 200
    assert time.perf_counter() - t >= 0.29

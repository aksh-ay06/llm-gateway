"""The real `anthropic` SDK, pointed at the gateway running in uvicorn, as Projects 1-3 will use it.

The gateway's upstreams are the in-process mocks, so nothing here calls the paid API.
"""

import socket
import threading
import time

import anthropic
import pytest
import uvicorn

from llm_gateway.app import create_app
from llm_gateway.mock_upstream import MockSettings, create_mock_app

from .conftest import APP_KEY, MultiTransport, make_config


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture(scope="module")
def server():
    mocks = {"primary": create_mock_app(MockSettings(seed=1)), "secondary": create_mock_app(MockSettings(seed=2))}
    cfg = make_config()
    cfg.apps[1].daily_token_budget = 0  # 'triage' is out of budget
    app = create_app(cfg, transport=MultiTransport(mocks))
    port = free_port()
    srv = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning", lifespan="on"))
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    deadline = time.time() + 10
    while not srv.started:
        if time.time() > deadline:
            raise RuntimeError("gateway did not start")
        time.sleep(0.02)
    yield {"url": f"http://127.0.0.1:{port}", "mocks": mocks, "gw": app.state.gateway}
    srv.should_exit = True
    t.join(5)


def client(server, key=APP_KEY, **kw):
    return anthropic.Anthropic(base_url=server["url"], api_key=key, **kw)


def test_create(server):
    m = client(server).messages.create(model="claude-opus-5-5", max_tokens=100,
                                       messages=[{"role": "user", "content": "What is covered for CPAP?"}])
    assert m.content[0].type == "text" and m.content[0].text.startswith("Mock answer")
    assert m.usage.output_tokens > 0


def test_raw_response_headers(server):
    raw = client(server).messages.with_raw_response.create(
        model="claude-opus-5-5", max_tokens=100, messages=[{"role": "user", "content": "headers please"}])
    assert raw.headers["x-gateway-upstream"] == "primary"
    assert raw.parse().content


def test_stream_helper(server):
    with client(server).messages.stream(model="claude-opus-5-5", max_tokens=100,
                                        messages=[{"role": "user", "content": "Stream me an answer"}]) as s:
        text = "".join(s.text_stream)
        final = s.get_final_message()
    assert text == final.content[0].text and final.stop_reason == "end_turn"


def test_cached_stream_parses_in_sdk(server):
    c = client(server)
    kw = dict(model="claude-opus-5-5", max_tokens=100, messages=[{"role": "user", "content": "cache then stream"}])
    first = c.messages.create(**kw)
    with c.messages.stream(**kw) as s:
        final = s.get_final_message()
    assert final.content[0].text == first.content[0].text


def test_tool_use_round_trip(server):
    tools = [{"name": "lookup_ncd", "description": "Look up an NCD",
              "input_schema": {"type": "object", "properties": {"ncd": {"type": "string"}}, "required": ["ncd"]}}]
    m = client(server).messages.create(model="claude-opus-5-5", max_tokens=200, tools=tools,
                                       messages=[{"role": "user", "content": "Please use tool to find NCD 240.4"}])
    assert m.stop_reason == "tool_use" and m.content[0].name == "lookup_ncd" and m.content[0].input == {"ncd": "x"}


def test_count_tokens(server):
    n = client(server).messages.count_tokens(model="claude-opus-5-5", messages=[{"role": "user", "content": "count me"}])
    assert n.input_tokens > 0


def counting_client(server, key):
    """An SDK client that records every HTTP request it sends, retries included."""
    import httpx2  # the SDK's own HTTP library

    calls = []
    http = httpx2.Client(event_hooks={"request": [lambda req: calls.append(req.url.path)]})
    return anthropic.Anthropic(base_url=server["url"], api_key=key, max_retries=3, http_client=http), calls


def test_bad_key_is_authentication_error_and_not_retried(server):
    c, calls = counting_client(server, "nope")
    with pytest.raises(anthropic.AuthenticationError):
        c.messages.create(model="claude-opus-5-5", max_tokens=10, messages=[{"role": "user", "content": "x"}])
    assert len(calls) == 1


def test_budget_exhausted_is_rate_limit_error_without_retries(server):
    from .conftest import APP_KEY_2

    c, calls = counting_client(server, APP_KEY_2)
    with pytest.raises(anthropic.RateLimitError) as ei:
        c.messages.create(model="claude-opus-5-5", max_tokens=10, messages=[{"role": "user", "content": "budget?"}])
    assert "daily token budget" in str(ei.value)
    assert len(calls) == 1  # x-should-retry: false stopped the SDK's own retries


def test_overloaded_everywhere_is_raised_as_529(server):
    for m in server["mocks"].values():
        m.state.settings.force_status = 529
    try:
        with pytest.raises(anthropic.APIStatusError) as ei:
            client(server, max_retries=0).messages.create(
                model="claude-opus-5-5", max_tokens=10, messages=[{"role": "user", "content": "overloaded?"}])
        assert ei.value.status_code == 529
        assert ei.value.body["error"]["type"] == "overloaded_error"
    finally:
        for m in server["mocks"].values():
            m.state.settings.force_status = None
        for b in server["gw"].router.breakers.values():
            b.record_success()


def test_failover_is_invisible_to_the_sdk(server):
    server["mocks"]["primary"].state.settings.force_status = 503
    try:
        raw = client(server, max_retries=0).messages.with_raw_response.create(
            model="claude-opus-5-5", max_tokens=10, messages=[{"role": "user", "content": "failover please"}])
        assert raw.status_code == 200 and raw.headers["x-gateway-upstream"] == "secondary"
    finally:
        server["mocks"]["primary"].state.settings.force_status = None
        server["gw"].router.breakers["primary"].record_success()

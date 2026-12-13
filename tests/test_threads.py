"""Message threads (beta): the API holds the conversation between turns, so a `continue` depends on
state that lives on one upstream. Found when Project 2's agent, which uses threads through the
SDK's tool runner, failed on its second run through the gateway: turn 1 came from the cache under
an id the API had no thread for.

The mocks emulate threads per upstream, as the API does: a continue from an id that upstream didn't
create is a 404 with `error.details.error_code: thread_not_found`.
"""

from .conftest import make_config
from .test_app import Env, body, env, parse_stream, prompt_env  # noqa: F401 (env, prompt_env: fixtures)
from .test_sdk_integration import server  # noqa: F401 (fixture)
from .test_sdk_integration import client as sdk_client

BETA = {"anthropic-beta": "message-threads-2026-08-12"}


def create(text="Turn one", **kw):
    return body(text, thread={"type": "create"}, **kw)


def cont(prev, text="Turn two", **kw):
    return body(text, thread={"type": "continue", "previous_message_id": prev}, **kw)


async def test_threaded_requests_are_never_cached(env):
    a = await env.post(create(), headers=BETA)
    b = await env.post(create(), headers=BETA)
    assert a.status_code == b.status_code == 200
    assert a.headers["x-gateway-cache"] == b.headers["x-gateway-cache"] == "off"
    assert a.json()["id"] != b.json()["id"] and env.upstream_requests("primary") == 2
    assert len(env.gw.exact) == 0
    # and a plain request with the same content isn't answered from a thread reply either
    c = await env.post(body("Turn one"))
    assert c.headers["x-gateway-cache"] == "miss"


async def test_continue_reaches_the_api_and_works(env):
    first = (await env.post(create(), headers=BETA)).json()
    r = await env.post(cont(first["id"]), headers=BETA)
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "primary"
    assert env.gw.thread_upstreams[r.json()["id"]] == "primary"


async def test_continue_goes_to_the_upstream_that_holds_the_thread(env):
    env.mocks["primary"].state.settings.force_status = 529
    first = await env.post(create(), headers=BETA)
    assert first.headers["x-gateway-upstream"] == "secondary"
    env.mocks["primary"].state.settings.force_status = None
    env.gw.router.breakers["primary"].record_success()  # primary is healthy again
    before = env.upstream_requests("primary")
    r = await env.post(cont(first.json()["id"]), headers=BETA)
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "secondary"
    assert env.upstream_requests("primary") == before  # never sent to the upstream without the thread


async def test_pinned_upstream_down_answers_thread_not_found_without_failing_over(env):
    first = (await env.post(create(), headers=BETA)).json()
    env.mocks["primary"].state.settings.force_status = 529
    r = await env.post(cont(first["id"]), headers=BETA)
    assert r.status_code == 404
    err = r.json()["error"]
    assert err["type"] == "not_found_error" and err["details"] == {"error_code": "thread_not_found"}
    assert "replay" in err["message"] and r.headers["x-should-retry"] == "false"
    assert env.upstream_requests("secondary") == 0
    assert env.rows()[-1]["status"] == 404
    assert env.gw.budgets.snapshot("coverage")["reserved_tokens"] == 0


async def test_api_thread_error_is_passed_through_with_its_details(env):
    # An id the gateway never saw (say, it restarted): routed normally, and the API's own answer,
    # details included, reaches the SDK so it can replay. No failover, no retry.
    r = await env.post(cont("msg_unknown"), headers=BETA)
    assert r.status_code == 404
    assert r.json()["error"]["details"] == {"error_code": "thread_not_found"}
    assert r.headers["request-id"].startswith("req_mock_err_")
    assert env.upstream_requests("primary") == 1 and env.upstream_requests("secondary") == 0


async def test_thread_conflict_is_not_retried(env):
    first = (await env.post(create(), headers=BETA)).json()
    assert (await env.post(cont(first["id"]), headers=BETA)).status_code == 200
    before = env.upstream_requests("primary")
    r = await env.post(cont(first["id"], "Again"), headers=BETA)  # 409 is normally retryable
    assert r.status_code == 409 and r.json()["error"]["details"]["error_code"] == "thread_already_continued"
    assert env.upstream_requests("primary") == before + 1 and env.upstream_requests("secondary") == 0
    assert env.gw.router.breakers["primary"].failures == 0  # not the upstream's fault


async def test_continue_may_send_no_messages(env):
    first = (await env.post(create(), headers=BETA)).json()
    r = await env.post({**cont(first["id"]), "messages": []}, headers=BETA)
    assert r.status_code == 200
    # outside a continue, empty messages are still refused
    assert (await env.post({**create(), "messages": []}, headers=BETA)).status_code == 400


async def test_continue_needs_a_previous_message_id(env):
    for bad in (None, "", 5):
        r = await env.post(body(thread={"type": "continue", "previous_message_id": bad}), headers=BETA)
        assert r.status_code == 400 and "previous_message_id" in r.json()["error"]["message"]


async def test_threaded_requests_never_fall_back_to_another_model(mocks):
    cfg = make_config(routing={"attempts_per_upstream": 1, "model_fallbacks": {"claude-opus-5-5": ["claude-sonnet-5-5"]}})
    cfg.apps[0].allow_model_fallback = True
    for u in cfg.upstreams:
        u.models = ["claude-sonnet-*"]
    e = Env(mocks, cfg)
    assert (await e.post(body())).headers["x-gateway-model-fallback"] == "true"  # plain request: falls back
    r = await e.post(create(), headers=BETA)
    assert r.status_code == 404 and "no configured upstream" in r.json()["error"]["message"]


async def test_streamed_thread_reply_is_remembered(env):
    env.mocks["primary"].state.settings.force_status = 529
    raw = await env.post(create(stream=True), headers=BETA)
    acc, _ = parse_stream(raw.content)
    assert raw.headers["x-gateway-upstream"] == "secondary"
    assert env.gw.thread_upstreams[acc.result()["id"]] == "secondary"
    env.mocks["primary"].state.settings.force_status = None
    env.gw.router.breakers["primary"].record_success()
    r = await env.post(cont(acc.result()["id"]), headers=BETA)
    assert r.status_code == 200 and r.headers["x-gateway-upstream"] == "secondary"


async def test_thread_map_is_bounded(env):
    env.gw.max_threads = 3
    ids = [(await env.post(create(f"q{i}"), headers=BETA)).json()["id"] for i in range(5)]
    assert list(env.gw.thread_upstreams) == ids[2:]


async def test_prompt_header_is_not_resent_on_a_continue(prompt_env):  # noqa: F811
    h = {**BETA, "x-gateway-prompt": "answer"}
    first = await prompt_env.post(create(), headers=h)
    assert prompt_env.mocks["primary"].state.bodies[-1]["body"]["system"][0]["text"] == "You are version two."
    r = await prompt_env.post(cont(first.json()["id"]), headers=h)
    assert r.status_code == 200
    assert "system" not in prompt_env.mocks["primary"].state.bodies[-1]["body"]


def test_sdk_thread_survives_the_upstream_outage(server):  # noqa: F811
    """The real SDK thread helper through the gateway: turn 1 on primary, primary goes down, turn 2
    gets thread_not_found, the SDK replays the conversation as a new thread, and secondary answers."""
    primary = server["mocks"]["primary"].state.settings
    c = sdk_client(server, max_retries=0)
    t = c.beta.messages.thread(model="claude-opus-5-5", max_tokens=100)
    one = t.send({"role": "user", "content": "First question about CPAP"})
    assert server["gw"].thread_upstreams[one.id] == "primary"
    primary.force_status = 529
    try:
        two = t.send({"role": "user", "content": "And a follow-up"})
    finally:
        primary.force_status = None
        server["gw"].router.breakers["primary"].record_success()
    assert server["gw"].thread_upstreams[two.id] == "secondary"
    sent = server["mocks"]["secondary"].state.bodies[-1]["body"]
    assert sent["thread"] == {"type": "create"} and len(sent["messages"]) == 3  # the whole conversation, replayed
    assert t.previous_message_id == two.id


def test_sdk_thread_after_a_cache_hit_on_the_same_question(server):  # noqa: F811
    """The failure seen with Project 2: the same first turn asked twice. Both threads must work."""
    c = sdk_client(server, max_retries=0)
    for _ in range(2):
        t = c.beta.messages.thread(model="claude-opus-5-5", max_tokens=100)
        t.send({"role": "user", "content": "Same first turn every time"})
        assert t.send({"role": "user", "content": "Second turn"}).content


def test_threads_do_not_go_to_an_openai_compatible_upstream():
    from llm_gateway.config import UpstreamConfig
    from llm_gateway.upstreams.openai_compat import OpenAICompatUpstream
    up = OpenAICompatUpstream(UpstreamConfig(name="local", kind="openai_compat", base_url="http://x",
                                             auth={"type": "none"}), client=None)
    assert "thread" in (up.ineligible_reason(create()) or "")


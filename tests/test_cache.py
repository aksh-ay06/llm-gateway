import numpy as np
import pytest

from llm_gateway.cache.embed import HashingEmbedder
from llm_gateway.cache.exact import ExactCache
from llm_gateway.cache.policy import (
    exact_key,
    request_uses_live_tools,
    response_cacheable,
    semantic_query_text,
    semantic_scope,
)
from llm_gateway.cache.semantic import SemanticCache, hard_tokens, negations


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


BODY = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": [{"role": "user", "content": "Is CPAP covered?"}]}
MSG = {"type": "message", "stop_reason": "end_turn", "content": [{"type": "text", "text": "yes"}]}


# --- keys --------------------------------------------------------------------------------------

def test_exact_key_ignores_stream_metadata_and_key_order():
    a = exact_key("app", BODY, {})
    b = exact_key("app", {"messages": BODY["messages"], "stream": True, "metadata": {"user_id": "u"},
                          "max_tokens": 100, "model": "claude-opus-5-5"}, {})
    assert a == b


def test_exact_key_is_per_app():
    assert exact_key("a", BODY, {}) != exact_key("b", BODY, {})


@pytest.mark.parametrize("change", [{"max_tokens": 101}, {"model": "claude-haiku-5-5"}, {"system": "x"},
                                    {"temperature": 0}, {"messages": [{"role": "user", "content": "Is CPAP covered? "}]}])
def test_exact_key_changes_with_anything_that_affects_output(change):
    assert exact_key("app", BODY, {}) != exact_key("app", {**BODY, **change}, {})


def test_exact_key_beta_headers_order_insensitive_but_significant():
    k1 = exact_key("app", BODY, {"anthropic-beta": "a, b"})
    assert k1 == exact_key("app", BODY, {"Anthropic-Beta": "b,a"})
    assert k1 != exact_key("app", BODY, {})
    assert exact_key("app", BODY, {"anthropic-version": "2026-10-21"}) != exact_key("app", BODY, {})


def test_semantic_scope_ignores_question_and_max_tokens_but_not_system():
    other_q = {**BODY, "messages": [{"role": "user", "content": "different"}], "max_tokens": 5}
    assert semantic_scope("app", BODY, {}) == semantic_scope("app", other_q, {})
    assert semantic_scope("app", BODY, {}) != semantic_scope("app", {**BODY, "system": "s"}, {})
    assert semantic_scope("app", BODY, {}) != semantic_scope("app", {**BODY, "output_config": {"format": {}}}, {})


# --- cacheability ------------------------------------------------------------------------------

@pytest.mark.parametrize("stop, ok", [("end_turn", True), ("stop_sequence", True), ("tool_use", True),
                                      ("max_tokens", False), ("refusal", False), ("pause_turn", False), (None, False)])
def test_response_cacheable_by_stop_reason(stop, ok):
    assert response_cacheable({**MSG, "stop_reason": stop}) is ok


def test_live_server_tool_results_not_cacheable():
    msg = {**MSG, "content": [{"type": "web_search_tool_result", "content": []}, {"type": "text", "text": "x"}]}
    assert response_cacheable(msg) is False


@pytest.mark.parametrize("tools, live", [([{"name": "lookup", "input_schema": {}}], False),
                                          ([{"type": "custom", "name": "x"}], False),
                                          ([{"type": "web_search_20260318", "name": "web_search"}], True)])
def test_request_live_tools(tools, live):
    assert request_uses_live_tools({**BODY, "tools": tools}) is live


def test_mcp_servers_count_as_live():
    assert request_uses_live_tools({**BODY, "mcp_servers": [{"url": "x"}]})


@pytest.mark.parametrize(
    "body, expected",
    [
        (BODY, "Is CPAP covered?"),
        ({**BODY, "messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]}, "a\nb"),
        ({**BODY, "messages": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}]}, None),
        ({**BODY, "messages": [{"role": "user", "content": [{"type": "image"}]}]}, None),
        ({**BODY, "messages": [{"role": "user", "content": "   "}]}, None),
        ({**BODY, "messages": [{"role": "user", "content": []}]}, None),
        ({**BODY, "tools": [{"name": "t"}]}, None),
        ({**BODY, "messages": []}, None),
        ({**BODY, "messages": "nope"}, None),
    ],
)
def test_semantic_query_text(body, expected):
    assert semantic_query_text(body) == expected


# --- exact cache -------------------------------------------------------------------------------

def test_exact_hit_miss_and_ttl():
    clock = Clock()
    c = ExactCache(ttl_s=10, max_entries=10, clock=clock)
    assert c.get("k") is None
    c.put("k", MSG, 0.01, "primary")
    hit = c.get("k")
    assert hit.message == MSG and hit.cost_usd == 0.01 and hit.upstream == "primary"
    clock.t = 10.0
    assert c.get("k") is None and len(c) == 0


def test_exact_lru_eviction_keeps_recently_used():
    c = ExactCache(ttl_s=100, max_entries=2)
    c.put("a", MSG, 0)
    c.put("b", MSG, 0)
    c.get("a")
    c.put("c", MSG, 0)
    assert c.get("b") is None and c.get("a") and c.get("c") and c.evictions == 1


def test_exact_returns_copies():
    c = ExactCache(ttl_s=100, max_entries=2)
    original = {"content": [{"text": "x"}]}
    c.put("a", original, 0)
    original["content"][0]["text"] = "mutated after put"
    got = c.get("a")
    got.message["content"][0]["text"] = "mutated by caller"
    assert c.get("a").message["content"][0]["text"] == "x"


# --- embedder ----------------------------------------------------------------------------------

def test_hashing_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder(256)
    v = e.embed("Is CPAP covered for sleep apnea?")
    assert np.allclose(v, e.embed("Is CPAP covered for sleep apnea?"))
    assert abs(np.linalg.norm(v) - 1) < 1e-5


def test_hashing_embedder_empty_and_stopword_only_text():
    e = HashingEmbedder(256)
    assert not e.embed("").any()
    assert not e.embed("is the a of").any()


def test_paraphrase_scores_higher_than_unrelated():
    e = HashingEmbedder(1024)
    q = e.embed("Is CPAP covered for obstructive sleep apnea?")
    para = e.embed("is cpap covered for obstructive sleep apnoea")
    unrelated = e.embed("How many acupuncture visits are allowed per year?")
    assert float(q @ para) > 0.7 and float(q @ unrelated) < 0.3


# --- semantic cache ----------------------------------------------------------------------------

@pytest.fixture
def sem():
    return SemanticCache(HashingEmbedder(1024), ttl_s=100, max_entries_per_scope=100)


def test_semantic_hit_on_rewording(sem):
    sem.add("s", "Is CPAP covered for obstructive sleep apnea?", MSG, 0.02)
    hit = sem.lookup("s", "is CPAP covered for obstructive sleep apnoea", threshold=0.75)
    assert hit and hit.message == MSG and hit.cost_usd == 0.02 and hit.similarity >= 0.75


def test_semantic_miss_below_threshold(sem):
    sem.add("s", "Is CPAP covered for obstructive sleep apnea?", MSG, 0.02)
    assert sem.lookup("s", "How many acupuncture visits per year?", threshold=0.8) is None


def test_semantic_scopes_are_isolated(sem):
    sem.add("s1", "Is CPAP covered?", MSG, 0)
    assert sem.lookup("s2", "Is CPAP covered?", threshold=0.5) is None


def test_different_codes_never_match(sem):
    sem.add("s", "Is CPT 99213 covered for telehealth?", MSG, 0)
    assert sem.lookup("s", "Is CPT 99214 covered for telehealth?", threshold=0.5) is None
    assert sem.guard_rejections == 1
    assert sem.lookup("s", "is cpt 99213 covered for telehealth", threshold=0.5) is not None


def test_amounts_and_dates_are_hard_tokens():
    assert hard_tokens("Claim C-1042 for $250 on 2026-03-01") == {"1042", "250", "2026", "03", "01"}
    assert hard_tokens("HCPCS E0601") == {"e0601"}


def test_negation_never_matches_its_opposite(sem):
    sem.add("s", "Is acupuncture covered for chronic low back pain?", MSG, 0)
    assert sem.lookup("s", "Is acupuncture not covered for chronic low back pain?", threshold=0.5) is None
    assert sem.lookup("s", "Isn't acupuncture covered for chronic low back pain?", threshold=0.5) is None
    assert negations("it doesn't and won't") == {"doesn't", "won't"}


def test_guard_falls_through_to_next_best_candidate(sem):
    sem.add("s", "Is CPT 99214 covered for telehealth visits?", {"v": 1}, 0)
    sem.add("s", "Is CPT 99213 covered for telehealth?", {"v": 2}, 0)
    hit = sem.lookup("s", "Is CPT 99213 covered for telehealth visits?", threshold=0.5)
    assert hit.message == {"v": 2}


def test_threshold_one_needs_identical_vector(sem):
    sem.add("s", "Is CPAP covered?", MSG, 0)
    assert sem.lookup("s", "is cpap covered", threshold=1.0 - 1e-6) is not None  # same tokens
    assert sem.lookup("s", "Is CPAP coverage available?", threshold=1.0 - 1e-6) is None


def test_semantic_ttl_expiry():
    clock = Clock()
    c = SemanticCache(HashingEmbedder(256), ttl_s=5, max_entries_per_scope=10, clock=clock)
    c.add("s", "Is CPAP covered?", MSG, 0)
    clock.t = 3
    c.add("s", "Is acupuncture covered?", MSG, 0)
    clock.t = 5
    assert c.lookup("s", "Is CPAP covered?", threshold=0.99) is None
    assert c.lookup("s", "Is acupuncture covered?", threshold=0.99) is not None
    assert len(c) == 1


def test_semantic_eviction_and_growth():
    c = SemanticCache(HashingEmbedder(64), ttl_s=100, max_entries_per_scope=40)
    for i in range(100):
        c.add("s", f"question number {i} about topic t{i}", {"i": i}, 0)
    assert len(c) <= 40 and c.evictions >= 60
    # The newest survive and still match against the right vector after the shifts.
    hit = c.lookup("s", "question number 99 about topic t99", threshold=0.99)
    assert hit and hit.message == {"i": 99}
    assert c.lookup("s", "question number 0 about topic t0", threshold=0.99) is None


def test_semantic_returns_copies(sem):
    msg = {"content": [{"text": "x"}]}
    sem.add("s", "Is CPAP covered?", msg, 0)
    sem.lookup("s", "Is CPAP covered?", threshold=0.9).message["content"][0]["text"] = "changed"
    assert sem.lookup("s", "Is CPAP covered?", threshold=0.9).message["content"][0]["text"] == "x"


def test_calibrated_default_threshold_has_no_false_hits_on_the_pair_set():
    """Locks in evals/calibrate_semantic.py: a change to the embedder must not bring back false hits."""
    import json
    from pathlib import Path

    from llm_gateway.config import SemanticCacheConfig

    pairs = [json.loads(line) for line in (Path(__file__).parents[1] / "evals" / "semantic_pairs.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    threshold = SemanticCacheConfig().threshold
    hits = {True: 0, False: 0}
    for p in pairs:
        c = SemanticCache(HashingEmbedder(1024), ttl_s=100, max_entries_per_scope=10)
        c.add("s", p["a"], MSG, 0)
        if c.lookup("s", p["b"], threshold=threshold):
            hits[p["same"]] += 1
    assert hits[False] == 0
    assert hits[True] / sum(p["same"] for p in pairs) >= 0.33

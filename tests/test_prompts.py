import random
from collections import Counter

import pytest

from llm_gateway.config import PromptPolicy
from llm_gateway.errors import GatewayError
from llm_gateway.prompts import PromptRegistry, apply_prompt, fingerprint


@pytest.fixture
def root(tmp_path):
    d = tmp_path / "prompts" / "answer"
    d.mkdir(parents=True)
    (d / "v1.md").write_text("You are v1.\n", encoding="utf-8")
    (d / "v2.md").write_text("You are v2.", encoding="utf-8")
    (d / "v3.md").write_text("You are v3 (draft).", encoding="utf-8")
    other = tmp_path / "prompts" / "unlisted"
    other.mkdir()
    (other / "a.md").write_text("unlisted prompt", encoding="utf-8")
    return tmp_path / "prompts"


def reg(root, versions):
    return PromptRegistry(root, {"answer": PromptPolicy(versions=versions)})


def test_pinned_single_version(root):
    r = reg(root, {"v2": 1.0})
    assert all(r.resolve("answer", None).version == "v2" for _ in range(50))


def test_text_is_stripped_and_hashed(root):
    pv = reg(root, {"v1": 1}).resolve("answer@v1", None)
    assert pv.text == "You are v1." and len(pv.sha) == 12


def test_weighted_split_is_roughly_right(root):
    r = reg(root, {"v1": 0.8, "v2": 0.2})
    rng = random.Random(0)
    counts = Counter(r.resolve("answer", None, rng).version for _ in range(5000))
    assert 0.77 < counts["v1"] / 5000 < 0.83


def test_zero_weight_version_never_picked_but_can_be_pinned(root):
    r = reg(root, {"v1": 1.0, "v3": 0.0})
    rng = random.Random(1)
    assert {r.resolve("answer", None, rng).version for _ in range(500)} == {"v1"}
    assert r.resolve("answer@v3", None).version == "v3"


def test_sticky_key_gives_stable_assignment_and_spreads_users(root):
    r = reg(root, {"v1": 0.5, "v2": 0.5})
    assert len({r.resolve("answer", "user-42").version for _ in range(20)}) == 1
    picks = Counter(r.resolve("answer", f"user-{i}").version for i in range(2000))
    assert 0.45 < picks["v1"] / 2000 < 0.55


def test_case_and_whitespace_in_header(root):
    assert reg(root, {"v1": 1}).resolve("  ANSWER@V2 ", None).version == "v2"


@pytest.mark.parametrize("header, match", [("", "invalid"), ("@v1", "invalid"), ("answer@v9", "no version"),
                                           ("nope", "unknown prompt"), ("answer/../x", "invalid"), ("unlisted", "no traffic policy")])
def test_bad_headers(root, header, match):
    with pytest.raises(GatewayError, match=match) as ei:
        reg(root, {"v1": 1}).resolve(header, None)
    assert ei.value.status == 400


def test_unlisted_prompt_can_still_be_pinned(root):
    assert reg(root, {"v1": 1}).resolve("unlisted@a", None).text == "unlisted prompt"


def test_missing_file_for_configured_version_fails_at_load(root):
    with pytest.raises(GatewayError, match="no file for versions"):
        reg(root, {"v1": 0.5, "v7": 0.5})


def test_empty_prompt_file_fails(root):
    (root / "answer" / "v4.md").write_text("   \n", encoding="utf-8")
    with pytest.raises(GatewayError, match="empty"):
        reg(root, {"v1": 1})


def test_missing_root_with_policies_fails(tmp_path):
    with pytest.raises(GatewayError):
        PromptRegistry(tmp_path / "none", {"answer": PromptPolicy(versions={"v1": 1})})
    assert PromptRegistry(tmp_path / "none", {}).listing() == {}


def test_reload_picks_up_edits(root):
    r = reg(root, {"v1": 1})
    sha = r.resolve("answer", None).sha
    (root / "answer" / "v1.md").write_text("You are v1, edited.", encoding="utf-8")
    r.reload()
    assert r.resolve("answer", None).sha != sha


def test_listing(root):
    lst = reg(root, {"v1": 0.7, "v2": 0.3}).listing()
    assert lst["answer"]["v1"]["weight"] == 0.7 and lst["answer"]["v3"]["weight"] == 0.0
    assert lst["unlisted"]["a"]["weight"] == 0.0


def test_apply_prompt_sets_cached_system_block(root):
    pv = reg(root, {"v1": 1}).resolve("answer", None)
    body = apply_prompt({"model": "m", "messages": []}, pv)
    assert body["system"] == [{"type": "text", "text": "You are v1.", "cache_control": {"type": "ephemeral"}}]


def test_apply_prompt_refuses_both(root):
    pv = reg(root, {"v1": 1}).resolve("answer", None)
    with pytest.raises(GatewayError, match="either"):
        apply_prompt({"system": "mine", "messages": []}, pv)


def test_fingerprint():
    assert fingerprint(None) is None and fingerprint("") is None
    a = fingerprint("Be terse.")
    assert a.startswith("sha:") and a == fingerprint([{"type": "text", "text": "Be terse.", "cache_control": {}}])
    assert a != fingerprint("Be verbose.")


def test_shipped_prompts_load():
    from pathlib import Path

    root = Path(__file__).resolve().parents[1] / "prompts"
    r = PromptRegistry(root, {"coverage-answer": PromptPolicy(versions={"v2": 1.0})})
    assert r.resolve("coverage-answer@v1", None).text.startswith("You help claims reviewers")

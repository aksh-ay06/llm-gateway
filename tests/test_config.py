import hashlib

import pytest

from llm_gateway.config import ConfigError, expand_env, load_config, parse_config

KEY_HASH = hashlib.sha256(b"k1").hexdigest()


def base(**over):
    raw = {
        "upstreams": [{"name": "a", "base_url": "http://up-a"}],
        "apps": [{"name": "app1", "key_sha256": KEY_HASH}],
    }
    raw.update(over)
    return raw


def test_minimal_config_gets_defaults():
    cfg = parse_config(base())
    assert cfg.routing.attempts_per_upstream == 2
    assert cfg.cache.exact.enabled and cfg.cache.semantic.enabled
    assert cfg.apps[0].cache.semantic is False  # semantic cache is opt-in per app
    assert cfg.upstreams[0].auth.type == "none"


def test_env_expansion_with_default_and_nesting():
    env = {"HOST": "h"}
    out = expand_env({"a": ["http://${HOST}:${PORT:-8080}"], "b": 3}, env)
    assert out == {"a": ["http://h:8080"], "b": 3}


def test_env_expansion_unset_without_default_fails():
    with pytest.raises(ConfigError, match="MISSING"):
        expand_env("${MISSING}", {})


def test_env_empty_default_is_allowed():
    assert expand_env("x${E:-}y", {}) == "xy"


def test_base_url_trailing_slash_removed_and_scheme_required():
    cfg = parse_config(base(upstreams=[{"name": "a", "base_url": "https://x.example/"}]))
    assert cfg.upstreams[0].base_url == "https://x.example"
    with pytest.raises(ConfigError, match="http"):
        parse_config(base(upstreams=[{"name": "a", "base_url": "x.example"}]))


@pytest.mark.parametrize(
    "over, match",
    [
        ({"upstreams": [{"name": "a", "base_url": "http://x"}, {"name": "a", "base_url": "http://y"}]}, "duplicate upstream"),
        ({"upstreams": [{"name": "a", "base_url": "http://x", "enabled": False}]}, "enabled"),
        ({"apps": []}, "at least one app"),
        ({"apps": [{"name": "x", "key_sha256": KEY_HASH}, {"name": "x", "key_sha256": "0" * 64}]}, "duplicate app"),
        ({"apps": [{"name": "x", "key_sha256": KEY_HASH}, {"name": "y", "key_sha256": KEY_HASH}]}, "duplicate app key hash"),
        ({"apps": [{"name": "x"}]}, "exactly one"),
        ({"apps": [{"name": "x", "key_env": "E", "key_sha256": KEY_HASH}]}, "exactly one"),
        ({"apps": [{"name": "x", "key_sha256": "ABC"}]}, "64 lowercase hex"),
        ({"apps": [{"name": "x", "key_sha256": KEY_HASH, "daily_usd_budget": -1}]}, "greater than or equal"),
        ({"routing": {"model_fallbacks": {"m": ["m"]}}}, "own fallback"),
        ({"routing": {"attempts_per_upstream": 0}}, "greater than or equal"),
        ({"cache": {"semantic": {"threshold": 0}}}, "greater than"),
        ({"cache": {"semantic": {"threshold": 1.5}}}, "less than or equal"),
        ({"prompts": {"p": {"versions": {}}}}, "at least one version"),
        ({"prompts": {"p": {"versions": {"v1": 0}}}}, "more than zero"),
        ({"prompts": {"p": {"versions": {"v1": -1, "v2": 2}}}}, "negative"),
        ({"surprise": 1}, "Extra inputs"),
        ({"upstreams": [{"name": "a", "base_url": "http://x", "auth": {"type": "x_api_key"}}]}, "needs `env`"),
    ],
)
def test_invalid_configs_are_rejected(over, match):
    with pytest.raises(ConfigError, match=match):
        parse_config(base(**over))


def test_upstream_serves_globs_and_model_map():
    cfg = parse_config(
        base(upstreams=[{"name": "a", "base_url": "http://x", "models": ["llama*"], "model_map": {"claude-haiku-5-5": "llama3.1"}}])
    )
    up = cfg.upstreams[0]
    assert up.serves("claude-haiku-5-5")  # via model_map
    assert up.serves("llama3.2")
    assert not up.serves("claude-opus-5-5")


def test_app_allowed_models():
    cfg = parse_config(base(apps=[{"name": "x", "key_sha256": KEY_HASH, "allowed_models": ["claude-haiku-*"]}]))
    assert cfg.apps[0].allows_model("claude-haiku-5-5")
    assert not cfg.apps[0].allows_model("claude-opus-5-5")


def test_runtime_key_checks(monkeypatch):
    monkeypatch.setenv("K1", "same")
    monkeypatch.setenv("K2", "same")
    monkeypatch.delenv("K3", raising=False)
    cfg = parse_config(base(apps=[{"name": "a", "key_env": "K1"}, {"name": "b", "key_env": "K2"}, {"name": "c", "key_env": "K3"}]))
    problems = cfg.check_runtime_keys()
    assert any("share the same key" in p for p in problems)
    assert any("K3 is not set" in p for p in problems)


def test_credential_from_env(monkeypatch):
    monkeypatch.setenv("UPKEY", "secret")
    cfg = parse_config(base(upstreams=[{"name": "a", "base_url": "http://x", "auth": {"type": "x_api_key", "env": "UPKEY"}}]))
    assert cfg.upstreams[0].auth.credential() == "secret"
    monkeypatch.setenv("UPKEY", "")
    assert cfg.upstreams[0].auth.credential() is None


def test_load_config_file_errors(tmp_path):
    with pytest.raises(ConfigError, match="not found"):
        load_config(tmp_path / "nope.yaml")
    bad = tmp_path / "bad.yaml"
    bad.write_text("a: [unclosed", encoding="utf-8")
    with pytest.raises(ConfigError, match="invalid YAML"):
        load_config(bad)
    scalar = tmp_path / "scalar.yaml"
    scalar.write_text("42", encoding="utf-8")
    with pytest.raises(ConfigError, match="mapping"):
        load_config(scalar)


def test_shipped_example_config_is_valid(monkeypatch):
    from pathlib import Path

    for name in ("GATEWAY_KEY_COVERAGE", "GATEWAY_KEY_TRIAGE", "GATEWAY_KEY_EXTRACT", "GATEWAY_KEY_LOADTEST"):
        monkeypatch.setenv(name, name.lower())
    root = Path(__file__).resolve().parents[1]
    for path in sorted((root / "config").glob("*.yaml")):
        cfg = load_config(path)
        assert cfg.apps, path

import hashlib
import io

import pytest

from llm_gateway.cli import main


def test_new_key(capsys):
    assert main(["new-key"]) == 0
    out = capsys.readouterr().out.split()
    key, sha = out[1], out[3]
    assert key.startswith("gw-") and hashlib.sha256(key.encode()).hexdigest() == sha


def test_hash_key(monkeypatch, capsys):
    monkeypatch.setattr("sys.stdin", io.StringIO("secret\n"))
    assert main(["hash-key"]) == 0
    assert capsys.readouterr().out.strip() == hashlib.sha256(b"secret").hexdigest()
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))
    assert main(["hash-key"]) == 2


def test_check_config_shipped_files(monkeypatch, capsys):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("ANTHROPIC_API_KEY_SECONDARY", "k2")
    monkeypatch.setenv("SECONDARY_BASE_URL", "https://example.invalid")
    for env in ("GATEWAY_KEY_COVERAGE", "GATEWAY_KEY_TRIAGE", "GATEWAY_KEY_EXTRACT", "GATEWAY_KEY_LOADTEST",
                "GATEWAY_KEY_COVERAGE_EVALS", "GATEWAY_KEY_TRIAGE_EVALS", "GATEWAY_KEY_EXTRACT_EVALS"):
        monkeypatch.setenv(env, env.lower())
    for path in ("config/gateway.yaml", "config/loadtest.yaml"):
        assert main(["check-config", "--config", path]) == 0, capsys.readouterr()
        assert capsys.readouterr().out.startswith("ok:")


def test_check_config_errors(tmp_path, capsys):
    assert main(["check-config", "--config", str(tmp_path / "missing.yaml")]) == 2
    bad = tmp_path / "bad.yaml"
    bad.write_text("upstreams: []\napps: []\n")
    assert main(["check-config", "--config", str(bad)]) == 2
    assert "config error" in capsys.readouterr().err


def test_serve_refuses_many_workers(capsys, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k1")
    monkeypatch.setenv("ANTHROPIC_API_KEY_SECONDARY", "k2")
    monkeypatch.setenv("SECONDARY_BASE_URL", "https://example.invalid")
    assert main(["serve", "--workers", "4"]) == 2
    assert "one worker" in capsys.readouterr().err


def test_unknown_args():
    with pytest.raises(SystemExit):
        main(["new-key", "--nope"])

"""Gateway configuration: a YAML file, validated with Pydantic.

Secrets never live in the file. Strings may reference environment variables as ``${NAME}`` or
``${NAME:-default}``; app keys are read from an environment variable or given as a SHA-256 hash.
"""

from __future__ import annotations

import hashlib
import os
import re
from fnmatch import fnmatchcase
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

_ENV_REF = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}")


class ConfigError(ValueError):
    """The configuration file is missing, malformed or inconsistent."""


def expand_env(value: Any, environ: dict[str, str] | None = None) -> Any:
    """Replace ``${VAR}`` and ``${VAR:-default}`` in every string of a nested structure.

    A reference to an unset variable with no default is an error: a silently empty base URL or key
    would only fail later, far from the cause.
    """
    env = os.environ if environ is None else environ
    if isinstance(value, str):

        def sub(m: re.Match[str]) -> str:
            name, default = m.group(1), m.group(2)
            if name in env:
                return env[name]
            if default is not None:
                return default
            raise ConfigError(f"environment variable {name} is not set and has no default")

        return _ENV_REF.sub(sub, value)
    if isinstance(value, list):
        return [expand_env(v, env) for v in value]
    if isinstance(value, dict):
        return {k: expand_env(v, env) for k, v in value.items()}
    return value


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UpstreamAuth(_Strict):
    # x_api_key: Anthropic API key in `x-api-key`. bearer: `Authorization: Bearer` (OAuth token,
    # or an OpenAI-compatible server). none: no credential (local mock, local vLLM).
    type: Literal["x_api_key", "bearer", "none"] = "x_api_key"
    env: str | None = None

    @model_validator(mode="after")
    def _env_required(self) -> "UpstreamAuth":
        if self.type != "none" and not self.env:
            raise ValueError(f"auth type {self.type} needs `env`, the variable holding the credential")
        return self

    def credential(self) -> str | None:
        if self.type == "none":
            return None
        value = os.environ.get(self.env or "")
        return value or None


class UpstreamConfig(_Strict):
    name: str
    kind: Literal["anthropic", "openai_compat"] = "anthropic"
    base_url: str
    auth: UpstreamAuth = Field(default_factory=lambda: UpstreamAuth(type="none"))
    # Glob patterns for the models this upstream serves, after model_map is applied.
    models: list[str] = Field(default_factory=lambda: ["*"])
    # Rename a requested model for this upstream (an OpenAI-compatible server names models its own way).
    model_map: dict[str, str] = Field(default_factory=dict)
    timeout_s: float = Field(600.0, gt=0)
    connect_timeout_s: float = Field(5.0, gt=0)
    enabled: bool = True

    @field_validator("base_url")
    @classmethod
    def _strip_slash(cls, v: str) -> str:
        if not v.startswith(("http://", "https://")):
            raise ValueError("base_url must start with http:// or https://")
        return v.rstrip("/")

    def serves(self, model: str) -> bool:
        target = self.model_map.get(model, model)
        return any(fnmatchcase(target, pat) or fnmatchcase(model, pat) for pat in self.models)


class BreakerConfig(_Strict):
    failure_threshold: int = Field(5, ge=1)
    cooldown_s: float = Field(30.0, gt=0)


class RoutingConfig(_Strict):
    attempts_per_upstream: int = Field(2, ge=1, le=10)
    backoff_base_s: float = Field(0.25, ge=0)
    backoff_max_s: float = Field(4.0, ge=0)
    # A retry-after longer than this skips straight to the next upstream instead of waiting.
    max_retry_after_s: float = Field(10.0, ge=0)
    breaker: BreakerConfig = Field(default_factory=BreakerConfig)
    # Cheaper models to try when every upstream fails for the requested one. Apps opt in.
    model_fallbacks: dict[str, list[str]] = Field(default_factory=dict)


class ExactCacheConfig(_Strict):
    enabled: bool = True
    ttl_s: float = Field(3600.0, gt=0)
    max_entries: int = Field(10_000, ge=1)


class SemanticCacheConfig(_Strict):
    enabled: bool = True
    # 0.90 for the hashing embedder, 0.975 for bge-small: see evals/calibrate_semantic.py.
    threshold: float = Field(0.90, gt=0, le=1)
    ttl_s: float = Field(3600.0, gt=0)
    max_entries_per_scope: int = Field(5_000, ge=1)
    embedder: Literal["hashing", "sentence-transformers"] = "hashing"
    embedder_model: str = "BAAI/bge-small-en-v1.5"
    dims: int = Field(1024, ge=64, le=65536)


class CacheConfig(_Strict):
    exact: ExactCacheConfig = Field(default_factory=ExactCacheConfig)
    semantic: SemanticCacheConfig = Field(default_factory=SemanticCacheConfig)


class AppCachePolicy(_Strict):
    exact: bool = True
    # Off by default: a paraphrase match is only safe when near-identical questions really do
    # have the same answer. Each app has to opt in.
    semantic: bool = False
    semantic_threshold: float | None = Field(None, gt=0, le=1)


class AppConfig(_Strict):
    name: str
    key_env: str | None = None
    key_sha256: str | None = None
    daily_token_budget: int | None = Field(None, ge=0)
    daily_usd_budget: float | None = Field(None, ge=0)
    requests_per_minute: int | None = Field(None, ge=1)
    # Output tokens reserved per in-flight request when checking the budget, capped so a large
    # max_tokens doesn't lock out everyone else.
    reserve_output_tokens: int = Field(4096, ge=0)
    allowed_models: list[str] = Field(default_factory=lambda: ["*"])
    allow_model_fallback: bool = False
    cache: AppCachePolicy = Field(default_factory=AppCachePolicy)

    @model_validator(mode="after")
    def _one_key_source(self) -> "AppConfig":
        if bool(self.key_env) == bool(self.key_sha256):
            raise ValueError(f"app {self.name}: set exactly one of key_env or key_sha256")
        if self.key_sha256 and not re.fullmatch(r"[0-9a-f]{64}", self.key_sha256):
            raise ValueError(f"app {self.name}: key_sha256 must be 64 lowercase hex characters")
        return self

    def key_hash(self) -> str | None:
        """SHA-256 of this app's key, or None if its env var is unset (the app can't log in)."""
        if self.key_sha256:
            return self.key_sha256
        raw = os.environ.get(self.key_env or "")
        return hashlib.sha256(raw.encode()).hexdigest() if raw else None

    def allows_model(self, model: str) -> bool:
        return any(fnmatchcase(model, pat) for pat in self.allowed_models)


class PromptPolicy(_Strict):
    # Version name -> traffic weight. One version with weight 1 pins it.
    versions: dict[str, float]

    @field_validator("versions")
    @classmethod
    def _weights(cls, v: dict[str, float]) -> dict[str, float]:
        if not v:
            raise ValueError("a prompt needs at least one version")
        if any(w < 0 for w in v.values()):
            raise ValueError("version weights cannot be negative")
        if sum(v.values()) <= 0:
            raise ValueError("version weights must add up to more than zero")
        return v


class ServerConfig(_Strict):
    ledger_path: str = "data/usage.sqlite"
    log_path: str | None = "logs/requests.jsonl"
    # Bodies over this size are refused with 413 before any parsing.
    max_body_bytes: int = Field(32 * 1024 * 1024, ge=1024)
    # Concurrent connections to each upstream. A request beyond this waits for a free connection.
    upstream_max_connections: int = Field(100, ge=1, le=10_000)
    # HTTP client for upstream calls: aiohttp's pool, or httpx's own (see upstreams/transport.py).
    upstream_http: Literal["aiohttp", "httpx"] = "aiohttp"
    otlp_endpoint: str | None = None
    service_name: str = "llm-gateway"
    # Keys that may read /admin and /dashboard. Unset means those pages are open (local use only).
    admin_key_env: str | None = None


class GatewayConfig(_Strict):
    server: ServerConfig = Field(default_factory=ServerConfig)
    upstreams: list[UpstreamConfig]
    routing: RoutingConfig = Field(default_factory=RoutingConfig)
    cache: CacheConfig = Field(default_factory=CacheConfig)
    apps: list[AppConfig]
    prompts_dir: str = "prompts"
    prompts: dict[str, PromptPolicy] = Field(default_factory=dict)
    # Per-model price overrides, in USD per million tokens. See pricing.py.
    pricing: dict[str, dict[str, float]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _consistency(self) -> "GatewayConfig":
        if not any(u.enabled for u in self.upstreams):
            raise ValueError("at least one upstream must be enabled")
        _no_duplicates([u.name for u in self.upstreams], "upstream")
        _no_duplicates([a.name for a in self.apps], "app")
        if not self.apps:
            raise ValueError("at least one app must be configured")
        hashes = [a.key_sha256 for a in self.apps if a.key_sha256]
        envs = [a.key_env for a in self.apps if a.key_env]
        _no_duplicates(hashes, "app key hash")
        _no_duplicates(envs, "app key_env")
        for model, chain in self.routing.model_fallbacks.items():
            if model in chain:
                raise ValueError(f"model {model} lists itself as its own fallback")
        return self

    def check_runtime_keys(self) -> list[str]:
        """Problems that only show at startup: two apps whose env vars hold the same key."""
        problems = []
        seen: dict[str, str] = {}
        for app in self.apps:
            h = app.key_hash()
            if h is None:
                problems.append(f"app {app.name}: {app.key_env} is not set, so the app cannot authenticate")
            elif h in seen:
                problems.append(f"apps {seen[h]} and {app.name} share the same key")
            else:
                seen[h] = app.name
        return problems


def _no_duplicates(items: list[str], what: str) -> None:
    seen: set[str] = set()
    for item in items:
        if item in seen:
            raise ValueError(f"duplicate {what}: {item}")
        seen.add(item)


def load_config(path: str | Path, environ: dict[str, str] | None = None) -> GatewayConfig:
    p = Path(path)
    if not p.is_file():
        raise ConfigError(f"config file not found: {p}")
    try:
        raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise ConfigError(f"{p}: invalid YAML: {e}") from e
    if not isinstance(raw, dict):
        raise ConfigError(f"{p}: the top level must be a mapping")
    return parse_config(raw, environ)


def parse_config(raw: dict[str, Any], environ: dict[str, str] | None = None) -> GatewayConfig:
    try:
        return GatewayConfig.model_validate(expand_env(raw, environ))
    except ConfigError:
        raise
    except Exception as e:  # pydantic.ValidationError: keep one error type for callers
        raise ConfigError(str(e)) from e

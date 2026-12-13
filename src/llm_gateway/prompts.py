"""Versioned system prompts, with pinning and weighted splits between versions.

Prompts live in `prompts/<name>/<version>.md`. The config says which versions get traffic:

    prompts:
      coverage-answer:
        versions: {v2: 0.9, v1: 0.1}

A client asks for one with the header `x-gateway-prompt: coverage-answer`; the gateway picks a
version and puts it in `system`. `coverage-answer@v1` pins a version, even one with weight 0
(that's how an eval runs an old version, or a rollback is tested before it's switched on).

The pick is sticky: the same `metadata.user_id` (or `x-gateway-prompt-key`) always gets the same
version, so one user doesn't see the assistant change between turns.

Requests that bring their own `system` are fingerprinted instead (SHA-256 of the text), so the
ledger still shows when an app's prompt changed.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from .config import PromptPolicy
from .errors import GatewayError

_NAME_OK = set("abcdefghijklmnopqrstuvwxyz0123456789-_.")


@dataclass(frozen=True)
class PromptVersion:
    name: str
    version: str
    text: str
    sha: str


class PromptRegistry:
    def __init__(self, root: str | Path, policies: Mapping[str, PromptPolicy]):
        self.root = Path(root)
        self.policies = dict(policies)
        self._versions: dict[str, dict[str, PromptVersion]] = {}
        self.reload()

    def reload(self) -> dict[str, list[str]]:
        """Read every prompt file. Fails if a configured version has no file, so a typo can't ship."""
        versions: dict[str, dict[str, PromptVersion]] = {}
        if self.root.is_dir():
            for d in sorted(p for p in self.root.iterdir() if p.is_dir()):
                for f in sorted(d.glob("*.md")):
                    text = f.read_text(encoding="utf-8").strip()
                    if not text:
                        raise GatewayError(500, f"prompt file {f} is empty")
                    sha = hashlib.sha256(text.encode()).hexdigest()[:12]
                    versions.setdefault(d.name, {})[f.stem] = PromptVersion(d.name, f.stem, text, sha)
        for name, policy in self.policies.items():
            missing = [v for v in policy.versions if v not in versions.get(name, {})]
            if missing:
                raise GatewayError(500, f"prompt {name}: no file for versions {missing} under {self.root / name}")
        self._versions = versions
        return {n: sorted(v) for n, v in versions.items()}

    def listing(self) -> dict[str, Any]:
        out = {}
        for name, vs in self._versions.items():
            weights = self.policies[name].versions if name in self.policies else {}
            out[name] = {v: {"sha": pv.sha, "weight": weights.get(v, 0.0), "chars": len(pv.text)} for v, pv in vs.items()}
        return out

    def resolve(self, header: str, sticky_key: str | None, rng: random.Random | None = None) -> PromptVersion:
        spec = header.strip().lower()
        name, _, pinned = spec.partition("@")
        if not name or not set(spec) <= _NAME_OK | {"@"}:
            raise GatewayError(400, f"invalid x-gateway-prompt value: {header!r}")
        versions = self._versions.get(name)
        if not versions:
            raise GatewayError(400, f"unknown prompt {name!r}")
        if pinned:
            if pinned not in versions:
                raise GatewayError(400, f"prompt {name} has no version {pinned!r} (have {sorted(versions)})")
            return versions[pinned]
        policy = self.policies.get(name)
        if policy is None:
            raise GatewayError(400, f"prompt {name} has no traffic policy; pin a version with {name}@<version>")
        live = [(v, w) for v, w in sorted(policy.versions.items()) if w > 0]
        total = sum(w for _, w in live)
        if sticky_key is not None:
            point = int.from_bytes(hashlib.sha256(f"{name}|{sticky_key}".encode()).digest()[:8], "big") / 2**64
        else:
            point = (rng or random).random()
        acc = 0.0
        for v, w in live:
            acc += w / total
            if point < acc:
                return versions[v]
        return versions[live[-1][0]]


def apply_prompt(body: dict[str, Any], pv: PromptVersion) -> dict[str, Any]:
    """Put the registry's prompt in `system`, marked for prompt caching (it's the stable prefix)."""
    if body.get("system"):
        raise GatewayError(400, "send either a `system` prompt or x-gateway-prompt, not both")
    return {**body, "system": [{"type": "text", "text": pv.text, "cache_control": {"type": "ephemeral"}}]}


def fingerprint(system: Any) -> str | None:
    if not system:
        return None
    if isinstance(system, list):
        text = "\n".join(str(b.get("text", "")) for b in system if isinstance(b, dict))
    else:
        text = str(system)
    return "sha:" + hashlib.sha256(text.strip().encode()).hexdigest()[:12]

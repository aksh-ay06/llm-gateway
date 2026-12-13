"""Semantic cache: reuse an answer for a reworded version of the same question.

A match needs all of:
- the same scope (app, model, system prompt, output format, beta headers: see policy.py);
- cosine similarity at or above the app's threshold;
- the same "hard tokens": every token with a digit in it (CPT and HCPCS codes, claim IDs, amounts,
  dates). "Is 99213 covered?" and "Is 99214 covered?" score ~0.95 but have different answers;
- the same negation words. "Is it covered" and "Is it not covered" differ by one word.

The guards are crude on purpose. A false hit serves a confident wrong answer; a false miss costs
one API call. The guards trade hits for safety.
"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np

from .embed import Embedder, tokens

NEGATIONS = frozenset({"not", "no", "never", "without", "except", "excluding", "neither", "nor",
                       "isn't", "aren't", "doesn't", "don't", "won't", "can't", "cannot"})


def hard_tokens(text: str) -> frozenset[str]:
    return frozenset(t for t in tokens(text) if any(ch.isdigit() for ch in t))


def negations(text: str) -> frozenset[str]:
    return frozenset(t for t in tokens(text) if t in NEGATIONS or t.endswith("n't"))


@dataclass
class _Item:
    text: str
    hard: frozenset[str]
    neg: frozenset[str]
    message: dict[str, Any]
    cost_usd: float | None
    expires_at: float


@dataclass
class _Scope:
    vecs: np.ndarray
    items: list[_Item] = field(default_factory=list)


@dataclass
class SemanticHit:
    message: dict[str, Any]
    cost_usd: float | None
    similarity: float
    matched_text: str


class SemanticCache:
    def __init__(self, embedder: Embedder, ttl_s: float, max_entries_per_scope: int,
                 clock: Callable[[], float] = time.monotonic):
        self.embedder = embedder
        self.ttl_s = ttl_s
        self.max_entries = max_entries_per_scope
        self.clock = clock
        self._scopes: dict[str, _Scope] = {}
        self.guard_rejections = 0
        self.evictions = 0

    def __len__(self) -> int:
        return sum(len(s.items) for s in self._scopes.values())

    def lookup(self, scope: str, text: str, threshold: float, vec: np.ndarray | None = None) -> SemanticHit | None:
        s = self._scopes.get(scope)
        if s is None or not s.items:
            return None
        now = self.clock()
        self._expire(s, now)
        if not s.items:
            return None
        q = self.embedder.embed(text) if vec is None else vec
        sims = s.vecs[: len(s.items)] @ q
        hard, neg = hard_tokens(text), negations(text)
        # Best similarity first; the first candidate that passes the guards wins.
        for idx in np.argsort(-sims):
            sim = float(sims[idx])
            if sim < threshold:
                break
            item = s.items[int(idx)]
            if item.hard != hard or item.neg != neg:
                self.guard_rejections += 1
                continue
            return SemanticHit(copy.deepcopy(item.message), item.cost_usd, sim, item.text)
        return None

    def add(self, scope: str, text: str, message: dict[str, Any], cost_usd: float | None,
            vec: np.ndarray | None = None) -> None:
        v = self.embedder.embed(text) if vec is None else vec
        s = self._scopes.get(scope)
        if s is None:
            s = self._scopes[scope] = _Scope(np.zeros((16, v.shape[0]), dtype=np.float32))
        now = self.clock()
        self._expire(s, now)
        item = _Item(text, hard_tokens(text), negations(text), copy.deepcopy(message), cost_usd, now + self.ttl_s)
        if len(s.items) >= self.max_entries:
            # Evict the oldest tenth in one go: shifting the matrix on every insert is O(n) each time.
            drop = max(1, self.max_entries // 10)
            del s.items[:drop]
            s.vecs[: len(s.items)] = s.vecs[drop : drop + len(s.items)]
            self.evictions += drop
        n = len(s.items)
        if n >= s.vecs.shape[0]:
            s.vecs = np.vstack([s.vecs, np.zeros_like(s.vecs)])
        s.vecs[n] = v
        s.items.append(item)

    def _expire(self, s: _Scope, now: float) -> None:
        # Items are in insertion order with equal TTLs, so expired ones are a prefix.
        k = 0
        while k < len(s.items) and s.items[k].expires_at <= now:
            k += 1
        if k:
            del s.items[:k]
            s.vecs[: len(s.items)] = s.vecs[k : k + len(s.items)]

    def clear(self) -> None:
        self._scopes.clear()

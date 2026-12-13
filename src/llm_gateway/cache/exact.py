"""Exact-match response cache: an LRU with a TTL, keyed by the canonical request."""

from __future__ import annotations

import copy
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable


@dataclass
class CacheEntry:
    message: dict[str, Any]
    cost_usd: float | None
    expires_at: float
    upstream: str | None = None
    created_at: float = 0.0


class ExactCache:
    def __init__(self, ttl_s: float, max_entries: int, clock: Callable[[], float] = time.monotonic):
        self.ttl_s = ttl_s
        self.max_entries = max_entries
        self.clock = clock
        self._data: OrderedDict[str, CacheEntry] = OrderedDict()
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._data)

    def get(self, key: str) -> CacheEntry | None:
        entry = self._data.get(key)
        if entry is None:
            return None
        if entry.expires_at <= self.clock():
            del self._data[key]
            return None
        self._data.move_to_end(key)
        # Hand out a copy: callers rewrite ids and must not corrupt the stored answer.
        return CacheEntry(copy.deepcopy(entry.message), entry.cost_usd, entry.expires_at, entry.upstream, entry.created_at)

    def put(self, key: str, message: dict[str, Any], cost_usd: float | None, upstream: str | None = None) -> None:
        now = self.clock()
        self._data[key] = CacheEntry(copy.deepcopy(message), cost_usd, now + self.ttl_s, upstream, now)
        self._data.move_to_end(key)
        while len(self._data) > self.max_entries:
            self._data.popitem(last=False)
            self.evictions += 1

    def clear(self) -> None:
        self._data.clear()

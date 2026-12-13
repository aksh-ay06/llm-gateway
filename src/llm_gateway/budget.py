"""Per-app daily budgets (tokens and dollars) and request rate limits.

Budgets reset at UTC midnight. A request is admitted only if what the app has used today, plus
what its in-flight requests have reserved, plus this request's own reservation, fits. The
reservation is an estimate of input tokens plus `min(max_tokens, reserve_output_tokens)`, so
concurrent requests can't all slip under the limit at once. When a request finishes, its
reservation is swapped for its actual usage.

Budget errors are 429s with `x-should-retry: false` (the SDK won't retry them) and a
`retry-after` pointing at the reset.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Mapping

from .config import AppConfig
from .errors import GatewayError
from .ledger import utc_day
from .pricing import PriceTable


def estimate_input_tokens(body: Mapping[str, Any]) -> int:
    """About 4 characters per token, over the parts of the request the model reads.

    Deliberately rough: it only sizes the reservation. Actual usage replaces it afterwards.
    """
    parts = [body.get("system"), body.get("messages"), body.get("tools")]
    chars = sum(len(json.dumps(p, ensure_ascii=False)) for p in parts if p is not None)
    return max(1, chars // 4)


def seconds_until_utc_midnight(now: float) -> int:
    dt = datetime.fromtimestamp(now, tz=timezone.utc)
    nxt = (dt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((nxt - dt).total_seconds()))


@dataclass
class Reservation:
    app: str
    day: str
    tokens: int
    usd: float
    settled: bool = False


@dataclass
class _AppState:
    day: str
    used_tokens: int = 0
    used_usd: float = 0.0
    reserved_tokens: int = 0
    reserved_usd: float = 0.0


class BudgetManager:
    def __init__(self, apps: list[AppConfig], prices: PriceTable, clock: Callable[[], float] = time.time):
        self.apps = {a.name: a for a in apps}
        self.prices = prices
        self.clock = clock
        today = utc_day(clock())
        self._state = {a.name: _AppState(today) for a in apps}

    def load_day(self, day: str, totals: Mapping[str, tuple[int, float]]) -> None:
        """Seed today's usage from the ledger after a restart."""
        for app, (tokens, usd) in totals.items():
            st = self._state.get(app)
            if st is not None and st.day == day:
                st.used_tokens, st.used_usd = tokens, usd

    def _current(self, app: str) -> _AppState:
        st = self._state[app]
        today = utc_day(self.clock())
        if st.day != today:  # new UTC day: usage resets; in-flight reservations belong to yesterday
            self._state[app] = st = _AppState(today)
        return st

    def snapshot(self, app: str) -> dict[str, Any]:
        st = self._current(app)
        cfg = self.apps[app]
        return {
            "day": st.day, "used_tokens": st.used_tokens, "used_usd": round(st.used_usd, 6),
            "reserved_tokens": st.reserved_tokens, "reserved_usd": round(st.reserved_usd, 6),
            "daily_token_budget": cfg.daily_token_budget, "daily_usd_budget": cfg.daily_usd_budget,
        }

    def admit(self, app: str, body: Mapping[str, Any], model: str) -> Reservation:
        cfg = self.apps[app]
        st = self._current(app)
        max_tokens = body.get("max_tokens")
        out = min(int(max_tokens) if isinstance(max_tokens, int) and not isinstance(max_tokens, bool) and max_tokens > 0 else cfg.reserve_output_tokens,
                  cfg.reserve_output_tokens)
        inp = estimate_input_tokens(body)
        tokens = inp + out
        usd = 0.0
        if cfg.daily_usd_budget is not None:
            est = self.prices.cost(model, {"input_tokens": inp, "output_tokens": out})
            if est is None:
                raise GatewayError(400, f"model {model} has no price in the gateway, so app {app}'s dollar budget "
                                        "cannot be enforced; add it under `pricing:`", retryable=False)
            usd = est
        reset = {"retry-after": str(seconds_until_utc_midnight(self.clock()))}
        if cfg.daily_token_budget is not None and st.used_tokens + st.reserved_tokens + tokens > cfg.daily_token_budget:
            raise GatewayError(
                429, f"app {app} has used its daily token budget ({st.used_tokens:,} used, "
                     f"{st.reserved_tokens:,} in flight, this request needs ~{tokens:,}, limit {cfg.daily_token_budget:,}); "
                     "it resets at 00:00 UTC", headers=reset, retryable=False)
        if cfg.daily_usd_budget is not None and st.used_usd + st.reserved_usd + usd > cfg.daily_usd_budget:
            raise GatewayError(
                429, f"app {app} has used its daily budget (${st.used_usd:.4f} spent, ${st.reserved_usd:.4f} in flight, "
                     f"this request needs ~${usd:.4f}, limit ${cfg.daily_usd_budget:.2f}); it resets at 00:00 UTC",
                headers=reset, retryable=False)
        st.reserved_tokens += tokens
        st.reserved_usd += usd
        return Reservation(app, st.day, tokens, usd)

    def settle(self, r: Reservation, tokens: int, usd: float | None) -> None:
        """Swap the reservation for actual usage. Safe to call twice; the second call does nothing."""
        if r.settled:
            return
        r.settled = True
        st = self._current(r.app)
        if st.day == r.day:
            st.reserved_tokens = max(0, st.reserved_tokens - r.tokens)
            st.reserved_usd = max(0.0, st.reserved_usd - r.usd)
        st.used_tokens += max(0, tokens)
        st.used_usd += max(0.0, usd or 0.0)

    def release(self, r: Reservation) -> None:
        """The request used nothing (failed before any tokens): give the reservation back."""
        self.settle(r, 0, 0.0)


class RateLimiter:
    """Token bucket per app: `requests_per_minute`, with a burst of up to 10 seconds' worth."""

    def __init__(self, apps: list[AppConfig], clock: Callable[[], float] = time.monotonic):
        self.clock = clock
        self._buckets: dict[str, list[float]] = {}
        self._rates: dict[str, tuple[float, float]] = {}
        for a in apps:
            if a.requests_per_minute:
                rate = a.requests_per_minute / 60.0
                cap = max(1.0, rate * 10)
                self._rates[a.name] = (rate, cap)
                self._buckets[a.name] = [cap, clock()]

    def check(self, app: str) -> None:
        if app not in self._rates:
            return
        rate, cap = self._rates[app]
        b = self._buckets[app]
        now = self.clock()
        b[0] = min(cap, b[0] + (now - b[1]) * rate)
        b[1] = now
        if b[0] >= 1.0:
            b[0] -= 1.0
            return
        wait = (1.0 - b[0]) / rate
        raise GatewayError(429, f"app {app} is over its rate limit of {int(rate * 60)} requests per minute",
                           headers={"retry-after": str(max(1, round(wait))), "retry-after-ms": str(int(wait * 1000))},
                           retryable=True)

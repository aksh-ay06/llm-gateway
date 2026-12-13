"""Cost of a response, from the `usage` block the Messages API returns.

Prices are USD per million tokens, Anthropic first-party rates as cached on 2026-11-03. Check them
against the live pricing page before trusting the dashboard's dollar figures; override any model
in the config's `pricing:` section.

Rules modelled:
- cache reads have their own price where Anthropic publishes one, else 0.1x input;
- cache writes cost 1.25x input for the 5-minute TTL and 2x for the 1-hour TTL;
- Claude Haiku 5.5 switches to its long-prompt rates above 100K prompt tokens;
- fast mode (`usage.speed == "fast"`) multiplies the price where the model supports it.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping


@dataclass(frozen=True)
class Price:
    input: float
    output: float
    cache_read: float | None = None  # None: 0.1x input
    # Above this many prompt tokens, the long-prompt rates apply to the whole request.
    long_threshold: int | None = None
    long_input: float | None = None
    long_output: float | None = None
    fast_multiplier: float | None = None  # None: the model has no fast mode

    def cache_read_rate(self, inp: float) -> float:
        if self.cache_read is not None and inp == self.input:
            return self.cache_read
        return inp * 0.1


DEFAULT_PRICES: dict[str, Price] = {
    "claude-fable-5-2": Price(8.0, 40.0, cache_read=0.20, fast_multiplier=2.0),
    "claude-mythos-5-2": Price(8.0, 40.0, cache_read=0.20, fast_multiplier=2.0),
    "claude-fable-5-1": Price(10.0, 50.0),
    "claude-mythos-5-1": Price(10.0, 50.0),
    "claude-fable-5": Price(10.0, 50.0),
    "claude-opus-5-5": Price(4.0, 20.0, cache_read=0.20, fast_multiplier=2.0),
    "claude-opus-5": Price(5.0, 25.0, fast_multiplier=2.0),
    "claude-opus-4-8": Price(5.0, 25.0),
    "claude-opus-4-7": Price(5.0, 25.0),
    "claude-opus-4-6": Price(5.0, 25.0),
    "claude-sonnet-5-5": Price(2.0, 10.0, cache_read=0.10),
    "claude-sonnet-5": Price(2.0, 10.0),
    "claude-sonnet-4-6": Price(3.0, 15.0),
    "claude-haiku-5-5": Price(0.10, 0.50, long_threshold=100_000, long_input=0.50, long_output=2.50),
    "claude-haiku-4-5": Price(1.0, 5.0),
}

_PRICE_FIELDS = {"input", "output", "cache_read", "long_threshold", "long_input", "long_output", "fast_multiplier"}


class PriceTable:
    def __init__(self, overrides: Mapping[str, Mapping[str, float]] | None = None):
        self._prices = dict(DEFAULT_PRICES)
        for model, fields in (overrides or {}).items():
            unknown = set(fields) - _PRICE_FIELDS
            if unknown:
                raise ValueError(f"pricing.{model}: unknown fields {sorted(unknown)}")
            base = self._prices.get(model)
            if base is None:
                if "input" not in fields or "output" not in fields:
                    raise ValueError(f"pricing.{model}: a new model needs both input and output")
                base = Price(fields["input"], fields["output"])
            self._prices[model] = replace(base, **fields)  # type: ignore[arg-type]

    def lookup(self, model: str) -> Price | None:
        """Exact ID first, then the longest known ID that prefixes it (dated snapshot IDs)."""
        if model in self._prices:
            return self._prices[model]
        best = None
        for known in self._prices:
            if model.startswith(known + "-") and (best is None or len(known) > len(best)):
                best = known
        return self._prices[best] if best else None

    def cost(self, model: str, usage: Mapping[str, Any] | None) -> float | None:
        """USD for one response, or None when the model's price is unknown."""
        price = self.lookup(model)
        if price is None:
            return None
        u = usage or {}
        inp = _n(u.get("input_tokens"))
        out = _n(u.get("output_tokens"))
        read = _n(u.get("cache_read_input_tokens"))
        write_total = _n(u.get("cache_creation_input_tokens"))
        breakdown = u.get("cache_creation") or {}
        write_1h = _n(breakdown.get("ephemeral_1h_input_tokens")) if isinstance(breakdown, Mapping) else 0
        write_1h = min(write_1h, write_total)
        write_5m = write_total - write_1h

        in_rate, out_rate = price.input, price.output
        prompt_tokens = inp + read + write_total
        if price.long_threshold is not None and prompt_tokens > price.long_threshold:
            in_rate = price.long_input if price.long_input is not None else in_rate
            out_rate = price.long_output if price.long_output is not None else out_rate
        read_rate = price.cache_read_rate(in_rate)

        mult = 1.0
        if u.get("speed") == "fast" and price.fast_multiplier:
            mult = price.fast_multiplier

        total = (
            inp * in_rate
            + out * out_rate
            + read * read_rate
            + write_5m * in_rate * 1.25
            + write_1h * in_rate * 2.0
        ) * mult / 1_000_000
        return round(total, 8)


def _n(v: Any) -> int:
    try:
        n = int(v or 0)
    except (TypeError, ValueError):
        return 0
    return max(n, 0)

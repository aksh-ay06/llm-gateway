import json
from datetime import datetime, timezone

import pytest

from llm_gateway.budget import BudgetManager, RateLimiter, estimate_input_tokens, seconds_until_utc_midnight
from llm_gateway.config import AppConfig
from llm_gateway.errors import GatewayError
from llm_gateway.ledger import Ledger, UsageRecord, utc_day
from llm_gateway.pricing import PriceTable

NOON = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc).timestamp()
BODY = {"model": "claude-opus-5-5", "max_tokens": 100, "messages": [{"role": "user", "content": "x" * 400}]}


class Clock:
    def __init__(self, t):
        self.t = t

    def __call__(self):
        return self.t


def app(**kw):
    return AppConfig(name="a", key_sha256="0" * 64, **kw)


def test_estimate_input_tokens_counts_system_messages_tools():
    base = estimate_input_tokens(BODY)
    assert base >= 100
    assert estimate_input_tokens({**BODY, "system": "s" * 400}) > base
    assert estimate_input_tokens({**BODY, "tools": [{"name": "t", "description": "d" * 400}]}) > base
    assert estimate_input_tokens({}) == 1


def test_seconds_until_midnight():
    assert seconds_until_utc_midnight(NOON) == 12 * 3600
    assert seconds_until_utc_midnight(datetime(2026, 12, 13, 23, 59, 59, 900000, tzinfo=timezone.utc).timestamp()) == 1


# --- token budget ------------------------------------------------------------------------------

def test_token_budget_admit_settle_and_exhaust():
    b = BudgetManager([app(daily_token_budget=1000)], PriceTable(), clock=Clock(NOON))
    r = b.admit("a", BODY, "claude-opus-5-5")
    assert r.tokens == estimate_input_tokens(BODY) + 100
    b.settle(r, 900, 0.01)
    snap = b.snapshot("a")
    assert snap["used_tokens"] == 900 and snap["reserved_tokens"] == 0
    with pytest.raises(GatewayError) as ei:
        b.admit("a", BODY, "claude-opus-5-5")
    e = ei.value
    assert e.status == 429 and e.headers["x-should-retry"] == "false" and e.headers["retry-after"] == str(12 * 3600)
    assert "daily token budget" in e.message


def test_in_flight_reservations_block_concurrent_overspend():
    b = BudgetManager([app(daily_token_budget=500)], PriceTable(), clock=Clock(NOON))
    first = b.admit("a", BODY, "claude-opus-5-5")  # ~200 tokens
    second = b.admit("a", BODY, "claude-opus-5-5")
    with pytest.raises(GatewayError):
        b.admit("a", BODY, "claude-opus-5-5")  # would exceed with three in flight
    b.release(first)
    b.release(second)
    b.admit("a", BODY, "claude-opus-5-5")


def test_reserve_output_tokens_caps_large_max_tokens():
    b = BudgetManager([app(daily_token_budget=10_000, reserve_output_tokens=2000)], PriceTable(), clock=Clock(NOON))
    r = b.admit("a", {**BODY, "max_tokens": 64000}, "claude-opus-5-5")
    assert r.tokens == estimate_input_tokens(BODY) + 2000


@pytest.mark.parametrize("bad", [None, 0, -5, "100", 1.5, True])
def test_missing_or_bad_max_tokens_uses_reserve(bad):
    b = BudgetManager([app(daily_token_budget=10_000, reserve_output_tokens=300)], PriceTable(), clock=Clock(NOON))
    body = {**BODY, "max_tokens": bad}
    assert b.admit("a", body, "claude-opus-5-5").tokens == estimate_input_tokens(body) + 300


def test_settle_twice_is_harmless():
    b = BudgetManager([app(daily_token_budget=10_000)], PriceTable(), clock=Clock(NOON))
    r = b.admit("a", BODY, "claude-opus-5-5")
    b.settle(r, 50, 0.0)
    b.settle(r, 50, 0.0)
    assert b.snapshot("a")["used_tokens"] == 50 and b.snapshot("a")["reserved_tokens"] == 0


def test_actual_usage_above_reservation_is_counted():
    b = BudgetManager([app(daily_token_budget=10_000)], PriceTable(), clock=Clock(NOON))
    r = b.admit("a", BODY, "claude-opus-5-5")
    b.settle(r, 5000, None)  # far more than estimated (e.g. a big cache write)
    assert b.snapshot("a")["used_tokens"] == 5000


def test_zero_budget_blocks_everything():
    b = BudgetManager([app(daily_token_budget=0)], PriceTable(), clock=Clock(NOON))
    with pytest.raises(GatewayError):
        b.admit("a", BODY, "claude-opus-5-5")


def test_request_larger_than_whole_budget_is_refused():
    b = BudgetManager([app(daily_token_budget=50)], PriceTable(), clock=Clock(NOON))
    with pytest.raises(GatewayError, match="needs"):
        b.admit("a", BODY, "claude-opus-5-5")


def test_no_budget_means_unlimited():
    b = BudgetManager([app()], PriceTable(), clock=Clock(NOON))
    for _ in range(1000):
        b.admit("a", BODY, "gpt-unknown")


# --- dollar budget -----------------------------------------------------------------------------

def test_usd_budget_uses_price_estimate():
    b = BudgetManager([app(daily_usd_budget=0.01)], PriceTable(), clock=Clock(NOON))
    r = b.admit("a", BODY, "claude-opus-5-5")
    assert r.usd == pytest.approx(PriceTable().cost("claude-opus-5-5", {"input_tokens": estimate_input_tokens(BODY), "output_tokens": 100}))
    b.settle(r, 300, 0.0099)
    with pytest.raises(GatewayError, match=r"\$0.0099 spent"):
        b.admit("a", BODY, "claude-opus-5-5")


def test_usd_budget_with_unpriced_model_is_refused():
    b = BudgetManager([app(daily_usd_budget=5)], PriceTable(), clock=Clock(NOON))
    with pytest.raises(GatewayError) as ei:
        b.admit("a", BODY, "mystery-model")
    assert ei.value.status == 400 and "pricing" in ei.value.message


# --- day rollover ------------------------------------------------------------------------------

def test_budget_resets_at_utc_midnight():
    clock = Clock(NOON)
    b = BudgetManager([app(daily_token_budget=300)], PriceTable(), clock=clock)
    r = b.admit("a", BODY, "claude-opus-5-5")
    b.settle(r, 300, 0)
    with pytest.raises(GatewayError):
        b.admit("a", BODY, "claude-opus-5-5")
    clock.t = NOON + 12 * 3600  # 00:00 UTC next day
    assert b.snapshot("a")["used_tokens"] == 0
    b.admit("a", BODY, "claude-opus-5-5")


def test_reservation_from_yesterday_settles_into_today_without_negative_reserved():
    clock = Clock(NOON + 12 * 3600 - 1)
    b = BudgetManager([app(daily_token_budget=10_000)], PriceTable(), clock=clock)
    r = b.admit("a", BODY, "claude-opus-5-5")
    clock.t += 2  # crosses midnight while in flight
    today = b.admit("a", BODY, "claude-opus-5-5")
    b.settle(r, 100, 0)
    snap = b.snapshot("a")
    assert snap["used_tokens"] == 100 and snap["reserved_tokens"] == today.tokens


def test_load_day_from_ledger():
    b = BudgetManager([app(daily_token_budget=1000)], PriceTable(), clock=Clock(NOON))
    b.load_day(utc_day(NOON), {"a": (999, 1.5), "unknown-app": (5, 0)})
    assert b.snapshot("a")["used_tokens"] == 999
    b.load_day("2000-01-01", {"a": (1, 0)})  # a different day is ignored
    assert b.snapshot("a")["used_tokens"] == 999


# --- rate limiter ------------------------------------------------------------------------------

def test_rate_limiter_burst_then_refill():
    clock = Clock(0.0)
    rl = RateLimiter([app(requests_per_minute=60)], clock=clock)  # 1/s, burst 10
    for _ in range(10):
        rl.check("a")
    with pytest.raises(GatewayError) as ei:
        rl.check("a")
    assert ei.value.status == 429 and ei.value.headers["x-should-retry"] == "true"
    assert ei.value.headers["retry-after"] == "1" and int(ei.value.headers["retry-after-ms"]) <= 1000
    clock.t = 1.0
    rl.check("a")


def test_rate_limiter_tiny_rate_has_burst_of_one():
    clock = Clock(0.0)
    rl = RateLimiter([app(requests_per_minute=1)], clock=clock)
    rl.check("a")
    with pytest.raises(GatewayError) as ei:
        rl.check("a")
    assert ei.value.headers["retry-after"] == "60"


def test_rate_limiter_unlimited_apps_and_unknown_apps():
    rl = RateLimiter([app()])
    for _ in range(10_000):
        rl.check("a")
    rl.check("not-configured")


# --- ledger ------------------------------------------------------------------------------------

def rec(i, **kw):
    base = dict(id=f"r{i}", ts=NOON + i, app="a", requested_model="claude-opus-5-5", model="claude-opus-5-5",
                upstream="primary", input_tokens=10, output_tokens=5, cost_usd=0.001, latency_ms=100 + i)
    base.update(kw)
    return UsageRecord(**base)


def test_ledger_sync_write_and_day_totals(tmp_path):
    led = Ledger(str(tmp_path / "u.sqlite"), str(tmp_path / "logs" / "r.jsonl"))
    led.record(rec(1))
    led.record(rec(2, app="b", cache_read_tokens=100, cost_usd=None))
    led.record(rec(3, ts=NOON + 86400))  # tomorrow
    totals = led.day_totals(utc_day(NOON))
    assert totals["a"] == (15, pytest.approx(0.001)) and totals["b"] == (115, 0.0)
    lines = (tmp_path / "logs" / "r.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and json.loads(lines[0])["day"] == utc_day(NOON)


async def test_ledger_async_batching_and_flush(tmp_path):
    led = Ledger(str(tmp_path / "u.sqlite"), None, batch_size=7, interval_s=0.01)
    led.start()
    for i in range(50):
        led.record(rec(i))
    await led.flush()
    assert led.conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 50
    await led.close()


def test_ledger_summary(tmp_path):
    led = Ledger(":memory:")
    for i in range(20):
        led.record(rec(i))
    led.record(rec(100, cache="exact", cost_usd=0.0, saved_usd=0.002, latency_ms=1))
    led.record(rec(101, status=529, error_type="overloaded_error", upstream=None, cost_usd=None))
    led.record(rec(102, failover=True, upstream="secondary"))
    s = led.summary(NOON - 1)
    assert s["requests"] == 23
    assert s["cache_hit_rate"] == pytest.approx(1 / 23, abs=1e-4)
    assert s["saved_usd"] == pytest.approx(0.002)
    assert s["by_app"][0]["errors"] == 1
    # Latency percentiles exclude cache hits and errors.
    assert s["latency_ms_upstream"]["n"] == 21 and s["latency_ms_upstream"]["p50"] == pytest.approx(110)
    assert {u["upstream"]: u["failovers"] for u in s["by_upstream"]}["secondary"] == 1
    assert len(s["recent"]) == 23 and s["recent"][0]["id"] == "r102"


def test_ledger_summary_empty():
    s = Ledger(":memory:").summary(0)
    assert s["requests"] == 0 and s["cache_hit_rate"] == 0.0 and s["latency_ms_upstream"]["p95"] is None


def test_ledger_duplicate_id_replaces_row():
    led = Ledger(":memory:")
    led.record(rec(1))
    led.record(rec(1, output_tokens=99))
    assert led.conn.execute("SELECT COUNT(*), MAX(output_tokens) FROM requests").fetchone() == (1, 99)


def test_ledger_unwritable_log_counts_error(tmp_path):
    led = Ledger(":memory:", str(tmp_path / "logdir"))
    (tmp_path / "logdir").mkdir()  # a directory where the log file should be
    led.record(rec(1))
    assert led.write_errors == 1
    assert led.conn.execute("SELECT COUNT(*) FROM requests").fetchone()[0] == 1  # SQLite still written

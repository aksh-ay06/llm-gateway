import pytest

from llm_gateway.pricing import PriceTable


@pytest.fixture
def table():
    return PriceTable()


def test_plain_input_output(table):
    # 1M in + 1M out on Opus 5.5: $4 + $20
    assert table.cost("claude-opus-5-5", {"input_tokens": 1_000_000, "output_tokens": 1_000_000}) == pytest.approx(24.0)


def test_published_cache_read_price(table):
    assert table.cost("claude-opus-5-5", {"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.20)
    assert table.cost("claude-sonnet-5-5", {"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.10)


def test_default_cache_read_is_tenth_of_input(table):
    assert table.cost("claude-opus-4-8", {"cache_read_input_tokens": 1_000_000}) == pytest.approx(0.5)


def test_cache_writes_5m_and_1h(table):
    u = {
        "cache_creation_input_tokens": 1_000_000,
        "cache_creation": {"ephemeral_5m_input_tokens": 600_000, "ephemeral_1h_input_tokens": 400_000},
    }
    # 600k * 4 * 1.25 + 400k * 4 * 2 = 3.0 + 3.2
    assert table.cost("claude-opus-5-5", u) == pytest.approx(6.2)


def test_cache_write_without_breakdown_is_5m(table):
    assert table.cost("claude-opus-5-5", {"cache_creation_input_tokens": 1_000_000}) == pytest.approx(5.0)


def test_inconsistent_breakdown_is_clamped(table):
    # More 1h tokens than total writes: never bill more than the total.
    u = {"cache_creation_input_tokens": 100, "cache_creation": {"ephemeral_1h_input_tokens": 1000}}
    assert table.cost("claude-opus-5-5", u) == pytest.approx(100 * 4 * 2 / 1e6)


def test_haiku_long_prompt_rates(table):
    short = table.cost("claude-haiku-5-5", {"input_tokens": 100_000, "output_tokens": 1000})
    assert short == pytest.approx((100_000 * 0.10 + 1000 * 0.50) / 1e6)
    long = table.cost("claude-haiku-5-5", {"input_tokens": 100_001, "output_tokens": 1000})
    assert long == pytest.approx((100_001 * 0.50 + 1000 * 2.50) / 1e6)


def test_long_prompt_counts_cached_tokens(table):
    u = {"input_tokens": 10, "cache_read_input_tokens": 100_000}
    # 100,010 prompt tokens > 100K -> long rates, cache read at 0.1x the long input rate
    assert table.cost("claude-haiku-5-5", u) == pytest.approx((10 * 0.50 + 100_000 * 0.05) / 1e6)


def test_fast_mode_multiplier(table):
    u = {"input_tokens": 1_000_000, "output_tokens": 0, "speed": "fast"}
    assert table.cost("claude-opus-5-5", u) == pytest.approx(8.0)
    # A model without fast mode is billed normally even if the field appears.
    assert table.cost("claude-sonnet-5-5", u) == pytest.approx(2.0)


def test_unknown_model_returns_none(table):
    assert table.cost("gpt-9", {"input_tokens": 10}) is None


def test_dated_snapshot_matches_longest_prefix(table):
    assert table.lookup("claude-opus-4-8-20260101") is table.lookup("claude-opus-4-8")
    # "claude-opus-5-5-x" must not match the shorter "claude-opus-5"
    assert table.lookup("claude-opus-5-5-20260401").input == 4.0


@pytest.mark.parametrize("usage", [None, {}, {"input_tokens": None}, {"input_tokens": "junk"}, {"input_tokens": -5}])
def test_missing_or_bad_usage_counts_as_zero(table, usage):
    assert table.cost("claude-opus-5-5", usage) == 0.0


def test_overrides():
    t = PriceTable({"claude-opus-5-5": {"input": 1.0}, "local-llama": {"input": 0.0, "output": 0.0}})
    assert t.cost("claude-opus-5-5", {"input_tokens": 1_000_000}) == pytest.approx(1.0)
    assert t.cost("local-llama", {"input_tokens": 5, "output_tokens": 5}) == 0.0
    with pytest.raises(ValueError, match="unknown fields"):
        PriceTable({"claude-opus-5-5": {"inptu": 1.0}})
    with pytest.raises(ValueError, match="both input and output"):
        PriceTable({"new-model": {"input": 1.0}})

"""Cost computation. Money is Decimal; an unknown model is an error, not a zero."""

from __future__ import annotations

from decimal import Decimal

import pytest

from titrate.infra.llm.errors import UnknownModelError
from titrate.infra.llm.pricing import (
    CACHE_READ_MULTIPLIER,
    CACHE_WRITE_MULTIPLIER,
    PRICING,
    compute_cost,
    known_models,
)


def test_pricing_table_matches_the_contract() -> None:
    assert PRICING["claude-opus-5"].input_per_mtok == Decimal("5.00")
    assert PRICING["claude-opus-5"].output_per_mtok == Decimal("25.00")
    assert PRICING["claude-sonnet-5"].input_per_mtok == Decimal("3.00")
    assert PRICING["claude-sonnet-5"].output_per_mtok == Decimal("15.00")
    assert PRICING["claude-haiku-4-5"].input_per_mtok == Decimal("1.00")
    assert PRICING["claude-haiku-4-5"].output_per_mtok == Decimal("5.00")


def test_every_rate_is_decimal_never_float() -> None:
    for pricing in PRICING.values():
        assert isinstance(pricing.input_per_mtok, Decimal)
        assert isinstance(pricing.output_per_mtok, Decimal)


@pytest.mark.parametrize(
    ("model_id", "expected"),
    [
        ("claude-opus-5", Decimal("30.000000")),
        ("claude-sonnet-5", Decimal("18.000000")),
        ("claude-haiku-4-5", Decimal("6.000000")),
    ],
)
def test_one_million_in_and_out(model_id: str, expected: Decimal) -> None:
    assert compute_cost(model_id, 1_000_000, 1_000_000) == expected


def test_realistic_extraction_call() -> None:
    # 4,000 prompt + 1,200 completion on opus-5:
    #   4000/1e6 * 5.00  = 0.020000
    #   1200/1e6 * 25.00 = 0.030000
    assert compute_cost("claude-opus-5", 4_000, 1_200) == Decimal("0.050000")


def test_cache_reads_bill_at_a_tenth_of_input() -> None:
    assert Decimal("0.1") == CACHE_READ_MULTIPLIER
    # 1M cache-read tokens on opus-5 -> 5.00 * 0.1
    assert compute_cost("claude-opus-5", 0, 0, 1_000_000, 0) == Decimal("0.500000")


def test_cache_writes_bill_at_one_and_a_quarter_input() -> None:
    assert Decimal("1.25") == CACHE_WRITE_MULTIPLIER
    # 1M cache-creation tokens on opus-5 -> 5.00 * 1.25
    assert compute_cost("claude-opus-5", 0, 0, 0, 1_000_000) == Decimal("6.250000")


def test_all_four_counters_sum() -> None:
    # 10_000 * 5 + 2_000 * 25 + 40_000 * 0.5 + 8_000 * 6.25, all per MTok
    expected = Decimal("0.050000") + Decimal("0.050000") + Decimal("0.020000") + Decimal("0.050000")
    assert compute_cost("claude-opus-5", 10_000, 2_000, 40_000, 8_000) == expected


def test_zero_tokens_costs_nothing_but_is_still_a_decimal() -> None:
    cost = compute_cost("claude-haiku-4-5", 0, 0)
    assert cost == Decimal("0")
    assert isinstance(cost, Decimal)


def test_result_is_quantised_to_six_places() -> None:
    assert compute_cost("claude-opus-5", 1, 0).as_tuple().exponent == -6


def test_unknown_model_raises_rather_than_returning_zero() -> None:
    with pytest.raises(UnknownModelError) as excinfo:
        compute_cost("claude-opus-4-1", 100, 100)
    assert "claude-opus-4-1" in str(excinfo.value)
    assert "claude-opus-5" in str(excinfo.value)


def test_negative_token_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="cache_read_tokens"):
        compute_cost("claude-opus-5", 10, 10, -1, 0)


def test_known_models_is_sorted_and_complete() -> None:
    assert known_models() == ("claude-haiku-4-5", "claude-opus-5", "claude-sonnet-5")

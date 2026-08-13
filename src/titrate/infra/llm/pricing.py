"""Model pricing. Money is ``Decimal`` here and everywhere downstream.

Rates are USD per million tokens, from AGENT_CONTRACT §3. Cache reads bill at
0.1x the input rate and cache writes at 1.25x, which is why ``ModelCall`` carries
the two cache counters separately rather than folding them into ``prompt_tokens``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from types import MappingProxyType

from titrate.infra.llm.errors import UnknownModelError

__all__ = [
    "CACHE_READ_MULTIPLIER",
    "CACHE_WRITE_MULTIPLIER",
    "COST_EXPONENT",
    "PRICING",
    "ModelPricing",
    "compute_cost",
    "known_models",
]

TOKENS_PER_MILLION = Decimal(1_000_000)

CACHE_READ_MULTIPLIER = Decimal("0.1")
CACHE_WRITE_MULTIPLIER = Decimal("1.25")

# quote_event.cost_usd is numeric(10,6); quantising here means the value written
# to the trace store is the value the pricing module computed, not a rounding of it.
COST_EXPONENT = Decimal("0.000001")


@dataclass(frozen=True)
class ModelPricing:
    """USD per million tokens."""

    input_per_mtok: Decimal
    output_per_mtok: Decimal


PRICING: Mapping[str, ModelPricing] = MappingProxyType(
    {
        "claude-opus-5": ModelPricing(Decimal("5.00"), Decimal("25.00")),
        "claude-sonnet-5": ModelPricing(Decimal("3.00"), Decimal("15.00")),
        "claude-haiku-4-5": ModelPricing(Decimal("1.00"), Decimal("5.00")),
    }
)


def known_models() -> tuple[str, ...]:
    return tuple(sorted(PRICING))


def compute_cost(
    model_id: str,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int = 0,
    cache_creation_tokens: int = 0,
) -> Decimal:
    """Cost in USD for one call, quantised to six decimal places.

    Raises :class:`UnknownModelError` for a model that is not in the table. A
    zero would be worse than a crash: it would quietly deflate every
    cost-per-quote figure the evaluation harness reports.
    """
    try:
        pricing = PRICING[model_id]
    except KeyError:
        raise UnknownModelError(model_id, known_models()) from None

    for name, count in (
        ("prompt_tokens", prompt_tokens),
        ("completion_tokens", completion_tokens),
        ("cache_read_tokens", cache_read_tokens),
        ("cache_creation_tokens", cache_creation_tokens),
    ):
        if count < 0:
            raise ValueError(f"{name} cannot be negative; got {count}")

    input_rate = pricing.input_per_mtok
    billable = (
        Decimal(prompt_tokens) * input_rate
        + Decimal(completion_tokens) * pricing.output_per_mtok
        + Decimal(cache_read_tokens) * input_rate * CACHE_READ_MULTIPLIER
        + Decimal(cache_creation_tokens) * input_rate * CACHE_WRITE_MULTIPLIER
    )
    return (billable / TOKENS_PER_MILLION).quantize(COST_EXPONENT, rounding=ROUND_HALF_UP)

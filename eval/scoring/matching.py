"""Scoring the matching cascade: where lines resolve, how often that is right, what it cost.

plan.md Prompt 19. The tier distribution *is* the cost argument of spec §7.2 — a
cascade whose cheap tiers resolve most lines is the reason the system does not
make a model call per line — so it is measured and committed rather than
asserted.

Two things this module refuses to conflate:

**Resolving is not being right.** A tier that answers every line and is wrong a
tenth of the time is worse than one that abstains on those lines, because an
unmatched line is escalated to a human and a wrongly matched one is not
escalated at all. Accuracy is therefore reported *per tier*, against the
ground-truth catalogue product, and a tier's volume is meaningless without it.

**Abstaining on an off-catalogue product is correct.** The corpus deliberately
plants products the catalogue does not carry (spec §5.4,
``product_not_in_catalogue``). For those lines the right answer is no match at
all, so ``expected_product_ids`` is empty and a ``NONE`` result scores as correct.
Treating every ``NONE`` as a miss would make the honest behaviour look like the
failure and reward a cascade that guessed.

Lines whose predicted row could not be aligned to a ground-truth row are counted
and excluded from accuracy rather than scored against an arbitrary neighbour.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any
from uuid import UUID

from titrate.domain.enums import MatchTier

__all__ = [
    "TIER_ORDER",
    "CorpusMatchingScore",
    "LineOutcome",
    "PurposeUsage",
    "QuoteMatchingScore",
    "TierStats",
    "percentile",
    "score_matching",
]

#: Report order: the cascade's own, then NONE. Fixed so two baselines are
#: diffable line by line.
TIER_ORDER: tuple[MatchTier, ...] = (
    MatchTier.EXACT,
    MatchTier.FUZZY,
    MatchTier.EMBEDDING,
    MatchTier.LLM,
    MatchTier.NONE,
)

#: The tiers that resolve without a model call. The property
#: ``tests/test_cascade_economics.py`` asserts is about exactly these two.
FREE_TIERS: tuple[MatchTier, ...] = (MatchTier.EXACT, MatchTier.FUZZY)


@dataclass(frozen=True)
class LineOutcome:
    """One matched line, its ground truth, and what matching it cost."""

    quote_id: str
    line_index: int
    product_text: str | None
    tier: MatchTier
    predicted_product_id: UUID | None
    #: The catalogue product(s) the manifest says this line is. **Empty means the
    #: line is genuinely off-catalogue and no match is the right answer.** It is a
    #: set rather than one id because the WHO list carries genuine duplicates
    #: across formulations and the seeder keeps them (``CatalogueProduct``'s
    #: docstring): two rows can share a matching key, and a cascade that picked
    #: either one picked correctly.
    expected_product_ids: frozenset[UUID]
    #: False when the predicted line could not be aligned to a truth line at all.
    #: Such a line is counted but never scored.
    aligned: bool
    latency_ms: int
    tiers_attempted: tuple[MatchTier, ...] = ()
    calls: tuple[tuple[str, str, Decimal], ...] = ()
    """``(purpose, model_id, cost_usd)`` per model call this line caused."""
    call_latencies_ms: tuple[int, ...] = ()
    """Provider latency per call, as recorded. Replayed rather than re-measured."""

    @property
    def correct(self) -> bool | None:
        """Whether the cascade's answer equals the truth. ``None`` when unaligned."""
        if not self.aligned:
            return None
        if not self.expected_product_ids:
            return self.predicted_product_id is None
        return self.predicted_product_id in self.expected_product_ids

    @property
    def cost_usd(self) -> Decimal:
        return sum((cost for _purpose, _model, cost in self.calls), Decimal("0"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "quote_id": self.quote_id,
            "line_index": self.line_index,
            "product_text": self.product_text,
            "tier": self.tier.value,
            "predicted_product_id": _uuid_str(self.predicted_product_id),
            "expected_product_ids": sorted(str(value) for value in self.expected_product_ids),
            "aligned": self.aligned,
            "correct": self.correct,
            "latency_ms": self.latency_ms,
            "tiers_attempted": [tier.value for tier in self.tiers_attempted],
            "calls": [
                {"purpose": purpose, "model_id": model, "cost_usd": str(cost)}
                for purpose, model, cost in self.calls
            ],
        }


@dataclass(frozen=True)
class TierStats:
    """Volume and accuracy at one tier."""

    tier: MatchTier
    lines: int
    scored: int
    correct: int
    unaligned: int

    @property
    def accuracy(self) -> float | None:
        """Correct / scored, or ``None`` when nothing at this tier was scoreable."""
        return None if self.scored == 0 else self.correct / self.scored

    def to_dict(self, *, total_lines: int) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "lines": self.lines,
            "share": _ratio(self.lines, total_lines),
            "scored": self.scored,
            "correct": self.correct,
            "accuracy": self.accuracy,
            "unaligned": self.unaligned,
        }


@dataclass(frozen=True)
class PurposeUsage:
    """Model spend for one purpose across the split."""

    purpose: str
    calls: int
    cost_usd: Decimal

    def to_dict(self, *, quotes: int) -> dict[str, Any]:
        return {
            "purpose": self.purpose,
            "calls": self.calls,
            "calls_per_quote": _ratio(self.calls, quotes),
            "cost_usd": str(self.cost_usd),
            "cost_per_quote_usd": str(
                (self.cost_usd / quotes).quantize(Decimal("0.000001")) if quotes else Decimal("0")
            ),
        }


@dataclass(frozen=True)
class QuoteMatchingScore:
    """One quote's lines, so a baseline can be read per document as well as in total."""

    quote_id: str
    lines: tuple[LineOutcome, ...] = ()

    @property
    def cost_usd(self) -> Decimal:
        return sum((line.cost_usd for line in self.lines), Decimal("0"))

    @property
    def model_calls(self) -> int:
        return sum(len(line.calls) for line in self.lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "quote_id": self.quote_id,
            "lines": len(self.lines),
            "model_calls": self.model_calls,
            "cost_usd": str(self.cost_usd),
            "tiers": {
                tier.value: sum(1 for line in self.lines if line.tier is tier)
                for tier in TIER_ORDER
                if any(line.tier is tier for line in self.lines)
            },
        }


@dataclass(frozen=True)
class CorpusMatchingScore:
    """The whole split, aggregated. This is what the baseline file holds."""

    split: str
    quotes: tuple[QuoteMatchingScore, ...]
    outcomes: tuple[LineOutcome, ...]
    tiers: tuple[TierStats, ...] = field(default=())

    @property
    def total_lines(self) -> int:
        return len(self.outcomes)

    @property
    def scored_lines(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.aligned)

    @property
    def correct_lines(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.correct)

    @property
    def accuracy(self) -> float | None:
        return None if self.scored_lines == 0 else self.correct_lines / self.scored_lines

    @property
    def model_free_lines(self) -> int:
        """Lines resolved at EXACT or FUZZY — no model call anywhere in the cascade."""
        return sum(1 for outcome in self.outcomes if outcome.tier in FREE_TIERS)

    @property
    def model_free_share(self) -> float:
        return _ratio(self.model_free_lines, self.total_lines)

    @property
    def lines_with_a_model_call(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.calls)

    @property
    def latencies(self) -> tuple[int, ...]:
        """Cascade wall clock per line — the part this repository controls.

        Under replay the model call is served from a file, so this measures the
        database work and the vector search and *not* the provider round trip.
        That is the number a CI run can reproduce; the provider's own latency is
        preserved separately in :attr:`model_latencies`, which survives replay
        because it is recorded on the ``ModelCall`` rather than measured again.
        """
        return tuple(outcome.latency_ms for outcome in self.outcomes)

    @property
    def model_latencies(self) -> tuple[int, ...]:
        """Recorded provider latency, per model call. Empty when nothing was called."""
        return tuple(latency for outcome in self.outcomes for latency in outcome.call_latencies_ms)

    @property
    def total_cost_usd(self) -> Decimal:
        return sum((outcome.cost_usd for outcome in self.outcomes), Decimal("0"))

    def usage(self) -> tuple[PurposeUsage, ...]:
        """Calls and cost by purpose, in descending cost order."""
        calls: dict[str, int] = {}
        cost: dict[str, Decimal] = {}
        for outcome in self.outcomes:
            for purpose, _model, amount in outcome.calls:
                calls[purpose] = calls.get(purpose, 0) + 1
                cost[purpose] = cost.get(purpose, Decimal("0")) + amount
        return tuple(
            PurposeUsage(purpose=purpose, calls=calls[purpose], cost_usd=cost[purpose])
            for purpose in sorted(calls, key=lambda name: (-cost[name], name))
        )

    def to_dict(self) -> dict[str, Any]:
        quotes = len(self.quotes)
        return {
            "split": self.split,
            "quotes": quotes,
            "lines": self.total_lines,
            "distribution": [stats.to_dict(total_lines=self.total_lines) for stats in self.tiers],
            "accuracy": {
                "scored_lines": self.scored_lines,
                "correct_lines": self.correct_lines,
                "accuracy": self.accuracy,
                "unaligned_lines": self.total_lines - self.scored_lines,
            },
            "economics": {
                "model_free_lines": self.model_free_lines,
                "model_free_share": self.model_free_share,
                "lines_with_a_model_call": self.lines_with_a_model_call,
                "model_calls": sum(len(outcome.calls) for outcome in self.outcomes),
                "model_calls_per_quote": _ratio(
                    sum(len(outcome.calls) for outcome in self.outcomes), quotes
                ),
                "cost_usd": str(self.total_cost_usd),
                "cost_per_quote_usd": str(
                    (self.total_cost_usd / quotes).quantize(Decimal("0.000001"))
                    if quotes
                    else Decimal("0")
                ),
                "by_purpose": [usage.to_dict(quotes=quotes) for usage in self.usage()],
            },
            "latency_ms": {
                "note": (
                    "cascade wall clock per line, excluding the provider round trip "
                    "(the model call is replayed from a fixture)"
                ),
                "p50": percentile(self.latencies, 50),
                "p95": percentile(self.latencies, 95),
                "max": max(self.latencies, default=0),
            },
            "model_latency_ms": {
                "note": "provider latency as recorded at call time, per model call",
                "calls": len(self.model_latencies),
                "p50": percentile(self.model_latencies, 50),
                "p95": percentile(self.model_latencies, 95),
                "max": max(self.model_latencies, default=0),
            },
            "per_quote": [quote.to_dict() for quote in self.quotes],
        }


def score_matching(split: str, quotes: Sequence[QuoteMatchingScore]) -> CorpusMatchingScore:
    """Aggregate per-quote outcomes into the committed shape."""
    outcomes = tuple(line for quote in quotes for line in quote.lines)
    tiers = tuple(_tier_stats(tier, outcomes) for tier in TIER_ORDER)
    return CorpusMatchingScore(split=split, quotes=tuple(quotes), outcomes=outcomes, tiers=tiers)


def _tier_stats(tier: MatchTier, outcomes: Sequence[LineOutcome]) -> TierStats:
    at_tier = [outcome for outcome in outcomes if outcome.tier is tier]
    scored = [outcome for outcome in at_tier if outcome.aligned]
    return TierStats(
        tier=tier,
        lines=len(at_tier),
        scored=len(scored),
        correct=sum(1 for outcome in scored if outcome.correct),
        unaligned=len(at_tier) - len(scored),
    )


def percentile(values: Sequence[int], rank: int) -> int:
    """Nearest-rank percentile, which is what a latency budget is read against.

    Not interpolated: an interpolated p95 is a number no request took, and the
    question being asked ("how slow is the slow case") wants an observation.
    """
    if not values:
        return 0
    if not 0 < rank <= 100:
        raise ValueError(f"rank must be within (0, 100], got {rank}")
    ordered = sorted(values)
    index = -(-len(ordered) * rank // 100) - 1
    return ordered[max(0, min(index, len(ordered) - 1))]


def _ratio(numerator: int, denominator: int) -> float:
    return 0.0 if denominator == 0 else numerator / denominator


def _uuid_str(value: UUID | None) -> str | None:
    return None if value is None else str(value)


def format_distribution(score: CorpusMatchingScore) -> str:
    """The distribution table plan.md Prompt 19 asks to be printed."""
    header = f"{'tier':<12}{'lines':>8}{'share':>9}{'scored':>8}{'correct':>9}{'accuracy':>10}"
    rows = [header, "-" * len(header)]
    for stats in score.tiers:
        accuracy = "—" if stats.accuracy is None else f"{stats.accuracy * 100:.2f}%"
        rows.append(
            f"{stats.tier.value:<12}{stats.lines:>8}"
            f"{_ratio(stats.lines, score.total_lines) * 100:>8.2f}%"
            f"{stats.scored:>8}{stats.correct:>9}{accuracy:>10}"
        )
    rows.append("-" * len(header))
    rows.append(
        f"{'total':<12}{score.total_lines:>8}{100.0:>8.2f}%"
        f"{score.scored_lines:>8}{score.correct_lines:>9}"
        f"{'—' if score.accuracy is None else f'{score.accuracy * 100:.2f}%':>10}"
    )
    return "\n".join(rows)


def format_economics(score: CorpusMatchingScore) -> str:
    """Calls, cost and latency — the other half of the tier distribution's argument."""
    quotes = len(score.quotes)
    lines = [
        f"model-free lines   {score.model_free_lines} of {score.total_lines} "
        f"({score.model_free_share * 100:.2f}%)   [tiers EXACT + FUZZY]",
        f"lines paying       {score.lines_with_a_model_call}",
        f"cascade per line   p50 {percentile(score.latencies, 50)} ms   "
        f"p95 {percentile(score.latencies, 95)} ms   max {max(score.latencies, default=0)} ms",
        f"model round trip   p50 {percentile(score.model_latencies, 50)} ms   "
        f"p95 {percentile(score.model_latencies, 95)} ms   "
        f"max {max(score.model_latencies, default=0)} ms   [as recorded]",
    ]
    usages = score.usage()
    if not usages:
        lines.append("model calls        none — the cascade resolved this split for free")
        return "\n".join(lines)
    lines.append("")
    lines.append(f"{'purpose':<16}{'calls':>7}{'calls/quote':>13}{'cost':>12}{'cost/quote':>13}")
    for usage in usages:
        lines.append(
            f"{usage.purpose:<16}{usage.calls:>7}{_ratio(usage.calls, quotes):>13.3f}"
            f"{'$' + str(usage.cost_usd.quantize(Decimal('0.000001'))):>12}"
            f"{'$' + str((usage.cost_usd / quotes).quantize(Decimal('0.000001'))):>13}"
        )
    return "\n".join(lines)


def tier_counts(score: CorpusMatchingScore) -> Mapping[str, int]:
    """``{tier value: line count}`` for every tier, including the empty ones."""
    return {stats.tier.value: stats.lines for stats in score.tiers}

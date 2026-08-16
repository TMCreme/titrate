"""The eight risk rules of spec §8.1, as pure predicates over a fixed context.

**No model call appears anywhere in this package, by design.** Spec §8 states
why: if a quote is blocked, an operations person must be told exactly which rule
fired and on what value. "The model thought it looked unusual" is not something
a procurement team can act on, appeal, or audit. Every rule here is a comparison
between two numbers that both end up in the finding.

Three properties hold for every rule in this module and are what make the engine
testable with hand-built objects:

**They take one argument.** Every rule is ``(RiskContext) -> tuple[RiskFinding,
...]``, quote-level and line-level alike, so ``engine.evaluate`` can run them in
any order and a test can shuffle the list. Quote-level rules return at most one
finding; line-level rules return at most one *per line*.

**Absence is never a violation.** A ``None`` unit price, shelf life or lead time
is an outstanding field for the chase loop (spec §4.6), not a risk. Only a value
the supplier actually stated can breach a bound. The same reading applies to the
context's own gaps: no price band, no order history and no currency history all
mean "nothing to compare against", and a rule with nothing to compare against
says nothing. In particular ``price_band()`` raises
``InsufficientPriceHistoryError`` below two observations; ``context.py`` turns
that into ``price_band=None``, and :func:`price_outside_band` reads it as *no
band, therefore no finding* — never as a violation, and never by inventing a
bound.

**Both sides of the comparison are rendered into the finding.** ``Decimal`` and
``date`` are formatted here, where the units are still known, because
:class:`~titrate.decision.risk.types.RiskFinding` rejects an empty
``observed_value`` or ``expected_bound`` at construction.

The thresholds are :class:`RiskThresholds`, a copy of ``settings.risk`` carried
on the context rather than read from configuration: ``decision/`` may not import
``infra/`` (AGENT_CONTRACT §1), and a rule that reaches for a global would not be
a pure predicate. :meth:`RiskThresholds.from_settings` does the one-line copy at
the composition root.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from titrate.decision.risk.codes import RuleCode, severity_of
from titrate.decision.risk.types import RiskFinding

__all__ = [
    "LineFacts",
    "PriceBand",
    "RiskContext",
    "RiskThresholds",
    "Rule",
    "SupplierFacts",
    "currency_unexpected",
    "lead_time_excessive",
    "price_outside_band",
    "price_revised_mid_thread",
    "product_not_in_catalogue",
    "quantity_implausible",
    "shelf_life_below_min",
    "supplier_not_approved",
]


# --------------------------------------------------------------------------
# the context: everything a rule is allowed to know
# --------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class RiskThresholds:
    """The four numbers spec §8.1 leaves configurable.

    A structural copy of ``titrate.infra.config.RiskSettings``, defaulted to the
    same values as ``config/default.yaml``. It is copied rather than imported so
    that a rule test needs no settings object and no configuration file, and so
    that ``decision/`` keeps its no-``infra`` guarantee.
    """

    min_shelf_life_months: int = 24
    price_band_sigma: Decimal = Decimal("2.5")
    quantity_multiple_limit: int = 100
    max_lead_time_days: int = 180

    @classmethod
    def from_settings(cls, risk: Any) -> RiskThresholds:  # noqa: ANN401 - see docstring
        """Copy the four values off anything shaped like ``settings.risk``.

        Duck-typed on purpose: naming the type would mean importing ``infra``,
        which ``decision/`` may not do. A missing attribute raises
        ``AttributeError`` here rather than silently defaulting — a threshold
        that quietly reverted to 24 months would change which quotations block
        without changing a single test.
        """
        return cls(
            min_shelf_life_months=int(risk.min_shelf_life_months),
            price_band_sigma=Decimal(str(risk.price_band_sigma)),
            quantity_multiple_limit=int(risk.quantity_multiple_limit),
            max_lead_time_days=int(risk.max_lead_time_days),
        )


@dataclass(frozen=True, slots=True)
class PriceBand:
    """A trailing acceptance band for one catalogue product.

    Produced by ``domain.seed.price_history.price_band`` at ±
    ``RiskThresholds.price_band_sigma``. ``observations`` and ``currency`` are
    carried so the finding can say what the band was computed *from* — a bound
    with no sample size behind it is not something anyone can appeal.

    The bounds are inclusive: a price sitting exactly on one is inside ±sigma.
    """

    low: Decimal
    high: Decimal
    currency: str
    observations: int

    def contains(self, price: Decimal) -> bool:
        return self.low <= price <= self.high


@dataclass(frozen=True, slots=True)
class LineFacts:
    """One quote line, plus the history it is judged against.

    Every field is the value as extracted or as looked up — no defaults are
    substituted anywhere, because ``None`` is the signal that drives the chase
    loop and a zero would be a fact the supplier never stated.

    ``match_tier`` is a plain ``str | None`` rather than the ``MatchTier`` enum:
    that enum lives in ``domain/enums.py`` (layer 2) and ``decision/`` may import
    only ``domain.schemas`` and ``domain.normalise``. ``None`` means the cascade
    has not run on this line yet, which is not the same fact as "it ran and found
    nothing" — see :func:`product_not_in_catalogue`.
    """

    line_id: UUID | None
    line_no: int
    product_text: str | None
    matched_product_id: UUID | None
    match_tier: str | None
    unit_price: Decimal | None
    currency: str | None
    quantity: int | None
    lead_time_days: int | None
    shelf_life_months: int | None
    # None means "no band exists", never "a band of zero width". See the module
    # docstring: below two observations price_band() raises rather than
    # returning a degenerate band, and that must not become a finding.
    price_band: PriceBand | None = None
    median_historical_quantity: int | None = None
    # What this line's unit price was before the reply currently being evaluated.
    # Supplied by the caller (the merge layer knows it; nothing persists it yet).
    previous_unit_price: Decimal | None = None
    previous_round_no: int | None = None


@dataclass(frozen=True, slots=True)
class SupplierFacts:
    """The supplier of the quote under evaluation, and what we have seen from them."""

    supplier_id: UUID | None
    name: str
    is_approved: bool
    # Inclusive: the last calendar day the approval covers (see models.Supplier).
    approved_until: date | None = None
    # Upper-case ISO codes seen on this supplier's *earlier* quotes. Empty means
    # "we have no history", which cannot make any currency unexpected.
    known_currencies: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class RiskContext:
    """Everything the eight rules may read. Nothing else is in scope.

    Explicit rather than a session or an ORM row so that every rule test is a
    hand-built object (AGENT_CONTRACT §7) and so that what a rule *could* have
    looked at is visible in one place. ``context.py`` is the only module that
    knows how to fill it in from persisted state.
    """

    quote_id: UUID
    supplier: SupplierFacts
    # Virtual time (spec §6), not wall time: a demo that fast-forwards a
    # supplier out of approval must see SUPPLIER_NOT_APPROVED fire. Required,
    # with no default, because every default instant is either wrong or a lie.
    as_of: datetime
    lines: tuple[LineFacts, ...] = ()
    thresholds: RiskThresholds = RiskThresholds()

    def __post_init__(self) -> None:
        lines: Iterable[LineFacts] = self.lines
        object.__setattr__(self, "lines", tuple(lines))
        if self.as_of.tzinfo is None or self.as_of.utcoffset() is None:
            raise ValueError(
                f"RiskContext.as_of must be timezone-aware; got {self.as_of!r}. "
                "Virtual time is compared against a supplier's approval date, and "
                "a naive instant makes that comparison ambiguous."
            )


Rule = Callable[[RiskContext], tuple[RiskFinding, ...]]


# --------------------------------------------------------------------------
# rendering helpers — both sides of every comparison end up in the finding
# --------------------------------------------------------------------------


def _amount(value: Decimal, currency: str | None) -> str:
    """``USD 2.0000``. Fixed-point, so a small price never renders as ``2E-4``."""
    rendered = format(value, "f")
    return f"{currency} {rendered}" if currency else rendered


def _line_label(line: LineFacts) -> str:
    product = line.product_text.strip() if line.product_text else "(no product text)"
    return f"line {line.line_no} ({product})"


def _finding(
    code: RuleCode,
    *,
    line: LineFacts | None,
    observed: str,
    expected: str,
    message: str,
) -> RiskFinding:
    return RiskFinding(
        rule_code=str(code),
        severity=severity_of(code),
        line_id=line.line_id if line is not None else None,
        observed_value=observed,
        expected_bound=expected,
        message=message,
    )


# --------------------------------------------------------------------------
# the five blocking rules
# --------------------------------------------------------------------------


def supplier_not_approved(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — ``is_approved`` false, or ``approved_until`` in the past.

    Quote-level: an unapproved supplier taints every line, so one finding with
    ``line_id=None`` rather than one per line.

    ``approved_until`` names the last day the approval covers, so the boundary is
    ``approved_until < as_of.date()`` — a quote received *on* the expiry date is
    still covered. Comparing dates, not instants: approval lapses on a calendar
    day (see ``models.Supplier.approved_until``), and comparing a date against a
    timestamp would make the outcome depend on the time of day.
    """
    supplier = context.supplier
    today = context.as_of.date()

    if not supplier.is_approved:
        lapse = (
            f", approved_until {supplier.approved_until.isoformat()}"
            if supplier.approved_until is not None
            else ""
        )
        return (
            _finding(
                RuleCode.SUPPLIER_NOT_APPROVED,
                line=None,
                observed=f"{supplier.name}: is_approved=false{lapse}",
                expected="a supplier flagged approved in the supplier register",
                message=(
                    f"{supplier.name} is not an approved supplier. Approve the supplier "
                    "or reject the quotation; no line of it can be accepted as it stands."
                ),
            ),
        )

    if supplier.approved_until is not None and supplier.approved_until < today:
        return (
            _finding(
                RuleCode.SUPPLIER_NOT_APPROVED,
                line=None,
                observed=(
                    f"{supplier.name}: approval expired {supplier.approved_until.isoformat()}"
                ),
                expected=f"approval valid on {today.isoformat()}, the date of this quotation",
                message=(
                    f"{supplier.name}'s approval lapsed on "
                    f"{supplier.approved_until.isoformat()}, before this quotation was "
                    f"received on {today.isoformat()}. Renew the approval to proceed."
                ),
            ),
        )

    return ()


def product_not_in_catalogue(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — no match at any cascade tier.

    Fires only when the cascade has actually run and come back empty
    (``match_tier`` set, ``matched_product_id`` null). ``match_tier is None``
    means matching has not happened yet, and blocking on that would block every
    quote in the window between extraction and matching — a rule firing on our
    own pipeline's ordering rather than on anything the supplier did.
    """
    findings: list[RiskFinding] = []
    for line in context.lines:
        if line.matched_product_id is not None or line.match_tier is None:
            continue
        findings.append(
            _finding(
                RuleCode.PRODUCT_NOT_IN_CATALOGUE,
                line=line,
                observed=f"{_line_label(line)}: no match, cascade tier '{line.match_tier}'",
                expected="a catalogue product matched at some tier of the cascade",
                message=(
                    f"{_line_label(line)} could not be resolved to any product in the "
                    "catalogue. Add the product to the catalogue or correct the line "
                    "before this quotation can proceed."
                ),
            )
        )
    return tuple(findings)


def price_outside_band(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — unit price outside ±sigma of the trailing mean.

    The sigma is applied when the band is computed (``price_band()`` at
    ``thresholds.price_band_sigma``), so what this rule compares is the price
    against the band's endpoints, inclusive.

    Two silences are deliberate and are both "nothing to compare against", not
    "nothing wrong": a line with no stated price, and a product whose history is
    too thin for a band — ``price_band()`` raises
    ``InsufficientPriceHistoryError`` below two observations and ``context.py``
    stores ``None``. Inventing a bound from one observation would make every
    second quotation for a new product look anomalous.

    The band is computed from the seeded history's currency (USD). When a line is
    quoted in another currency the comparison is still made, but the finding says
    so in as many words — no FX rate is applied and none is implied. A blocking
    finding an operator can read and dismiss is better than a price check that
    silently skips a quarter of the corpus.
    """
    findings: list[RiskFinding] = []
    for line in context.lines:
        band = line.price_band
        if band is None or line.unit_price is None or band.contains(line.unit_price):
            continue

        mismatch = line.currency is not None and line.currency.upper() != band.currency.upper()
        note = (
            f"; band currency {band.currency}, line quoted in {line.currency}, "
            "no FX conversion applied"
            if mismatch
            else ""
        )
        direction = "below" if line.unit_price < band.low else "above"
        findings.append(
            _finding(
                RuleCode.PRICE_OUTSIDE_BAND,
                line=line,
                observed=f"{_line_label(line)}: {_amount(line.unit_price, line.currency)}",
                expected=(
                    f"{_amount(band.low, band.currency)} to {_amount(band.high, band.currency)} "
                    f"(mean ±{context.thresholds.price_band_sigma}σ over "
                    f"{band.observations} observations){note}"
                ),
                message=(
                    f"{_line_label(line)} is priced {direction} the trailing band for this "
                    f"catalogue product"
                    + (
                        " — note the quotation's currency differs from the band's, and no "
                        "FX conversion is applied"
                        if mismatch
                        else ""
                    )
                    + "."
                ),
            )
        )
    return tuple(findings)


def shelf_life_below_min(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — remaining shelf life under the configured minimum (default 24).

    Strictly below: exactly the minimum is acceptable. A line with no stated
    shelf life is an outstanding field to chase, not a violation.
    """
    minimum = context.thresholds.min_shelf_life_months
    findings: list[RiskFinding] = []
    for line in context.lines:
        if line.shelf_life_months is None or line.shelf_life_months >= minimum:
            continue
        findings.append(
            _finding(
                RuleCode.SHELF_LIFE_BELOW_MIN,
                line=line,
                observed=f"{_line_label(line)}: {line.shelf_life_months} months",
                expected=f"at least {minimum} months",
                message=(
                    f"{_line_label(line)} offers {line.shelf_life_months} months of shelf "
                    f"life against a {minimum}-month minimum. Ask the supplier for a "
                    "later-dated batch or obtain an exception before accepting."
                ),
            )
        )
    return tuple(findings)


def price_revised_mid_thread(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — a reply changes a unit price the supplier already gave.

    Blocking because it is a contradiction, not an error: both numbers came from
    the supplier and the agent cannot decide which one is the offer.

    Compared with ``!=`` on ``Decimal``, which is numeric rather than textual —
    ``Decimal("5.0")`` and ``Decimal("5.0000")`` are the same price and a
    ``numeric(14,4)`` round-trip may return either scale. A price *withdrawn*
    (previously stated, now absent) is a chase, not a contradiction.
    """
    findings: list[RiskFinding] = []
    for line in context.lines:
        previous = line.previous_unit_price
        if previous is None or line.unit_price is None or line.unit_price == previous:
            continue
        round_note = f" in round {line.previous_round_no}" if line.previous_round_no else ""
        findings.append(
            _finding(
                RuleCode.PRICE_REVISED_MID_THREAD,
                line=line,
                observed=f"{_line_label(line)}: now {_amount(line.unit_price, line.currency)}",
                expected=f"{_amount(previous, line.currency)}, as quoted{round_note}",
                message=(
                    f"{_line_label(line)} was quoted at "
                    f"{_amount(previous, line.currency)}{round_note} and is now "
                    f"{_amount(line.unit_price, line.currency)}. Confirm with the supplier "
                    "which price stands; the agent will not choose between them."
                ),
            )
        )
    return tuple(findings)


# --------------------------------------------------------------------------
# the three advisory rules
# --------------------------------------------------------------------------


def quantity_implausible(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — more than 100× the median historical order for that product.

    Strictly greater: exactly the multiple is inside. Two silences, both "no
    basis for comparison": a product with no order history, and a median of zero
    — ``100 × 0`` is a bound of "at most nothing", which would flag every
    quotation for such a product rather than telling anyone anything.
    """
    limit = context.thresholds.quantity_multiple_limit
    findings: list[RiskFinding] = []
    for line in context.lines:
        median = line.median_historical_quantity
        if line.quantity is None or median is None or median <= 0:
            continue
        bound = limit * median
        if line.quantity <= bound:
            continue
        findings.append(
            _finding(
                RuleCode.QUANTITY_IMPLAUSIBLE,
                line=line,
                observed=f"{_line_label(line)}: {line.quantity} units",
                expected=(
                    f"at most {bound} units ({limit}× the median historical order of "
                    f"{median} units)"
                ),
                message=(
                    f"{_line_label(line)} asks for {line.quantity} units, more than {limit}× "
                    f"the median historical order of {median}. Check for a decimal-point or "
                    "pack-size error before treating the figure as real."
                ),
            )
        )
    return tuple(findings)


def currency_unexpected(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — a currency outside the supplier's historical set.

    An empty historical set means we have never seen this supplier quote, which
    cannot make any currency unexpected; firing there would flag every supplier's
    first quotation. Comparison is on the upper-cased ISO code, so ``usd`` and
    ``USD`` are the same currency rather than a finding about capitalisation.
    """
    known = {code.upper() for code in context.supplier.known_currencies}
    if not known:
        return ()

    findings: list[RiskFinding] = []
    for line in context.lines:
        if line.currency is None or line.currency.upper() in known:
            continue
        findings.append(
            _finding(
                RuleCode.CURRENCY_UNEXPECTED,
                line=line,
                observed=f"{_line_label(line)}: {line.currency.upper()}",
                expected=(
                    f"one of {', '.join(sorted(known))}, previously quoted by "
                    f"{context.supplier.name}"
                ),
                message=(
                    f"{_line_label(line)} is priced in {line.currency.upper()}, which "
                    f"{context.supplier.name} has not quoted in before. Confirm the "
                    "currency before comparing this price against any other offer."
                ),
            )
        )
    return tuple(findings)


def lead_time_excessive(context: RiskContext) -> tuple[RiskFinding, ...]:
    """spec §8.1 — lead time over the configured maximum (default 180 days).

    Strictly greater: exactly the maximum is inside.
    """
    maximum = context.thresholds.max_lead_time_days
    findings: list[RiskFinding] = []
    for line in context.lines:
        if line.lead_time_days is None or line.lead_time_days <= maximum:
            continue
        findings.append(
            _finding(
                RuleCode.LEAD_TIME_EXCESSIVE,
                line=line,
                observed=f"{_line_label(line)}: {line.lead_time_days} days",
                expected=f"at most {maximum} days",
                message=(
                    f"{_line_label(line)} quotes a {line.lead_time_days}-day lead time "
                    f"against a {maximum}-day limit. It does not block a follow-up, but "
                    "the quotation cannot be accepted automatically."
                ),
            )
        )
    return tuple(findings)


# Declaration order only. ``engine.evaluate`` sorts what it collects, so this
# tuple's order does not reach the report — a property the suite asserts by
# shuffling it.
ALL_RULES: Sequence[Rule] = (
    supplier_not_approved,
    product_not_in_catalogue,
    price_outside_band,
    shelf_life_below_min,
    price_revised_mid_thread,
    quantity_implausible,
    currency_unexpected,
    lead_time_excessive,
)

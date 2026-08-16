"""Assemble a :class:`RiskContext` from persisted state — the impure half.

This is the **only** module in ``decision/risk/`` that holds a session or issues
a query. Everything the eight rules read is gathered here and frozen into plain
values first, which is what lets ``rules.py`` be tested with hand-built objects
and read as eight comparisons rather than eight database calls.

Four things are looked up, and the reasoning behind each matters more than the
SQL:

**The price band** comes from ``domain.seed.price_history.price_band`` at
``thresholds.price_band_sigma`` — the one function in the project that computes
one. Below two observations it raises ``InsufficientPriceHistoryError``, and that
is translated here into ``price_band=None``, i.e. *no band exists*. It is never
caught and turned into a bound: a band invented from a single observation would
make every second quotation for a new product look anomalous, and a zero-width
band would flag every quotation for it.

**The median historical order quantity** is taken from quote lines on *earlier*
quotations matched to the same catalogue product, across all suppliers. There is
no purchase-order table in this project, so lines already seen are the only order
history that exists; the alternative — no history at all — would make
``QUANTITY_IMPLAUSIBLE`` a rule that can never fire.

**The supplier's currency history** is the set of currencies on that supplier's
*earlier* quotations, plus any price observation attributed to them. Earlier, not
all, because "historical" has to mean something: a currency cannot be judged
against a set that includes the quotation being judged.

**Previous unit prices** are passed in by the caller. Nothing persists "what the
supplier said last round" until the merge layer lands, and defaulting the
argument to "there was no previous price" silently disables
``PRICE_REVISED_MID_THREAD``. Making it an argument keeps the omission visible at
the call site.

The history cut-off is the quotation's own ``received_at``, and the quotation
itself is always excluded, so re-evaluating a quote after a reply reads the same
history it did the first time.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping
from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from titrate.decision.risk.rules import (
    LineFacts,
    PriceBand,
    RiskContext,
    RiskThresholds,
    SupplierFacts,
)
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.price_models import PriceHistory
from titrate.domain.seed.price_history import InsufficientPriceHistoryError, price_band

__all__ = ["build_context"]


def build_context(
    session: Session,
    *,
    quote_id: UUID,
    as_of: datetime,
    thresholds: RiskThresholds | None = None,
    previous_unit_prices: Mapping[UUID, Decimal] | None = None,
    previous_round_no: int | None = None,
) -> RiskContext:
    """Everything the rules need about one quotation, as plain values.

    ``as_of`` is virtual time (spec §6) and must be timezone-aware;
    :class:`RiskContext` refuses a naive instant. ``previous_unit_prices`` maps
    ``quote_line.id`` to the price that line carried before the reply now being
    evaluated — see the module docstring.

    Raises ``LookupError`` if the quotation does not exist. An empty context
    would evaluate clean, and "no findings" is exactly what a caller must not be
    told about a quote nobody could read.
    """
    resolved = thresholds if thresholds is not None else RiskThresholds()
    previous = dict(previous_unit_prices or {})

    quote = session.get(Quote, quote_id)
    if quote is None:
        raise LookupError(
            f"no quote {quote_id}; risk cannot be evaluated against a quote that is not there"
        )

    supplier = quote.supplier
    lines = sorted(quote.lines, key=lambda line: line.line_no)
    matched = [line.matched_product_id for line in lines if line.matched_product_id is not None]
    product_ids = set(matched)

    bands = _price_bands(session, product_ids, sigma=resolved.price_band_sigma)
    medians = _median_quantities(session, product_ids, before=quote.received_at, exclude=quote.id)
    currencies = _supplier_currencies(
        session, supplier_id=quote.supplier_id, before=quote.received_at, exclude=quote.id
    )

    return RiskContext(
        quote_id=quote.id,
        supplier=SupplierFacts(
            supplier_id=supplier.id,
            name=supplier.name,
            is_approved=supplier.is_approved,
            approved_until=supplier.approved_until,
            known_currencies=currencies,
        ),
        as_of=as_of,
        lines=tuple(
            _line_facts(line, bands, medians, previous, previous_round_no) for line in lines
        ),
        thresholds=resolved,
    )


def _line_facts(
    line: QuoteLine,
    bands: dict[UUID, PriceBand],
    medians: dict[UUID, int],
    previous: dict[UUID, Decimal],
    previous_round_no: int | None,
) -> LineFacts:
    """One persisted line, plus the history keyed on the product it matched.

    An unmatched line has no product to look history up by, so it gets no band
    and no median — which is "nothing to compare against", exactly as it is for a
    matched product whose history is too thin.
    """
    product_id = line.matched_product_id
    return LineFacts(
        line_id=line.id,
        line_no=line.line_no,
        product_text=line.product_text,
        matched_product_id=product_id,
        match_tier=line.match_tier,
        unit_price=line.unit_price,
        currency=line.currency,
        quantity=line.quantity,
        lead_time_days=line.lead_time_days,
        shelf_life_months=line.shelf_life_months,
        price_band=bands.get(product_id) if product_id is not None else None,
        median_historical_quantity=medians.get(product_id) if product_id is not None else None,
        previous_unit_price=previous.get(line.id),
        previous_round_no=previous_round_no if line.id in previous else None,
    )


def _price_bands(
    session: Session, product_ids: set[UUID], *, sigma: Decimal
) -> dict[UUID, PriceBand]:
    """A band per product that has one. Products with too little history are absent.

    The sample size and currency come from a single grouped query so the finding
    can say what the band was computed from; the bounds themselves come from
    ``price_band`` rather than being recomputed here, because that function is
    where the sample-versus-population decision is made and two implementations
    of it would eventually disagree in the fourth decimal place.
    """
    if not product_ids:
        return {}

    summary = {
        product_id: (count, currency)
        for product_id, count, currency in session.execute(
            select(
                PriceHistory.catalogue_product_id,
                func.count(),
                func.min(PriceHistory.currency),
            )
            .where(PriceHistory.catalogue_product_id.in_(product_ids))
            .group_by(PriceHistory.catalogue_product_id)
        ).all()
    }

    bands: dict[UUID, PriceBand] = {}
    for product_id in product_ids:
        try:
            low, high = price_band(session, product_id, sigma)
        except InsufficientPriceHistoryError:
            # Not an error condition and not a violation: this product simply has
            # no band. The rule reads the absence and says nothing.
            continue
        count, currency = summary.get(product_id, (0, None))
        bands[product_id] = PriceBand(
            low=low, high=high, currency=currency or "", observations=int(count)
        )
    return bands


def _median_quantities(
    session: Session, product_ids: set[UUID], *, before: datetime, exclude: UUID
) -> dict[UUID, int]:
    """Median order quantity per product, over earlier quotations only."""
    if not product_ids:
        return {}

    rows = session.execute(
        select(QuoteLine.matched_product_id, QuoteLine.quantity)
        .join(Quote, Quote.id == QuoteLine.quote_id)
        .where(
            QuoteLine.matched_product_id.in_(product_ids),
            QuoteLine.quantity.is_not(None),
            Quote.id != exclude,
            Quote.received_at < before,
        )
    ).all()

    observed: dict[UUID, list[int]] = {}
    for product_id, quantity in rows:
        observed.setdefault(product_id, []).append(int(quantity))

    # Rounded up. An even-sized sample gives a fractional median, and rounding it
    # up widens the bound the quantity is compared against — away from a finding
    # rather than towards one, which is the right direction for a rule whose
    # false positives cost a human's attention.
    return {
        product_id: math.ceil(statistics.median(quantities))
        for product_id, quantities in observed.items()
    }


def _supplier_currencies(
    session: Session, *, supplier_id: UUID, before: datetime, exclude: UUID
) -> frozenset[str]:
    """Upper-case ISO codes this supplier has quoted in before.

    Empty means "no history", which the rule reads as "nothing can be
    unexpected" — not as "every currency is unexpected".
    """
    quoted = session.execute(
        select(QuoteLine.currency)
        .join(Quote, Quote.id == QuoteLine.quote_id)
        .where(
            Quote.supplier_id == supplier_id,
            Quote.id != exclude,
            Quote.received_at < before,
            QuoteLine.currency.is_not(None),
        )
        .distinct()
    ).scalars()

    observed = session.execute(
        select(PriceHistory.currency)
        .where(PriceHistory.supplier_id == supplier_id, PriceHistory.observed_at < before)
        .distinct()
    ).scalars()

    return frozenset(code.strip().upper() for code in [*quoted, *observed] if code)

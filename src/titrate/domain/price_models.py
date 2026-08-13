"""Observed unit prices per catalogue product — the evidence behind ``PRICE_OUTSIDE_BAND``.

This lives in its own module rather than in :mod:`titrate.domain.models` for one
reason: the four core tables are the *quote* domain and are mutually referential,
while price history is reference data that only ever points at
``catalogue_product``. Splitting it keeps the core module readable and lets the
seeder own its own table without editing a file four other waves depend on.

It is still a :class:`titrate.infra.db.Base` subclass, so ``alembic --autogenerate``
sees it exactly like the others — provided something imports this module.
``alembic/env.py`` must therefore list ``titrate.domain.price_models`` in
``MODEL_MODULES``; see the handoff note in this wave's report.

Spec §8.1 states the rule this table exists for: a unit price outside ±2.5σ of
the trailing mean for that catalogue product is *blocking*. That is why the table
is seeded on day one — a risk rule with no history to fire against is a rule that
silently never fires.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import CHAR, DateTime, ForeignKey, Index, Numeric, Uuid, text
from sqlalchemy.orm import Mapped, mapped_column

from titrate.infra.db import Base

__all__ = ["PriceHistory"]

_UUID_PK = text("gen_random_uuid()")


class PriceHistory(Base):
    """One observed unit price for one catalogue product at one instant.

    ``supplier_id`` is nullable and stays ``NULL`` for seeded observations: the
    seeded history is a *market* series standing in for procurement records the
    project does not have, and attributing it to one of the twelve simulated
    suppliers would invent a fact. Real observations harvested from accepted
    quotes will carry the supplier.

    ``unit_price`` is ``numeric(14,4)`` to match ``quote_line.unit_price`` — the
    band is compared against that column, and comparing two different scales
    would make ``PRICE_OUTSIDE_BAND`` fire on rounding error.
    """

    __tablename__ = "price_history"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    catalogue_product_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("catalogue_product.id", ondelete="CASCADE"), nullable=False
    )
    unit_price: Mapped[Decimal] = mapped_column(Numeric(14, 4), nullable=False)
    currency: Mapped[str] = mapped_column(CHAR(3), nullable=False)
    observed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # ON DELETE SET NULL rather than RESTRICT: losing the attribution of a
    # historical price is acceptable, losing the observation is not — the band is
    # computed from the series, and a hole in it moves the mean.
    supplier_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("supplier.id", ondelete="SET NULL"), nullable=True
    )

    __table_args__ = (
        # The only access pattern: "the trailing window for this product". A
        # composite in this order serves both the equality and the range.
        Index(
            "ix_price_history_catalogue_product_id_observed_at",
            "catalogue_product_id",
            "observed_at",
        ),
    )

    def __repr__(self) -> str:
        return f"<PriceHistory {self.catalogue_product_id} {self.unit_price} {self.currency}>"

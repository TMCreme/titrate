"""The ``offer`` row — what an ``ACCEPT`` actually produces (spec §4.2, §4.4).

Spec §4.4 step 4 is one clause long — *"ACCEPT → write offer rows, status
ACCEPTED, run state RESOLVED"* — and this table is the first of the three. It is
the only artefact of the whole loop that a buyer would act on, so it is a
**snapshot, not a view**: every commercial value is copied off the ``quote_line``
row at the instant of acceptance rather than joined back to it. A later
correction to a line, a re-extraction after a reply, or a merge that revises a
price must not silently rewrite an offer that has already been made. Reading
these numbers through a join would do exactly that.

Three columns are ``NOT NULL`` because an offer without them is not an offer:

``unit_price``, ``currency``, ``quantity``
    The commitment itself. All three are in ``confidence.required_fields``, so a
    quote that reaches ``ACCEPT`` has them by construction — but the constraint
    is not a restatement of the configuration, it is the guarantee that survives
    a mis-edited configuration. The executor checks the same three before it
    builds the row and raises naming the line, so the constraint is never the
    thing that reports the problem; it is the thing that makes the check
    unbypassable.

The rest are nullable on purpose. ``lead_time_days`` is the field spec §3.5
names optional and never chased for, so it is ``NULL`` on a large fraction of
perfectly good quotes; ``incoterm`` and ``shelf_life_months`` are required by the
shipped configuration but that configuration is a setting, not a schema fact;
and ``product_id`` is nullable because the matching cascade is allowed to abstain
(``MatchTier.NONE``). An abstention normally blocks acceptance through the
``PRODUCT_NOT_IN_CATALOGUE`` rule, but that rule lives in ``decision/`` and this
table must not encode an assumption that the risk engine has run.

``line_id`` is ``UNIQUE``: one line yields one offer, ever. A second round that
somehow re-executed ``ACCEPT`` would otherwise duplicate the whole commitment
silently, and duplicated money is the one failure this project cannot instrument
its way out of after the fact.

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the table. A missing entry does not error — it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from uuid import UUID

from sqlalchemy import (
    CHAR,
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.orm import Mapped, mapped_column

from titrate.infra.db import Base

__all__ = ["Offer"]

_UUID_PK = text("gen_random_uuid()")


class Offer(Base):
    """One accepted line, frozen at the values it was accepted on."""

    __tablename__ = "offer"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE on both parents, matching quote_line and risk_finding: an offer is
    # a fact *about* a quotation's line and has no meaning without it. Nothing in
    # the application deletes a quote; this is about what a manual cleanup of
    # test data does.
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    line_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote_line.id", ondelete="CASCADE"), nullable=False
    )
    # RESTRICT, matching quote_line.matched_product_id: a catalogue product that
    # something has been bought against may not be deleted out from under it.
    product_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("catalogue_product.id", ondelete="RESTRICT"), nullable=True
    )

    # numeric(14,4) and CHAR(3), identical to quote_line: the snapshot is a copy,
    # and a column that rounded on the way in would make the offer disagree with
    # the line it was written from.
    unit_price: Mapped[Decimal] = mapped_column(Numeric(14, 4), nullable=False)
    currency: Mapped[str] = mapped_column(CHAR(3), nullable=False)
    quantity: Mapped[int] = mapped_column(Integer, nullable=False)
    incoterm: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Spec §3.5 names this one optional and never chased for, so NULL here is the
    # ordinary case rather than a defect.
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shelf_life_months: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # Wall clock, server-defaulted, exactly like every other created_at in the
    # project: this is audit metadata. *When the offer was made* on the business
    # timeline is the ACTION event's created_at_virtual, which is written in the
    # same transaction.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("line_id", name="uq_offer_line_id"),
        # A zero or negative quantity is not a small offer, it is a broken one.
        # QUANTITY_IMPLAUSIBLE (spec §8.1) is advisory and would not stop it, so
        # the floor is here.
        CheckConstraint("quantity > 0", name="quantity_positive"),
        # Zero is a legal price (a donation line, a sample); negative is not.
        CheckConstraint("unit_price >= 0", name="unit_price_non_negative"),
        CheckConstraint("lead_time_days IS NULL OR lead_time_days >= 0", name="lead_time_sane"),
        CheckConstraint(
            "shelf_life_months IS NULL OR shelf_life_months >= 0", name="shelf_life_sane"
        ),
        # Every read of this table is "the offers of one quotation".
        Index("ix_offer_quote_id", "quote_id"),
    )

    def __repr__(self) -> str:
        return f"<Offer {self.quantity} x {self.unit_price} {self.currency} on line {self.line_id}>"

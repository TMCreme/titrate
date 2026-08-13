"""The core ORM tables from spec §3: catalogue, supplier, quote, quote line.

They land together because they are mutually referential; splitting them across
waves would mean a throwaway migration.

Three conventions run through the whole module and are worth stating once:

**Absence is data.** Every extracted field on :class:`QuoteLine` is nullable. A
``NULL`` unit price is not a defect to be defaulted away — it is precisely the
signal that drives ``outstanding_fields``, which drives the chase loop (spec
§4.6). Nothing in this layer may substitute a zero or an empty string for a
value the supplier did not give.

**Enums are text plus a CHECK.** See :mod:`titrate.domain.enums` for why. The
consequence here is that these columns are typed ``Mapped[str]``, not
``Mapped[SomeEnum]``: a value loaded from the database really is a plain string,
and claiming otherwise would be a lie mypy could not catch.

**Wall time is a server default; virtual time never is.** ``created_at`` columns
are audit metadata and take ``now()`` from PostgreSQL. ``quote.received_at`` is
on the *virtual* clock (spec §6) and deliberately has no default at all, so it
can only be populated by a caller holding a :class:`~titrate.infra.clock.Clock`.
"""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CHAR,
    Boolean,
    CheckConstraint,
    Date,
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
from sqlalchemy.dialects.postgresql import ARRAY, JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from titrate.domain.enums import MatchTier, PersonaName, QuoteStatus, SourceType, sql_value_list
from titrate.infra.db import Base

__all__ = ["CatalogueProduct", "Quote", "QuoteLine", "Supplier"]

# gen_random_uuid() is core PostgreSQL from 13 onwards, so no extension is
# needed. Generating the key server-side means a row inserted by a migration, a
# psql session or the ORM all get keys from the same source.
_UUID_PK = text("gen_random_uuid()")

# An empty text[] rather than NULL: a GIN index over synonyms is searched on
# every fuzzy match, and "no synonyms" and "unknown synonyms" are not different
# facts about a catalogue product.
_EMPTY_TEXT_ARRAY = text("'{}'::text[]")
# Every timestamp in this module is DateTime(timezone=True). A naive datetime is
# not representable in the schema, so a caller that dropped the timezone fails at
# the boundary rather than storing an ambiguous instant.


class CatalogueProduct(Base):
    """A product from the WHO Model List of Essential Medicines (spec §3.1).

    The matching key is the tuple ``(inn_normalised, strength_value,
    strength_unit, dosage_form)``. It is deliberately *not* a unique constraint:
    the WHO list contains genuine duplicates across formulations, and rejecting
    them at seed time would lose catalogue entries to protect an invariant the
    cascade does not actually need.
    """

    __tablename__ = "catalogue_product"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    inn: Mapped[str] = mapped_column(Text, nullable=False)
    # Produced by domain.normalise.normalise_inn, never written by hand.
    inn_normalised: Mapped[str] = mapped_column(Text, nullable=False)
    strength_value: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    strength_unit: Mapped[str | None] = mapped_column(Text, nullable=True)
    dosage_form: Mapped[str | None] = mapped_column(Text, nullable=True)
    route: Mapped[str | None] = mapped_column(Text, nullable=True)
    atc_code: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Brand names, abbreviations and plausible misspellings; the fuzzy tier
    # searches these alongside inn_normalised.
    synonyms: Mapped[list[str]] = mapped_column(
        ARRAY(Text), nullable=False, server_default=_EMPTY_TEXT_ARRAY, default=list
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        # Trigram GIN, for `inn_normalised % :query` in cascade tier 2. pg_trgm
        # is installed by the 0001_baseline migration; do not re-enable it here.
        Index(
            "ix_catalogue_product_inn_normalised_trgm",
            "inn_normalised",
            postgresql_using="gin",
            postgresql_ops={"inn_normalised": "gin_trgm_ops"},
        ),
        Index("ix_catalogue_product_synonyms_gin", "synonyms", postgresql_using="gin"),
        Index("ix_catalogue_product_inn_normalised", "inn_normalised"),
    )

    def __repr__(self) -> str:
        return f"<CatalogueProduct {self.inn!r} {self.strength_value}{self.strength_unit or ''}>"


class Supplier(Base):
    """A supplier and, for the simulation only, the persona that answers as them.

    ``persona`` and ``persona_seed`` are simulation metadata living on a
    production-shaped table (spec §3.2). They are here rather than in a side
    table because a run must be reproducible from the seeded database alone: the
    seed is what makes "supplier 7 went silent for 60 hours" replayable.
    """

    __tablename__ = "supplier"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    name: Mapped[str] = mapped_column(Text, nullable=False)
    email: Mapped[str] = mapped_column(Text, nullable=False)
    country: Mapped[str | None] = mapped_column(Text, nullable=True)
    is_approved: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false"), default=False
    )
    # A date, not a timestamp: approval lapses on a calendar day. The
    # SUPPLIER_NOT_APPROVED rule (spec §8.1) compares it against the *virtual*
    # clock's date, so a demo can fast-forward a supplier out of approval.
    approved_until: Mapped[date | None] = mapped_column(Date, nullable=True)
    persona: Mapped[str] = mapped_column(Text, nullable=False)
    persona_seed: Mapped[int] = mapped_column(Integer, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    quotes: Mapped[list[Quote]] = relationship(back_populates="supplier")

    __table_args__ = (
        CheckConstraint(
            f"persona IN ({sql_value_list(PersonaName)})",
            name="persona_allowed",
        ),
    )

    def __repr__(self) -> str:
        return f"<Supplier {self.name!r} persona={self.persona}>"


class Quote(Base):
    """A supplier quotation as received, plus its lifecycle status (spec §3.3).

    **Status is not an attribute you assign.** The column is mapped privately as
    ``_status`` and exposed through a read-only :attr:`status` property, because
    spec §3.4 requires that no status change happens without a ``quote_event``
    row. Prompt 10's ``QuoteRepository.transition()`` is the only intended
    writer: it validates the edge against
    :data:`titrate.domain.enums.ALLOWED_TRANSITIONS` and writes the event in the
    same transaction. Anything else that sets ``_status`` is a bug, and the
    underscore is there to make that bug visible in review.
    """

    __tablename__ = "quote"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    supplier_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("supplier.id", ondelete="RESTRICT"), nullable=False
    )
    source_type: Mapped[str] = mapped_column(Text, nullable=False)
    source_uri: Mapped[str] = mapped_column(Text, nullable=False)
    # Unbounded Text: the raw document is the evidence the review UI highlights
    # spans against (spec §9.2), so it is never truncated to fit a column.
    raw_text: Mapped[str] = mapped_column(Text, nullable=False)
    # VIRTUAL clock (spec §6) — the instant the *simulated* world says this quote
    # arrived, and what every budget and deadline is measured from. It has no
    # server default on purpose: wiring this to now() would silently couple the
    # business timeline to wall time and make the `silent` persona untestable.
    # Callers pass clock.now() from the injected Clock. Wall time lives in
    # created_at, and only there.
    received_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    _status: Mapped[str] = mapped_column(
        "status",
        Text,
        nullable=False,
        default=QuoteStatus.RECEIVED.value,
        server_default=QuoteStatus.RECEIVED.value,
    )
    # spec §4.3 rule 2 reads this and nothing else to decide whether a quote is
    # escalated with reason EXTRACTION_FAILED. It means exactly "both the first
    # extraction and its one repair produced output that would not validate" —
    # never "something went wrong", which is why it is written only by
    # ``enrichment.pipeline`` and defaults to false rather than being nullable.
    extraction_failed_after_repair: Mapped[bool] = mapped_column(
        Boolean, nullable=False, server_default=text("false"), default=False
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    supplier: Mapped[Supplier] = relationship(back_populates="quotes")
    lines: Mapped[list[QuoteLine]] = relationship(
        back_populates="quote",
        cascade="all, delete-orphan",
        order_by="QuoteLine.line_no",
    )

    __table_args__ = (
        CheckConstraint(
            f"status IN ({sql_value_list(QuoteStatus)})",
            name="status_allowed",
        ),
        CheckConstraint(
            f"source_type IN ({sql_value_list(SourceType)})",
            name="source_type_allowed",
        ),
        # The scheduler sweeps by status; every review and metrics view filters
        # by it too.
        Index("ix_quote_status", "status"),
        Index("ix_quote_supplier_id", "supplier_id"),
    )

    @property
    def status(self) -> QuoteStatus:
        """The current lifecycle status. Read-only by design — see the class docstring."""
        return QuoteStatus(self._status)

    def __repr__(self) -> str:
        return f"<Quote {self.id} {self._status}>"


class QuoteLine(Base):
    """One line item of a quote, with its extraction and its resolution.

    Every extracted column is nullable. That is the whole point: the set of
    ``NULL`` required fields *is* the outstanding-field set the agent chases for
    (spec §3.5, §4.6). Do not add ``NOT NULL`` or a default to any of them.
    """

    __tablename__ = "quote_line"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    line_no: Mapped[int] = mapped_column(Integer, nullable=False)

    # --- extracted values, all nullable: absence is meaningful -------------
    product_text: Mapped[str | None] = mapped_column(Text, nullable=True)
    inn: Mapped[str | None] = mapped_column(Text, nullable=True)
    strength_value: Mapped[Decimal | None] = mapped_column(Numeric, nullable=True)
    strength_unit: Mapped[str | None] = mapped_column(Text, nullable=True)
    dosage_form: Mapped[str | None] = mapped_column(Text, nullable=True)
    pack_size: Mapped[int | None] = mapped_column(Integer, nullable=True)
    quantity: Mapped[int | None] = mapped_column(Integer, nullable=True)
    # numeric(14,4): money is Decimal everywhere (AGENT_CONTRACT §8). Four
    # decimal places because unit prices on high-volume generics are quoted in
    # fractions of a cent, and rounding them at storage would make the
    # PRICE_OUTSIDE_BAND rule fire on rounding error.
    unit_price: Mapped[Decimal | None] = mapped_column(Numeric(14, 4), nullable=True)
    currency: Mapped[str | None] = mapped_column(CHAR(3), nullable=True)
    incoterm: Mapped[str | None] = mapped_column(Text, nullable=True)
    lead_time_days: Mapped[int | None] = mapped_column(Integer, nullable=True)
    shelf_life_months: Mapped[int | None] = mapped_column(Integer, nullable=True)

    # --- resolution --------------------------------------------------------
    matched_product_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("catalogue_product.id", ondelete="RESTRICT"), nullable=True
    )
    match_tier: Mapped[str | None] = mapped_column(Text, nullable=True)
    confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3), nullable=True)
    # Per-field provenance scores, {field_name: score} (spec §7.3). JSONB rather
    # than a column per field so a new extracted field does not need a migration
    # in order to be scored.
    field_confidence: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)

    quote: Mapped[Quote] = relationship(back_populates="lines")
    matched_product: Mapped[CatalogueProduct | None] = relationship()

    __table_args__ = (
        UniqueConstraint("quote_id", "line_no", name="uq_quote_line_quote_id_line_no"),
        CheckConstraint(
            f"match_tier IS NULL OR match_tier IN ({sql_value_list(MatchTier)})",
            name="match_tier_allowed",
        ),
        Index("ix_quote_line_quote_id", "quote_id"),
    )

    def __repr__(self) -> str:
        return f"<QuoteLine {self.line_no} of {self.quote_id} {self.product_text!r}>"

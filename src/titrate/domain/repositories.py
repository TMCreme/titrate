"""Persistence for the spec §3 tables, and the guard on spec §3.4.

Two rules shape everything in this module.

**Every method takes an explicit session, and no method opens or commits one.**
The caller owns the transaction, because the caller is the only one who knows
what else belongs in it — a status change and the event that explains it are one
atomic fact, and so are an extraction's twelve line updates. Repositories
``flush()`` where they need a server-generated id and never further. A method
that committed would decide the boundary on the caller's behalf and quietly make
:meth:`QuoteRepository.transition` non-atomic against its own event row.

**Status changes go through :meth:`QuoteRepository.transition` or they do not
happen.** ``Quote.status`` is a read-only property over a private ``_status``
column (see :class:`titrate.domain.models.Quote`), so assignment raises; this
module holds the only write to it in the codebase. ``transition`` validates the
edge against :data:`titrate.domain.enums.ALLOWED_TRANSITIONS` and writes the
``quote_event`` row in the same flush, which is what turns spec §3.4's "status is
never mutated without an event" from a convention into a property of the system.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session, selectinload

from titrate.domain.enums import QuoteStatus, SourceType, can_transition
from titrate.domain.errors import (
    CatalogueProductNotFound,
    DuplicateLineNumber,
    InvalidTransition,
    QuoteLineNotFound,
    QuoteNotFound,
    SupplierNotFound,
    UnknownField,
)
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.schemas import ExtractedLine
from titrate.infra.clock import Clock

__all__ = [
    "EXTRACTED_LINE_COLUMNS",
    "UPDATABLE_LINE_FIELDS",
    "CatalogueRepository",
    "NewQuote",
    "QuoteRepository",
    "SupplierRepository",
]

# The fields an ExtractedLine and a quote_line row have in common. Derived from
# the schema rather than listed, so a field added to seam I3 that is not
# persisted shows up as a failing test rather than as data silently dropped here.
EXTRACTED_LINE_COLUMNS: frozenset[str] = ExtractedLine.extracted_field_names() & frozenset(
    inspect(QuoteLine).columns.keys()
)

# ``id`` and ``quote_id`` identify the row; ``line_no`` is its provenance handle
# into the source document (spec §9.2 highlights spans against it), so renumbering
# a line after extraction would invalidate every span already recorded.
_IMMUTABLE_LINE_FIELDS: frozenset[str] = frozenset({"id", "quote_id", "line_no"})

UPDATABLE_LINE_FIELDS: frozenset[str] = (
    frozenset(inspect(QuoteLine).columns.keys()) - _IMMUTABLE_LINE_FIELDS
)


@dataclass(frozen=True, slots=True)
class NewQuote:
    """The arguments for creating a quote — deliberately without a status.

    A quote is born ``RECEIVED``. Letting a caller name the starting status would
    reintroduce exactly the hole :meth:`QuoteRepository.transition` closes: any
    other state would be reached without an event.
    """

    supplier_id: UUID
    source_type: SourceType | str
    source_uri: str
    raw_text: str
    # Virtual-clock time (spec §6). ``None`` means "now" on the repository's
    # injected clock, which is the only correct default: wall time here would
    # decouple the business timeline from the simulation.
    received_at: datetime | None = None


def _require_aware(when: datetime, *, label: str) -> datetime:
    if when.tzinfo is None or when.tzinfo.utcoffset(when) is None:
        raise ValueError(f"{label} must be timezone-aware; got naive {when!r}")
    return when


def _jsonable(value: Any) -> Any:  # noqa: ANN401 - payloads are genuinely open
    """Coerce a payload into something ``JSONB`` accepts, without losing precision.

    ``Decimal`` becomes a string, not a float: an event explaining a price change
    that rounded the price in the telling would be worse than no event.
    """
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(item) for item in value]
    if isinstance(value, Decimal | UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


class QuoteRepository:
    """Reads and writes for ``quote``, ``quote_line`` and their status events.

    Holds a :class:`~titrate.infra.clock.Clock` because two columns are on the
    virtual timeline — ``quote.received_at`` and ``quote_event.created_at_virtual``
    — and neither may be filled from wall time (spec §6, AGENT_CONTRACT §2 I1).
    """

    __slots__ = ("_clock",)

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    # -- quote ------------------------------------------------------------

    def create(self, session: Session, quote_data: NewQuote | Mapping[str, Any]) -> Quote:
        """Insert a quote in ``RECEIVED``, flushing so its id is available."""
        data = quote_data if isinstance(quote_data, NewQuote) else NewQuote(**dict(quote_data))
        received_at = (
            self._clock.now()
            if data.received_at is None
            else _require_aware(data.received_at, label="received_at")
        )
        quote = Quote(
            supplier_id=data.supplier_id,
            source_type=SourceType(data.source_type).value,
            source_uri=data.source_uri,
            raw_text=data.raw_text,
            received_at=received_at,
        )
        session.add(quote)
        session.flush()
        return quote

    def get(self, session: Session, quote_id: UUID) -> Quote | None:
        return session.get(Quote, quote_id)

    def require(self, session: Session, quote_id: UUID) -> Quote:
        """:meth:`get`, but a miss is an error rather than a ``None`` to check."""
        quote = self.get(session, quote_id)
        if quote is None:
            raise QuoteNotFound(quote_id)
        return quote

    def get_with_lines(self, session: Session, quote_id: UUID) -> Quote | None:
        """The quote with its lines eagerly loaded, in ``line_no`` order.

        ``selectinload`` rather than ``joinedload``: a quote's ``raw_text`` is an
        unbounded document and a join would repeat it once per line across the
        wire.
        """
        stmt = select(Quote).where(Quote.id == quote_id).options(selectinload(Quote.lines)).limit(1)
        return session.execute(stmt).scalar_one_or_none()

    def list_by_status(
        self, session: Session, status: QuoteStatus | str, limit: int | None = None
    ) -> list[Quote]:
        """Quotes in ``status``, oldest arrival first.

        Ordered by ``received_at`` — the *virtual* arrival — because that is the
        order the scheduler must work them in; ordering by ``created_at`` would
        make a fast-forwarded demo process its backlog in wall-clock order.
        The filter reads ``Quote._status`` directly: ``Quote.status`` is a Python
        property and has no SQL expression. Reading it is not mutating it.
        """
        if limit is not None and limit <= 0:
            raise ValueError(f"limit must be positive, got {limit}")
        stmt = (
            select(Quote)
            .where(Quote._status == QuoteStatus(status).value)
            .order_by(Quote.received_at, Quote.id)
        )
        if limit is not None:
            stmt = stmt.limit(limit)
        return list(session.execute(stmt).scalars())

    # -- lines ------------------------------------------------------------

    def add_lines(
        self, session: Session, quote_id: UUID, lines: Sequence[ExtractedLine]
    ) -> list[QuoteLine]:
        """Persist extracted lines against a quote.

        A line that carries its own ``line_no`` keeps it — that number is the
        handle back into the source document. A line without one is given the
        lowest number not already taken, so re-extracting a reply appends rather
        than colliding.

        Nothing here touches status: turning "lines exist" into ``EXTRACTED`` is
        a decision, and decisions go through :meth:`transition`.
        """
        self.require(session, quote_id)
        taken = {
            line_no
            for line_no in session.execute(
                select(QuoteLine.line_no).where(QuoteLine.quote_id == quote_id)
            ).scalars()
        }
        next_free = 1
        created: list[QuoteLine] = []
        for line in lines:
            if line.line_no is None:
                while next_free in taken:
                    next_free += 1
                line_no = next_free
            else:
                line_no = line.line_no
            if line_no in taken:
                raise DuplicateLineNumber(quote_id, line_no)
            taken.add(line_no)
            # source_spans are deliberately not persisted on the row: quote_line
            # (spec §3.3) has no column for them. They travel with the
            # QuoteDocument and land in the extraction event's payload.
            values = {name: getattr(line, name) for name in EXTRACTED_LINE_COLUMNS}
            row = QuoteLine(quote_id=quote_id, line_no=line_no, **values)
            session.add(row)
            created.append(row)
        session.flush()
        return created

    def get_line(self, session: Session, line_id: UUID) -> QuoteLine | None:
        return session.get(QuoteLine, line_id)

    def update_line(self, session: Session, line_id: UUID, **fields: Any) -> QuoteLine:  # noqa: ANN401
        """Set named columns on one line.

        An unrecognised name raises :class:`~titrate.domain.errors.UnknownField`
        rather than being ignored, because the merge layer (spec §7) writes here
        field by field and a typo that silently did nothing would look exactly
        like a supplier who never answered.
        """
        line = self.get_line(session, line_id)
        if line is None:
            raise QuoteLineNotFound(line_id)
        for name in fields:
            if name not in UPDATABLE_LINE_FIELDS:
                raise UnknownField(name, entity="quote_line", allowed=UPDATABLE_LINE_FIELDS)
        for name, value in fields.items():
            setattr(line, name, value)
        session.flush()
        return line

    # -- the guard --------------------------------------------------------

    def transition(
        self,
        session: Session,
        quote_id: UUID,
        to: QuoteStatus | str,
        *,
        reason: str,
        payload: Mapping[str, Any] | None = None,
    ) -> Quote:
        """Move a quote along one edge of the spec §3.4 graph, with its event.

        The only writer of ``quote._status`` in the codebase. Both writes go into
        the same flush and therefore the same transaction: if the caller's
        transaction rolls back, the status change and its event disappear
        together, and there is no ordering in which one survives without the
        other.

        Raises :class:`~titrate.domain.errors.InvalidTransition` — naming both
        states — before writing anything, so a rejected transition leaves the
        session clean enough to keep using.
        """
        target = QuoteStatus(to)
        quote = self.require(session, quote_id)
        current = quote.status
        if not can_transition(current, target):
            raise InvalidTransition(quote_id, current, target)

        quote._status = target.value
        # Flushed here, before the event object even exists. Left to one flush,
        # SQLAlchemy's unit of work emits the child INSERT before the parent
        # UPDATE, so a failing event write would abort before the status change
        # ever reached PostgreSQL — atomic, but for a reason no test could
        # observe. Writing the status first makes the guarantee the visible one:
        # the database has accepted the new status, and if the event write then
        # fails, the accepted status goes with it. Same transaction either way;
        # this ordering is what makes that checkable rather than asserted.
        session.flush()
        session.add(
            QuoteEvent(
                quote_id=quote.id,
                event_type=QuoteEventType.STATE_CHANGE.value,
                # Fixed shape. The caller's own data is nested under "detail" so
                # that no call site can shadow the four keys every reader of the
                # trace relies on.
                payload={
                    "from": current.value,
                    "to": target.value,
                    "reason": reason,
                    "detail": _jsonable(dict(payload or {})),
                },
                created_at_virtual=self._clock.now(),
            )
        )
        session.flush()
        return quote

    def events(self, session: Session, quote_id: UUID) -> list[QuoteEvent]:
        """The quote's trace, oldest first. Read-only: these rows are append-only."""
        stmt = (
            select(QuoteEvent)
            .where(QuoteEvent.quote_id == quote_id)
            .order_by(QuoteEvent.created_at_real, QuoteEvent.created_at_virtual)
        )
        return list(session.execute(stmt).scalars())


class SupplierRepository:
    """Reads for ``supplier``. Suppliers are seeded, not created by the agent."""

    __slots__ = ()

    def get(self, session: Session, supplier_id: UUID) -> Supplier | None:
        return session.get(Supplier, supplier_id)

    def require(self, session: Session, supplier_id: UUID) -> Supplier:
        supplier = self.get(session, supplier_id)
        if supplier is None:
            raise SupplierNotFound(supplier_id)
        return supplier

    def get_by_email(self, session: Session, email: str) -> Supplier | None:
        """Inbound mail identifies a supplier by address, not by id.

        Matched case-insensitively on the local part as well as the domain: the
        local part is technically case-sensitive per RFC 5321, but no real mail
        system treats it that way and a quote from ``Quotes@`` is not from a
        different supplier than one from ``quotes@``.
        """
        stmt = select(Supplier).where(Supplier.email.ilike(email.strip())).limit(1)
        return session.execute(stmt).scalars().first()

    def list_all(self, session: Session, *, limit: int | None = None) -> list[Supplier]:
        stmt = select(Supplier).order_by(Supplier.name, Supplier.id)
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"limit must be positive, got {limit}")
            stmt = stmt.limit(limit)
        return list(session.execute(stmt).scalars())


class CatalogueRepository:
    """Reads for ``catalogue_product``, serving the matching cascade (spec §7.2)."""

    __slots__ = ()

    def get(self, session: Session, product_id: UUID) -> CatalogueProduct | None:
        return session.get(CatalogueProduct, product_id)

    def require(self, session: Session, product_id: UUID) -> CatalogueProduct:
        product = self.get(session, product_id)
        if product is None:
            raise CatalogueProductNotFound(product_id)
        return product

    def find_by_inn_normalised(
        self, session: Session, inn_normalised: str, *, limit: int | None = None
    ) -> list[CatalogueProduct]:
        """Cascade tier 1: exact equality on the normalised INN.

        Equality, not similarity — tier 2's trigram search is a separate query on
        a separate index. Several rows can come back for one INN because the WHO
        list carries a product per formulation, and narrowing by strength and
        dosage form is the caller's job.
        """
        stmt = (
            select(CatalogueProduct)
            .where(CatalogueProduct.inn_normalised == inn_normalised)
            .order_by(CatalogueProduct.inn, CatalogueProduct.id)
        )
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"limit must be positive, got {limit}")
            stmt = stmt.limit(limit)
        return list(session.execute(stmt).scalars())

    def list_all(self, session: Session, *, limit: int | None = None) -> list[CatalogueProduct]:
        """The whole catalogue, in a stable order.

        Used to fit the hashing vectoriser at warm-up (AGENT_CONTRACT §4), where
        the order must be identical run to run or the vector space moves.
        """
        stmt = select(CatalogueProduct).order_by(CatalogueProduct.inn, CatalogueProduct.id)
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"limit must be positive, got {limit}")
            stmt = stmt.limit(limit)
        return list(session.execute(stmt).scalars())

    def count(self, session: Session) -> int:
        return int(session.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one())

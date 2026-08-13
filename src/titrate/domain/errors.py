"""Domain-layer exceptions.

Every error here describes a violated *domain* rule, never a transport or
database failure: an `IntegrityError` from psycopg means the schema said no, and
translating it into one of these would claim knowledge of a cause we do not have.
The repositories raise these before touching the database, so a caller catching
:class:`InvalidTransition` knows nothing was written.

They live in their own module rather than in ``repositories.py`` because
``decision/`` and ``presentation/`` need to catch them without importing anything
that holds a session.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from uuid import UUID

from titrate.domain.enums import ALLOWED_TRANSITIONS, QuoteStatus

if TYPE_CHECKING:
    from collections.abc import Iterable

__all__ = [
    "CatalogueProductNotFound",
    "DomainError",
    "DuplicateLineNumber",
    "EntityNotFound",
    "InvalidTransition",
    "QuoteLineNotFound",
    "QuoteNotFound",
    "SupplierNotFound",
    "UnknownField",
]


class DomainError(Exception):
    """Base class for every domain rule violation. Catchable as one thing."""


class EntityNotFound(DomainError):  # noqa: N818 - it is a DomainError; the suffix is on the base
    """A row that a caller named by primary key does not exist.

    Distinct from a repository ``get`` returning ``None``: ``get`` is a lookup
    that may legitimately miss, this is a caller asserting the row is there.
    """

    entity: str = "entity"

    def __init__(self, entity_id: UUID) -> None:
        self.entity_id = entity_id
        super().__init__(f"no {self.entity} with id {entity_id}")


class QuoteNotFound(EntityNotFound):
    entity = "quote"


class QuoteLineNotFound(EntityNotFound):
    entity = "quote_line"


class SupplierNotFound(EntityNotFound):
    entity = "supplier"


class CatalogueProductNotFound(EntityNotFound):
    entity = "catalogue_product"


class InvalidTransition(DomainError):  # noqa: N818 - named by plan.md Prompt 10; it is a DomainError
    """An attempt to move a quote along an edge spec §3.4 does not draw.

    The message names **both** states, because the useful question when this
    fires in a log is never "which quote" — it is "what did the caller think the
    quote's status was". The legal successors are listed for the same reason.
    """

    def __init__(
        self,
        quote_id: UUID,
        from_status: QuoteStatus,
        to_status: QuoteStatus,
        *,
        allowed: Iterable[QuoteStatus] | None = None,
    ) -> None:
        self.quote_id = quote_id
        self.from_status = from_status
        self.to_status = to_status
        self.allowed = frozenset(
            allowed if allowed is not None else ALLOWED_TRANSITIONS.get(from_status, frozenset())
        )
        legal = ", ".join(sorted(status.value for status in self.allowed)) or "nothing (terminal)"
        super().__init__(
            f"illegal quote status transition {from_status.value} -> {to_status.value} "
            f"for quote {quote_id}; from {from_status.value} the only legal targets are {legal}"
        )


class DuplicateLineNumber(DomainError):  # noqa: N818 - it is a DomainError
    """Two lines claiming one ``line_no`` on the same quote.

    Raised before the insert rather than left to ``uq_quote_line_quote_id_line_no``:
    an ``IntegrityError`` poisons the surrounding transaction, so a caller that
    wanted to catch this and renumber would have nothing left to write into.
    """

    def __init__(self, quote_id: UUID, line_no: int) -> None:
        self.quote_id = quote_id
        self.line_no = line_no
        super().__init__(f"quote {quote_id} already has a line numbered {line_no}")


class UnknownField(DomainError):  # noqa: N818 - it is a DomainError
    """A field name a repository update does not accept.

    Raised rather than ignored: silently dropping a misspelled keyword would
    report success for a write that never happened.
    """

    def __init__(self, name: str, *, entity: str, allowed: Iterable[str]) -> None:
        self.name = name
        self.entity = entity
        self.allowed = frozenset(allowed)
        super().__init__(
            f"{entity} has no updatable field {name!r}; updatable fields are {sorted(self.allowed)}"
        )

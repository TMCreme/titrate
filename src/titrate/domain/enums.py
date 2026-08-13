"""Domain vocabularies persisted as text, plus the quote state graph.

Three reasons every one of these is a ``StrEnum`` stored in a ``text`` column
with a ``CHECK`` constraint rather than a PostgreSQL ``ENUM`` type:

1.  Adding a member to a native ``ENUM`` is a migration that cannot run inside a
    transaction on older servers; adding one here rewrites a check constraint.
2.  A value read back from the database is a plain ``str``, so a row written by
    an older deploy with a since-removed member still loads instead of raising
    during row construction — which matters for an append-only trace store.
3.  ``StrEnum`` members *are* strings, so they can be handed straight to
    SQLAlchemy, to JSONB payloads and to Jinja without a conversion step.

``ALLOWED_TRANSITIONS`` is the machine-readable form of spec §3.4. It lives here,
in a module with no imports beyond stdlib, because the Prompt 10 repository guard
consumes it and the guard must not be able to drift from the diagram.
"""

from __future__ import annotations

from collections.abc import Mapping
from enum import StrEnum

__all__ = [
    "ALLOWED_TRANSITIONS",
    "TERMINAL_STATUSES",
    "MatchTier",
    "PersonaName",
    "QuoteStatus",
    "SourceType",
    "can_transition",
    "is_terminal",
    "sql_value_list",
]


class QuoteStatus(StrEnum):
    """The lifecycle of a quote (spec §3.4).

    Status is never mutated without a ``quote_event`` row. The ORM enforces that
    by mapping the column privately; see :class:`titrate.domain.models.Quote`.
    """

    RECEIVED = "RECEIVED"
    EXTRACTED = "EXTRACTED"
    ASSESSED = "ASSESSED"
    ACTIONABLE = "ACTIONABLE"
    AWAITING_SUPPLIER = "AWAITING_SUPPLIER"
    IN_REVIEW = "IN_REVIEW"
    ACCEPTED = "ACCEPTED"
    REJECTED = "REJECTED"
    ABANDONED = "ABANDONED"


class PersonaName(StrEnum):
    """The seven adversarial supplier personas (spec §5.2).

    Each one targets a specific agent behaviour, so the set is closed by design:
    a persona that tests nothing new is a persona that should not exist.
    """

    COOPERATIVE = "cooperative"
    PARTIAL = "partial"
    SILENT = "silent"
    EVASIVE_ON_PRICE = "evasive_on_price"
    MISUNDERSTANDS = "misunderstands"
    CONTRADICTORY = "contradictory"
    VERBOSE = "verbose"


class MatchTier(StrEnum):
    """Which tier of the matching cascade produced a line's product match.

    Mirrors seam I4 (AGENT_CONTRACT §2) exactly. The canonical declaration for
    the enrichment layer is ``enrichment/matching/types.py``; this copy exists
    because ``domain/`` is layer 2 and may not import layer 3. The two must stay
    identical — ``MatchTier`` is a persisted vocabulary, so a divergence would
    write rows the check constraint rejects.
    """

    EXACT = "exact"
    FUZZY = "fuzzy"
    EMBEDDING = "embedding"
    LLM = "llm"
    NONE = "none"


class SourceType(StrEnum):
    """How a quote document arrived (spec §3.3). OCR and spreadsheets are §1.4 out of scope."""

    PDF = "pdf"
    EMAIL = "email"


# Spec §3.4, read edge by edge:
#
#   RECEIVED → EXTRACTED → ASSESSED → { ACTIONABLE | AWAITING_SUPPLIER | IN_REVIEW }
#                                          ↓              ↓              ↓
#                                       ACCEPTED      (loop, §4)    { ACCEPTED | REJECTED }
#                                                         ↓
#                                                    ABANDONED
#
# Three edges are not drawn in that diagram but are required by the prose, and
# each is annotated below with the section that demands it. Nothing else was
# added: an edge that no section asks for is an edge the policy function can
# never legally take.
ALLOWED_TRANSITIONS: Mapping[QuoteStatus, frozenset[QuoteStatus]] = {
    # IN_REVIEW: extraction that fails even after the repair pass escalates
    # without ever producing a document (§4.3 rule 2, EXTRACTION_FAILED).
    QuoteStatus.RECEIVED: frozenset({QuoteStatus.EXTRACTED, QuoteStatus.IN_REVIEW}),
    QuoteStatus.EXTRACTED: frozenset({QuoteStatus.ASSESSED}),
    QuoteStatus.ASSESSED: frozenset(
        {QuoteStatus.ACTIONABLE, QuoteStatus.AWAITING_SUPPLIER, QuoteStatus.IN_REVIEW}
    ),
    QuoteStatus.ACTIONABLE: frozenset({QuoteStatus.ACCEPTED}),
    # The "(loop, §4)" box. A reply is re-extracted and merged (§4.6), so the
    # quote re-enters at EXTRACTED and is re-assessed from there; silence or an
    # exhausted budget ends the loop at IN_REVIEW or ABANDONED (§4.4).
    QuoteStatus.AWAITING_SUPPLIER: frozenset(
        {QuoteStatus.EXTRACTED, QuoteStatus.IN_REVIEW, QuoteStatus.ABANDONED}
    ),
    # ASSESSED: a reviewer correction recomputes completeness and hands the
    # quote back to the agent loop rather than resolving it by hand (§9.3).
    QuoteStatus.IN_REVIEW: frozenset(
        {QuoteStatus.ACCEPTED, QuoteStatus.REJECTED, QuoteStatus.ASSESSED}
    ),
    QuoteStatus.ACCEPTED: frozenset(),
    QuoteStatus.REJECTED: frozenset(),
    QuoteStatus.ABANDONED: frozenset(),
}

TERMINAL_STATUSES: frozenset[QuoteStatus] = frozenset(
    status for status, successors in ALLOWED_TRANSITIONS.items() if not successors
)


def can_transition(current: QuoteStatus, target: QuoteStatus) -> bool:
    """Whether ``current -> target`` is a legal edge of the spec §3.4 graph.

    Self-transitions are illegal: re-entering a status is a state change and must
    produce its own event, so it goes back through the graph rather than looping
    silently in place.
    """
    return target in ALLOWED_TRANSITIONS.get(current, frozenset())


def is_terminal(status: QuoteStatus) -> bool:
    """Whether ``status`` has no outgoing edges and therefore ends the run."""
    return status in TERMINAL_STATUSES


def sql_value_list(members: type[StrEnum]) -> str:
    """Render an enum's values as a SQL ``IN`` list, e.g. ``'pdf', 'email'``.

    Used to build the check constraints in ``models.py`` from the enums
    themselves, so adding a member cannot leave the constraint behind.
    """
    return ", ".join(f"'{member.value}'" for member in members)

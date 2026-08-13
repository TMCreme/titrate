"""The agent's core types — seams I5 (``AgentState``) and I6 (``Action``).

Everything here is constructible from primitives alone: a ``UUID``, two ints, a
tz-aware ``datetime``, a mapping of line numbers to field names, and a
``RiskReport``. No ORM object, no session, no clock, no config. That is the
whole point — spec §4's policy is only *provable* if a test can state the exact
situation it means in one line, and ``tests/decision/test_state_isolation.py``
holds that property down.

``RiskReport``, ``RiskFinding`` and ``Severity`` are re-exported here so a test
that builds a state needs exactly one import.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from types import MappingProxyType
from typing import Any, TypeAlias
from uuid import UUID

from titrate.decision.risk.types import RiskFinding, RiskReport, Severity

__all__ = [
    "Abandon",
    "Accept",
    "Action",
    "AgentState",
    "Chase",
    "Escalate",
    "EscalationReason",
    "RiskFinding",
    "RiskReport",
    "Severity",
]

OutstandingFields: TypeAlias = Mapping[int, frozenset[str]]


def _freeze_outstanding(raw: OutstandingFields, *, label: str) -> OutstandingFields:
    """Normalise ``line_no -> field names`` into an immutable, meaningful mapping.

    Lines whose field set is empty are dropped: "line 2 is outstanding on nothing"
    is not a state the policy can reason about — an emptiness check on the mapping
    would report work remaining where there is none.
    """
    frozen: dict[int, frozenset[str]] = {}
    for line_no, fields in raw.items():
        if not isinstance(line_no, int) or isinstance(line_no, bool):
            raise TypeError(f"{label} keys are line numbers (int); got {line_no!r}")
        if isinstance(fields, str):
            raise TypeError(f"{label}[{line_no}] must be a set of field names, not a bare string")
        names = frozenset(fields)
        if any(not isinstance(name, str) or not name for name in names):
            raise ValueError(f"{label}[{line_no}] contains an empty or non-string field name")
        if names:
            frozen[line_no] = names
    return MappingProxyType(frozen)


# --------------------------------------------------------------------- I5: AgentState


@dataclass(frozen=True, slots=True)
class AgentState:
    """Everything ``select_action`` is allowed to know, and nothing else.

    Deliberately flat and primitive. Anything that would require a database read
    is resolved by the state builder (L5) before the policy ever runs, so the
    policy stays a pure function of this record.
    """

    quote_id: UUID
    round_no: int
    rounds_budget: int
    deadline_virtual: datetime
    outstanding_fields: OutstandingFields
    risk_findings: RiskReport
    extraction_failed_after_repair: bool
    consecutive_no_progress: int
    all_lines_confident: bool

    def __post_init__(self) -> None:
        if not isinstance(self.quote_id, UUID):
            raise TypeError(f"quote_id must be a UUID; got {self.quote_id!r}")
        if self.round_no < 0:
            raise ValueError(f"round_no must be >= 0; got {self.round_no}")
        if self.rounds_budget < 0:
            raise ValueError(f"rounds_budget must be >= 0; got {self.rounds_budget}")
        if self.consecutive_no_progress < 0:
            raise ValueError(
                f"consecutive_no_progress must be >= 0; got {self.consecutive_no_progress}"
            )
        # Naive deadlines are the classic way a time-budget rule silently stops
        # firing; the comparison against a tz-aware `now` would raise instead.
        if self.deadline_virtual.tzinfo is None or (
            self.deadline_virtual.tzinfo.utcoffset(self.deadline_virtual) is None
        ):
            raise ValueError(
                f"deadline_virtual must be timezone-aware; got naive {self.deadline_virtual!r}"
            )
        if not isinstance(self.risk_findings, RiskReport):
            raise TypeError(f"risk_findings must be a RiskReport; got {self.risk_findings!r}")
        object.__setattr__(
            self,
            "outstanding_fields",
            _freeze_outstanding(self.outstanding_fields, label="outstanding_fields"),
        )


# ------------------------------------------------------------------------ I6: Action


class EscalationReason(StrEnum):
    """Exactly the ten reasons of AGENT_CONTRACT §2 I6 — no more, no fewer.

    ``DRAFT_GUARD_FAILED`` and ``DRAFT_REJECTED`` are absent from spec §4 but
    required by the drafting guard (spec §4.5); they are part of the frozen seam.
    A test asserts the membership so a later agent cannot quietly drop one.
    """

    RISK_BLOCKING = "risk_blocking"
    RISK_ADVISORY = "risk_advisory"
    EXTRACTION_FAILED = "extraction_failed"
    ROUND_BUDGET_EXHAUSTED = "round_budget_exhausted"
    TIME_BUDGET_EXHAUSTED = "time_budget_exhausted"
    SUPPLIER_UNRESPONSIVE = "supplier_unresponsive"
    CONTRADICTORY_VALUE = "contradictory_value"
    LOW_CONFIDENCE = "low_confidence"
    DRAFT_GUARD_FAILED = "draft_guard_failed"
    DRAFT_REJECTED = "draft_rejected"


@dataclass(frozen=True, slots=True)
class Accept:
    """Write the quote through. Reached only from a complete, confident, clean state."""


@dataclass(frozen=True, slots=True)
class Chase:
    """Ask the supplier for the named fields, per line."""

    fields: OutstandingFields

    def __post_init__(self) -> None:
        frozen = _freeze_outstanding(self.fields, label="Chase.fields")
        if not frozen:
            raise ValueError("Chase must name at least one outstanding field")
        object.__setattr__(self, "fields", frozen)


@dataclass(frozen=True, slots=True)
class Escalate:
    """Hand to a human, with the reason code the review UI renders."""

    reason: EscalationReason
    detail: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.reason, EscalationReason):
            raise TypeError(f"Escalate.reason must be an EscalationReason; got {self.reason!r}")
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))


@dataclass(frozen=True, slots=True)
class Abandon:
    """Stop working the quote entirely."""

    reason: str

    def __post_init__(self) -> None:
        if not self.reason.strip():
            raise ValueError("Abandon requires a non-empty reason")


# Sealed: these four and nothing else. `typing.get_args(Action)` is what the test
# asserts against, so adding a fifth member without updating the policy's match
# statements fails both mypy's exhaustiveness check and the seam test.
Action: TypeAlias = Accept | Chase | Escalate | Abandon

"""Hand-built objects for the pure decision tests (AGENT_CONTRACT §7).

No fixtures, no mocks, no database — every helper here is a plain call into
``titrate.decision``. The defaults describe an ordinary mid-thread quote whose
only problem is a missing unit price, i.e. the state whose policy outcome is
``Chase``. Each policy test then names the *one* thing that differs::

    select_action(make_state(extraction_failed_after_repair=True), NOW)
"""

from __future__ import annotations

from dataclasses import fields as dataclass_fields
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from titrate.decision.agent_types import AgentState, RiskFinding, RiskReport, Severity

__all__ = [
    "DEFAULT_DEADLINE",
    "DEFAULT_QUOTE_ID",
    "make_finding",
    "make_report",
    "make_state",
]

DEFAULT_QUOTE_ID = UUID("00000000-0000-4000-8000-000000000001")
DEFAULT_LINE_ID = UUID("00000000-0000-4000-8000-0000000000a1")
# Virtual time: the tests that care about the deadline pass their own `now`.
DEFAULT_DEADLINE = datetime(2026, 1, 8, 9, 0, tzinfo=UTC)

_STATE_DEFAULTS: dict[str, Any] = {
    "quote_id": DEFAULT_QUOTE_ID,
    "round_no": 1,
    "rounds_budget": 4,
    "deadline_virtual": DEFAULT_DEADLINE,
    "outstanding_fields": {1: frozenset({"unit_price"})},
    "risk_findings": RiskReport(),
    "extraction_failed_after_repair": False,
    "consecutive_no_progress": 0,
    "all_lines_confident": True,
}

_FINDING_DEFAULTS: dict[str, Any] = {
    "rule_code": "PRICE_OUTSIDE_BAND",
    "severity": Severity.BLOCKING,
    "line_id": DEFAULT_LINE_ID,
    "observed_value": "USD 12.50",
    "expected_bound": "USD 2.10 - USD 8.40",
    "message": "unit price outside +/-2.5 sigma of the trailing mean",
}


def _merged(defaults: dict[str, Any], overrides: dict[str, Any], *, what: str) -> dict[str, Any]:
    unknown = set(overrides) - set(defaults)
    if unknown:
        raise TypeError(
            f"{what} has no field(s) {sorted(unknown)}; valid names are {sorted(defaults)}"
        )
    return {**defaults, **overrides}


def make_state(**overrides: Any) -> AgentState:
    """A valid ``AgentState``, with any field replaced by keyword."""
    return AgentState(**_merged(_STATE_DEFAULTS, overrides, what="AgentState"))


def make_finding(**overrides: Any) -> RiskFinding:
    """A valid, self-explaining ``RiskFinding``; blocking unless told otherwise."""
    return RiskFinding(**_merged(_FINDING_DEFAULTS, overrides, what="RiskFinding"))


def make_report(*findings: RiskFinding) -> RiskReport:
    """A report over the given findings; no arguments means a clean quote."""
    return RiskReport(findings)


def _assert_defaults_cover_every_field() -> None:
    """The factories must break loudly when a seam field is added, not silently drift."""
    for cls, defaults in ((AgentState, _STATE_DEFAULTS), (RiskFinding, _FINDING_DEFAULTS)):
        declared = {f.name for f in dataclass_fields(cls)}
        if declared != set(defaults):
            raise AssertionError(
                f"tests/factories.py is out of step with {cls.__name__}: "
                f"missing {sorted(declared - set(defaults))}, "
                f"stale {sorted(set(defaults) - declared)}"
            )


_assert_defaults_cover_every_field()

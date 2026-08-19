"""``AgentState`` and ``Action`` as JSON — the policy golden set's serialisation.

The 256-combination matrix in ``tests/decision/test_policy.py`` is the strongest
claim this project makes about its own core, and until now it existed only as a
pytest parametrisation. This module is what makes it *portable*: every state the
matrix builds is written to disk as primitives, and any process that can import
``titrate.decision`` — no pytest, no fixtures, no database — can read one back
and check the action it produces.

The codec is deliberately total and lossless in both directions. A round trip
that silently dropped ``consecutive_no_progress`` would produce a golden set that
agreed with the policy for the wrong reason, so
``tests/eval/test_golden.py::TestTheCodec`` asserts the round trip over every
committed case rather than over a handful of examples.

Seam I5's promise — "constructible from primitives alone" — is what makes this
possible at all, and this module is the thing that would fail loudly if a later
wave put an ORM object or a session inside ``AgentState``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any
from uuid import UUID

from titrate.decision.agent_types import (
    Abandon,
    Accept,
    Action,
    AgentState,
    Chase,
    Escalate,
    EscalationReason,
    RiskFinding,
    RiskReport,
    Severity,
)

__all__ = [
    "ACTION_KINDS",
    "UnknownActionError",
    "action_from_dict",
    "action_to_dict",
    "finding_from_dict",
    "finding_to_dict",
    "state_from_dict",
    "state_to_dict",
]

#: The four members of seam I6. Spelled out so an added fifth member fails here
#: — and in ``test_the_codec_covers_every_member_of_the_action_union`` — rather
#: than being written to a golden file as an unreadable blob.
ACTION_KINDS: tuple[str, ...] = ("accept", "chase", "escalate", "abandon")


class UnknownActionError(ValueError):
    """A serialised action whose ``kind`` is not one of :data:`ACTION_KINDS`."""


# ------------------------------------------------------------------ risk findings


def finding_to_dict(finding: RiskFinding) -> dict[str, Any]:
    return {
        "rule_code": finding.rule_code,
        "severity": finding.severity.value,
        "line_id": None if finding.line_id is None else str(finding.line_id),
        "observed_value": finding.observed_value,
        "expected_bound": finding.expected_bound,
        "message": finding.message,
    }


def finding_from_dict(payload: Mapping[str, Any]) -> RiskFinding:
    line_id = payload.get("line_id")
    return RiskFinding(
        rule_code=str(payload["rule_code"]),
        severity=Severity(payload["severity"]),
        line_id=None if line_id is None else UUID(str(line_id)),
        observed_value=str(payload["observed_value"]),
        expected_bound=str(payload["expected_bound"]),
        message=str(payload["message"]),
    )


# --------------------------------------------------------------------- AgentState


def state_to_dict(state: AgentState) -> dict[str, Any]:
    """``AgentState`` as JSON-safe primitives, keys in declaration order.

    ``outstanding_fields`` becomes ``{"<line_no>": [sorted field names]}``: JSON
    object keys are strings whether we like it or not, and the sort is what keeps
    a regenerated golden file byte-identical to the committed one when nothing
    has changed. A golden set that churns on set iteration order is a golden set
    whose diffs nobody reads.
    """
    return {
        "quote_id": str(state.quote_id),
        "round_no": state.round_no,
        "rounds_budget": state.rounds_budget,
        "deadline_virtual": state.deadline_virtual.isoformat(),
        "outstanding_fields": {
            str(line_no): sorted(fields)
            for line_no, fields in sorted(state.outstanding_fields.items())
        },
        "risk_findings": [finding_to_dict(finding) for finding in state.risk_findings.findings],
        "extraction_failed_after_repair": state.extraction_failed_after_repair,
        "consecutive_no_progress": state.consecutive_no_progress,
        "all_lines_confident": state.all_lines_confident,
    }


def state_from_dict(payload: Mapping[str, Any]) -> AgentState:
    """Rebuild a state from primitives. Nothing but ``titrate.decision`` is needed."""
    outstanding_raw: Mapping[str, Sequence[str]] = payload["outstanding_fields"]
    return AgentState(
        quote_id=UUID(str(payload["quote_id"])),
        round_no=int(payload["round_no"]),
        rounds_budget=int(payload["rounds_budget"]),
        deadline_virtual=datetime.fromisoformat(str(payload["deadline_virtual"])),
        outstanding_fields={
            int(line_no): frozenset(fields) for line_no, fields in outstanding_raw.items()
        },
        risk_findings=RiskReport(
            tuple(finding_from_dict(finding) for finding in payload["risk_findings"])
        ),
        extraction_failed_after_repair=bool(payload["extraction_failed_after_repair"]),
        consecutive_no_progress=int(payload["consecutive_no_progress"]),
        all_lines_confident=bool(payload["all_lines_confident"]),
    )


# ------------------------------------------------------------------------- Action


def action_to_dict(action: Action) -> dict[str, Any]:
    """One action as ``{"kind": ..., ...}``.

    ``Escalate.detail`` carries ``RiskFinding`` objects on the risk branches, so
    the findings are serialised through :func:`finding_to_dict` rather than
    handed to ``json.dumps``, which would raise on a dataclass. Any other detail
    key is written as-is; the matrix produces none today, and a golden file that
    could not represent one would quietly lose it.
    """
    match action:
        case Accept():
            return {"kind": "accept"}
        case Chase(fields=fields):
            return {
                "kind": "chase",
                "fields": {
                    str(line_no): sorted(names) for line_no, names in sorted(fields.items())
                },
            }
        case Escalate(reason=reason, detail=detail):
            return {
                "kind": "escalate",
                "reason": reason.value,
                "detail": {key: _detail_value(value) for key, value in sorted(detail.items())},
            }
        case Abandon(reason=reason_text):
            return {"kind": "abandon", "reason": reason_text}
    raise UnknownActionError(f"not a member of the Action union: {action!r}")


def action_from_dict(payload: Mapping[str, Any]) -> Action:
    kind = str(payload["kind"])
    if kind == "accept":
        return Accept()
    if kind == "chase":
        fields: Mapping[str, Sequence[str]] = payload["fields"]
        return Chase({int(line_no): frozenset(names) for line_no, names in fields.items()})
    if kind == "escalate":
        detail_raw: Mapping[str, Any] = payload.get("detail", {})
        return Escalate(
            EscalationReason(payload["reason"]),
            {key: _detail_from(key, value) for key, value in detail_raw.items()},
        )
    if kind == "abandon":
        return Abandon(str(payload["reason"]))
    raise UnknownActionError(f"unknown action kind {kind!r}; expected one of {ACTION_KINDS}")


def _detail_value(value: Any) -> Any:  # noqa: ANN401 - Escalate.detail is genuinely open
    if isinstance(value, RiskFinding):
        return finding_to_dict(value)
    if isinstance(value, tuple | list):
        return [_detail_value(item) for item in value]
    return value


def _detail_from(key: str, value: Any) -> Any:  # noqa: ANN401 - see _detail_value
    # Only "findings" is reconstructed as objects. Guessing from shape — "it has
    # a rule_code, it must be a finding" — would turn an unrelated payload into a
    # RiskFinding and fail at construction rather than at comparison.
    if key == "findings" and isinstance(value, list):
        return tuple(finding_from_dict(item) for item in value)
    return value

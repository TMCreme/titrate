"""Seams I5 and I6: the state the policy reads and the actions it may return."""

from __future__ import annotations

import dataclasses
from datetime import UTC, datetime
from typing import Any, assert_never, get_args
from uuid import UUID, uuid4

import pytest

from tests.factories import (
    DEFAULT_DEADLINE,
    DEFAULT_QUOTE_ID,
    make_finding,
    make_report,
    make_state,
)
from titrate.decision.agent_types import (
    Abandon,
    Accept,
    Action,
    AgentState,
    Chase,
    Escalate,
    EscalationReason,
    RiskReport,
    Severity,
)

# AGENT_CONTRACT §2 I6, written out longhand on purpose: this list is the seam.
CONTRACT_ESCALATION_REASONS = [
    "RISK_BLOCKING",
    "RISK_ADVISORY",
    "EXTRACTION_FAILED",
    "ROUND_BUDGET_EXHAUSTED",
    "TIME_BUDGET_EXHAUSTED",
    "SUPPLIER_UNRESPONSIVE",
    "CONTRADICTORY_VALUE",
    "LOW_CONFIDENCE",
    "DRAFT_GUARD_FAILED",
    "DRAFT_REJECTED",
]


def describe(action: Action) -> str:
    """Exhaustive match over the union.

    No ``case _`` and no default return: mypy proves exhaustiveness statically,
    and ``assert_never`` proves at runtime that nothing falls through silently.
    """
    match action:
        case Accept():
            return "accept"
        case Chase(fields=fields):
            return f"chase:{sorted(fields)}"
        case Escalate(reason=reason):
            return f"escalate:{reason.value}"
        case Abandon(reason=reason_text):
            return f"abandon:{reason_text}"
        case _:
            assert_never(action)


# ------------------------------------------------------------------------ factories


def test_factory_produces_a_valid_state() -> None:
    state = make_state()

    assert isinstance(state, AgentState)
    assert state.quote_id == DEFAULT_QUOTE_ID
    assert state.round_no == 1
    assert state.rounds_budget == 4
    assert state.deadline_virtual == DEFAULT_DEADLINE
    assert state.outstanding_fields == {1: frozenset({"unit_price"})}
    assert state.risk_findings == RiskReport()
    assert state.extraction_failed_after_repair is False
    assert state.consecutive_no_progress == 0
    assert state.all_lines_confident is True


@pytest.mark.parametrize(
    ("field_name", "value"),
    [
        ("quote_id", UUID("99999999-8888-4777-8666-555555555555")),
        ("round_no", 3),
        ("rounds_budget", 9),
        ("deadline_virtual", datetime(2030, 1, 1, tzinfo=UTC)),
        ("outstanding_fields", {2: frozenset({"moq", "currency"})}),
        ("risk_findings", make_report(make_finding())),
        ("extraction_failed_after_repair", True),
        ("consecutive_no_progress", 2),
        ("all_lines_confident", False),
    ],
)
def test_every_field_is_overridable(field_name: str, value: Any) -> None:
    state = make_state(**{field_name: value})

    assert getattr(state, field_name) == value
    # The override changes exactly one field; everything else keeps its default.
    baseline = make_state()
    for other in (f.name for f in dataclasses.fields(AgentState) if f.name != field_name):
        assert getattr(state, other) == getattr(baseline, other)


def test_unknown_override_is_rejected_by_name() -> None:
    with pytest.raises(TypeError, match="round_number"):
        make_state(round_number=2)


def test_factory_findings_explain_themselves() -> None:
    finding = make_finding(severity=Severity.ADVISORY, rule_code="LEAD_TIME_EXCESSIVE")

    assert finding.severity is Severity.ADVISORY
    assert finding.rule_code == "LEAD_TIME_EXCESSIVE"
    assert finding.observed_value and finding.expected_bound


def test_make_report_with_no_findings_is_clean() -> None:
    report = make_report()

    assert len(report) == 0
    assert report.has_blocking() is False
    assert report.has_advisory() is False


# ----------------------------------------------------------------------- AgentState


def test_state_is_frozen() -> None:
    state = make_state()

    with pytest.raises(dataclasses.FrozenInstanceError):
        state.round_no = 7  # type: ignore[misc]


def test_outstanding_fields_are_immutable_and_coerced() -> None:
    mutable: dict[int, Any] = {1: {"unit_price", "moq"}}
    state = make_state(outstanding_fields=mutable)

    assert state.outstanding_fields[1] == frozenset({"unit_price", "moq"})
    assert isinstance(state.outstanding_fields[1], frozenset)

    mutable[2] = {"currency"}
    assert 2 not in state.outstanding_fields

    with pytest.raises(TypeError):
        state.outstanding_fields[3] = frozenset({"currency"})  # type: ignore[index]


def test_a_line_outstanding_on_nothing_is_not_outstanding() -> None:
    """Otherwise an emptiness check would report work remaining where there is none."""
    state = make_state(outstanding_fields={1: frozenset(), 2: frozenset({"moq"})})

    assert dict(state.outstanding_fields) == {2: frozenset({"moq"})}
    assert make_state(outstanding_fields={1: frozenset()}).outstanding_fields == {}


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"deadline_virtual": datetime(2026, 1, 8, 9, 0)}, "timezone-aware"),
        ({"round_no": -1}, "round_no"),
        ({"rounds_budget": -1}, "rounds_budget"),
        ({"consecutive_no_progress": -1}, "consecutive_no_progress"),
    ],
)
def test_invalid_state_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        make_state(**overrides)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"quote_id": "not-a-uuid"}, "quote_id"),
        ({"risk_findings": [make_finding()]}, "risk_findings"),
        ({"outstanding_fields": {"1": frozenset({"moq"})}}, "line numbers"),
        ({"outstanding_fields": {1: "unit_price"}}, "bare string"),
    ],
)
def test_wrongly_typed_state_is_rejected(overrides: dict[str, Any], message: str) -> None:
    with pytest.raises(TypeError, match=message):
        make_state(**overrides)


def test_states_with_equal_values_are_equal() -> None:
    assert make_state() == make_state()
    assert make_state() != make_state(round_no=2)


# --------------------------------------------------------------------------- Action


def test_action_union_is_sealed_to_four_members() -> None:
    assert set(get_args(Action)) == {Accept, Chase, Escalate, Abandon}


@pytest.mark.parametrize(
    ("action", "expected"),
    [
        (Accept(), "accept"),
        (Chase({1: frozenset({"unit_price"})}), "chase:[1]"),
        (Escalate(EscalationReason.RISK_BLOCKING), "escalate:risk_blocking"),
        (Abandon("supplier went dark"), "abandon:supplier went dark"),
    ],
)
def test_actions_are_distinguishable_by_pattern_matching(action: Action, expected: str) -> None:
    assert describe(action) == expected


def test_match_has_no_silent_fallthrough() -> None:
    """A fifth member added without updating a match must fail loudly, not return None."""
    with pytest.raises(AssertionError):
        describe("not an action")  # type: ignore[arg-type]


def test_pattern_matching_captures_the_payload() -> None:
    match Escalate(EscalationReason.LOW_CONFIDENCE, {"line_no": 2, "confidence": 0.61}):
        case Escalate(reason=reason, detail=detail):
            assert reason is EscalationReason.LOW_CONFIDENCE
            assert detail["line_no"] == 2
        case _:  # pragma: no cover - the case above is total for this value
            pytest.fail("Escalate did not match Escalate")


def test_actions_of_the_same_shape_are_equal() -> None:
    assert Accept() == Accept()
    assert Abandon("x") == Abandon("x")
    assert Abandon("x") != Abandon("y")
    a_different_action: Action = Abandon("x")
    assert Accept() != a_different_action
    assert Chase({1: frozenset({"moq"})}) == Chase({1: frozenset({"moq"})})


def test_chase_must_name_something() -> None:
    with pytest.raises(ValueError, match="at least one outstanding field"):
        Chase({})

    with pytest.raises(ValueError, match="at least one outstanding field"):
        Chase({1: frozenset()})


def test_chase_fields_are_frozen() -> None:
    mutable: dict[int, Any] = {1: {"unit_price"}}
    chase = Chase(mutable)

    assert chase.fields[1] == frozenset({"unit_price"})
    with pytest.raises(TypeError):
        chase.fields[1] = frozenset()  # type: ignore[index]


def test_escalate_detail_defaults_to_empty_and_is_immutable() -> None:
    escalate = Escalate(EscalationReason.EXTRACTION_FAILED)

    assert escalate.detail == {}
    with pytest.raises(TypeError):
        escalate.detail["k"] = "v"  # type: ignore[index]


def test_escalate_rejects_a_bare_string_reason() -> None:
    with pytest.raises(TypeError, match="EscalationReason"):
        Escalate("risk_blocking")  # type: ignore[arg-type]


def test_abandon_requires_a_reason() -> None:
    with pytest.raises(ValueError, match="non-empty reason"):
        Abandon("   ")


def test_actions_are_frozen() -> None:
    action = Abandon("done")

    with pytest.raises(dataclasses.FrozenInstanceError):
        action.reason = "changed"  # type: ignore[misc]


# ------------------------------------------------------------------ EscalationReason


def test_escalation_reasons_are_exactly_the_contract_members() -> None:
    assert [member.name for member in EscalationReason] == CONTRACT_ESCALATION_REASONS


@pytest.mark.parametrize("name", CONTRACT_ESCALATION_REASONS)
def test_every_contract_escalation_reason_exists(name: str) -> None:
    """Named individually so a dropped member fails as its own test, not as a diff."""
    assert isinstance(EscalationReason[name], EscalationReason)


def test_escalation_reason_values_are_stable_strings() -> None:
    # StrEnum: the value is what gets persisted and rendered, so it is part of the seam.
    assert EscalationReason.DRAFT_GUARD_FAILED.value == "draft_guard_failed"
    assert f"{EscalationReason.DRAFT_REJECTED}" == "draft_rejected"
    assert {member.value for member in EscalationReason} == {
        name.lower() for name in CONTRACT_ESCALATION_REASONS
    }


def test_quote_id_accepts_any_uuid() -> None:
    generated = uuid4()
    assert make_state(quote_id=generated).quote_id == generated

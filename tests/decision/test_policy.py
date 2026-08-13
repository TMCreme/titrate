"""The policy function — spec §4.3, plan.md Prompt 22.

Written before ``src/titrate/decision/policy.py`` existed. This is the most
heavily tested code in the project because precedence between the rules is
where a mistake is both invisible and expensive: a blocking risk finding that
loses to a complete quote auto-accepts an offer from an unapproved supplier,
and nothing downstream would notice.

Three layers of assertion, deliberately overlapping:

1.  One test per rule, naming the single fact that makes it fire.
2.  Precedence tests, each pitting two rules against each other.
3.  ``TestTheWholeSpace`` — every one of the 2**8 = 256 combinations of the
    eight decisive flags, checked against an ordered oracle *and* against a set
    of biconditional invariants that are not a restatement of the rule order.
    The invariants are the part that would survive if the oracle were wrong.
"""

from __future__ import annotations

import itertools
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone
from typing import Any
from uuid import UUID

import pytest

from tests.factories import make_finding, make_report, make_state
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
from titrate.decision.policy import DEFAULT_NO_PROGRESS_LIMIT, select_action

NOW = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
FAR_FUTURE = NOW + timedelta(days=30)
ACTION_TYPES = (Accept, Chase, Escalate, Abandon)

BLOCKING = make_finding(severity=Severity.BLOCKING)
ADVISORY = make_finding(
    rule_code="LEAD_TIME_LONG",
    severity=Severity.ADVISORY,
    observed_value="150 days",
    expected_bound="<= 180 days",
    message="lead time is long but within policy",
)
UNAPPROVED_SUPPLIER = make_finding(
    rule_code="SUPPLIER_NOT_APPROVED",
    severity=Severity.BLOCKING,
    line_id=None,
    observed_value="Meridian Pharma Ltd (approved=false)",
    expected_bound="supplier.approved is true",
    message="quote received from a supplier outside the approved list",
)

# A state whose only problem is a missing unit price sits in the middle of the
# rule order: every rule test below moves exactly one thing away from here.
CHASEABLE = {
    "round_no": 1,
    "rounds_budget": 4,
    "deadline_virtual": FAR_FUTURE,
    "consecutive_no_progress": 0,
    "all_lines_confident": True,
}
COMPLETE = {**CHASEABLE, "outstanding_fields": {}}


def escalation(action: Action) -> EscalationReason:
    """The reason of an ``Escalate``, failing loudly on any other action."""
    assert isinstance(action, Escalate), f"expected an Escalate, got {action!r}"
    return action.reason


def kinds_matched(action: Action) -> list[type]:
    return [t for t in ACTION_TYPES if isinstance(action, t)]


def escalation_free(action: Action) -> bool:
    return not isinstance(action, Escalate)


# --------------------------------------------------------------- one test per rule


class TestRule1BlockingRisk:
    def test_a_blocking_finding_escalates_with_risk_blocking(self) -> None:
        state = make_state(**CHASEABLE, risk_findings=make_report(BLOCKING))
        assert select_action(state, NOW) == Escalate(
            EscalationReason.RISK_BLOCKING, {"findings": (BLOCKING,)}
        )

    def test_the_blocking_findings_travel_with_the_escalation(self) -> None:
        report = make_report(ADVISORY, BLOCKING)
        action = select_action(make_state(**CHASEABLE, risk_findings=report), NOW)
        assert isinstance(action, Escalate)
        assert action.reason is EscalationReason.RISK_BLOCKING
        # Only the blocking ones: the review UI renders the reason it was given.
        assert action.detail["findings"] == (BLOCKING,)


class TestRule2ExtractionFailed:
    def test_extraction_failed_after_repair_escalates(self) -> None:
        state = make_state(**CHASEABLE, extraction_failed_after_repair=True)
        assert select_action(state, NOW) == Escalate(EscalationReason.EXTRACTION_FAILED)

    def test_a_failed_extraction_that_was_repaired_does_not_escalate(self) -> None:
        state = make_state(**CHASEABLE, extraction_failed_after_repair=False)
        assert escalation_free(select_action(state, NOW))


class TestRule3NothingOutstanding:
    def test_complete_confident_and_clean_accepts(self) -> None:
        state = make_state(**COMPLETE, risk_findings=RiskReport())
        assert select_action(state, NOW) == Accept()

    def test_an_advisory_finding_escalates_with_risk_advisory(self) -> None:
        state = make_state(**COMPLETE, risk_findings=make_report(ADVISORY))
        assert select_action(state, NOW) == Escalate(
            EscalationReason.RISK_ADVISORY, {"findings": (ADVISORY,)}
        )

    def test_a_line_below_the_confidence_floor_escalates_with_low_confidence(self) -> None:
        state = make_state(**{**COMPLETE, "all_lines_confident": False})
        assert select_action(state, NOW) == Escalate(EscalationReason.LOW_CONFIDENCE)

    def test_advisory_beats_low_confidence_within_rule_3(self) -> None:
        state = make_state(
            **{**COMPLETE, "all_lines_confident": False}, risk_findings=make_report(ADVISORY)
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.RISK_ADVISORY

    def test_a_line_outstanding_on_nothing_still_counts_as_complete(self) -> None:
        # AgentState drops empty field sets, so {2: frozenset()} is completeness.
        state = make_state(**{**COMPLETE, "outstanding_fields": {2: frozenset()}})
        assert select_action(state, NOW) == Accept()


class TestRule4RoundBudget:
    def test_round_no_at_budget_escalates(self) -> None:
        state = make_state(**{**CHASEABLE, "round_no": 4, "rounds_budget": 4})
        assert escalation(select_action(state, NOW)) is EscalationReason.ROUND_BUDGET_EXHAUSTED

    def test_round_no_past_budget_escalates(self) -> None:
        state = make_state(**{**CHASEABLE, "round_no": 9, "rounds_budget": 4})
        assert escalation(select_action(state, NOW)) is EscalationReason.ROUND_BUDGET_EXHAUSTED

    def test_one_round_short_of_budget_still_chases(self) -> None:
        state = make_state(**{**CHASEABLE, "round_no": 3, "rounds_budget": 4})
        assert isinstance(select_action(state, NOW), Chase)

    def test_the_outstanding_fields_travel_with_the_escalation(self) -> None:
        outstanding = {1: frozenset({"unit_price"}), 2: frozenset({"lead_time_days"})}
        state = make_state(
            **{**CHASEABLE, "round_no": 4, "rounds_budget": 4}, outstanding_fields=outstanding
        )
        action = select_action(state, NOW)
        assert isinstance(action, Escalate)
        assert dict(action.detail["outstanding"]) == outstanding


class TestRule5TimeBudget:
    def test_now_past_the_deadline_escalates(self) -> None:
        state = make_state(**{**CHASEABLE, "deadline_virtual": NOW - timedelta(hours=1)})
        assert escalation(select_action(state, NOW)) is EscalationReason.TIME_BUDGET_EXHAUSTED

    def test_now_exactly_on_the_deadline_escalates(self) -> None:
        state = make_state(**{**CHASEABLE, "deadline_virtual": NOW})
        assert escalation(select_action(state, NOW)) is EscalationReason.TIME_BUDGET_EXHAUSTED

    def test_one_second_before_the_deadline_still_chases(self) -> None:
        state = make_state(**{**CHASEABLE, "deadline_virtual": NOW + timedelta(seconds=1)})
        assert isinstance(select_action(state, NOW), Chase)

    def test_the_deadline_is_read_from_now_not_from_wall_time(self) -> None:
        # Same state, two different `now`s: the only clock the policy has.
        state = make_state(**{**CHASEABLE, "deadline_virtual": NOW})
        assert isinstance(select_action(state, NOW - timedelta(minutes=1)), Chase)
        assert isinstance(select_action(state, NOW), Escalate)


class TestRule6NoProgress:
    def test_no_progress_at_the_limit_escalates_supplier_unresponsive(self) -> None:
        state = make_state(**{**CHASEABLE, "consecutive_no_progress": DEFAULT_NO_PROGRESS_LIMIT})
        assert escalation(select_action(state, NOW)) is EscalationReason.SUPPLIER_UNRESPONSIVE

    def test_one_short_of_the_limit_still_chases(self) -> None:
        state = make_state(
            **{**CHASEABLE, "consecutive_no_progress": DEFAULT_NO_PROGRESS_LIMIT - 1}
        )
        assert isinstance(select_action(state, NOW), Chase)

    def test_the_limit_is_a_parameter_and_a_stricter_one_fires_sooner(self) -> None:
        state = make_state(**{**CHASEABLE, "consecutive_no_progress": 1})
        assert isinstance(select_action(state, NOW), Chase)
        assert (
            escalation(select_action(state, NOW, no_progress_limit=1))
            is EscalationReason.SUPPLIER_UNRESPONSIVE
        )

    def test_a_looser_limit_keeps_chasing(self) -> None:
        state = make_state(**{**CHASEABLE, "consecutive_no_progress": 2})
        assert isinstance(select_action(state, NOW, no_progress_limit=5), Chase)

    def test_the_default_limit_matches_the_configured_default(self) -> None:
        # AgentSettings.no_progress_limit defaults to 2 (config/default.yaml).
        # decision/ may not import infra, so the constant is asserted, not read.
        assert DEFAULT_NO_PROGRESS_LIMIT == 2


class TestRule7Chase:
    def test_an_ordinary_mid_thread_quote_chases_its_outstanding_fields(self) -> None:
        outstanding = {1: frozenset({"unit_price"}), 3: frozenset({"moq", "incoterm"})}
        state = make_state(**CHASEABLE, outstanding_fields=outstanding)
        assert select_action(state, NOW) == Chase(outstanding)

    def test_chase_carries_exactly_the_states_outstanding_fields(self) -> None:
        state = make_state(**CHASEABLE, outstanding_fields={7: frozenset({"shelf_life_months"})})
        action = select_action(state, NOW)
        assert isinstance(action, Chase)
        assert dict(action.fields) == dict(state.outstanding_fields)

    def test_low_confidence_does_not_short_circuit_an_incomplete_quote(self) -> None:
        # Rule 3's LOW_CONFIDENCE branch is reachable only when nothing is
        # outstanding; an incomplete quote is chased regardless of confidence.
        state = make_state(**{**CHASEABLE, "all_lines_confident": False})
        assert isinstance(select_action(state, NOW), Chase)


# ------------------------------------------------------------------- precedence


class TestPrecedence:
    def test_blocking_risk_beats_a_complete_quote(self) -> None:
        state = make_state(**COMPLETE, risk_findings=make_report(BLOCKING))
        assert escalation(select_action(state, NOW)) is EscalationReason.RISK_BLOCKING

    def test_a_complete_quote_from_an_unapproved_supplier_never_auto_accepts(self) -> None:
        state = make_state(**COMPLETE, risk_findings=make_report(UNAPPROVED_SUPPLIER))
        action = select_action(state, NOW)
        assert not isinstance(action, Accept)
        assert escalation(action) is EscalationReason.RISK_BLOCKING

    def test_blocking_risk_beats_extraction_failure(self) -> None:
        state = make_state(
            **CHASEABLE, risk_findings=make_report(BLOCKING), extraction_failed_after_repair=True
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.RISK_BLOCKING

    def test_blocking_risk_beats_every_other_rule_at_once(self) -> None:
        state = make_state(
            round_no=9,
            rounds_budget=4,
            deadline_virtual=NOW - timedelta(days=1),
            outstanding_fields={1: frozenset({"unit_price"})},
            risk_findings=make_report(ADVISORY, BLOCKING),
            extraction_failed_after_repair=True,
            consecutive_no_progress=9,
            all_lines_confident=False,
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.RISK_BLOCKING

    def test_extraction_failure_beats_round_budget_expiry(self) -> None:
        state = make_state(
            **{**CHASEABLE, "round_no": 9, "rounds_budget": 4},
            extraction_failed_after_repair=True,
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.EXTRACTION_FAILED

    def test_extraction_failure_beats_time_budget_expiry(self) -> None:
        state = make_state(
            **{**CHASEABLE, "deadline_virtual": NOW - timedelta(days=1)},
            extraction_failed_after_repair=True,
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.EXTRACTION_FAILED

    def test_extraction_failure_beats_completeness(self) -> None:
        state = make_state(**COMPLETE, extraction_failed_after_repair=True)
        assert escalation(select_action(state, NOW)) is EscalationReason.EXTRACTION_FAILED

    def test_completeness_beats_both_budgets(self) -> None:
        # Nothing left to ask for: an exhausted budget is not a reason to escalate.
        state = make_state(
            **{
                **COMPLETE,
                "round_no": 9,
                "rounds_budget": 4,
                "deadline_virtual": NOW - timedelta(days=1),
                "consecutive_no_progress": 9,
            }
        )
        assert select_action(state, NOW) == Accept()

    def test_round_budget_beats_time_budget_when_both_are_spent(self) -> None:
        state = make_state(
            **{
                **CHASEABLE,
                "round_no": 4,
                "rounds_budget": 4,
                "deadline_virtual": NOW - timedelta(days=1),
            }
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.ROUND_BUDGET_EXHAUSTED

    def test_time_budget_beats_no_progress(self) -> None:
        state = make_state(
            **{
                **CHASEABLE,
                "deadline_virtual": NOW - timedelta(days=1),
                "consecutive_no_progress": 9,
            }
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.TIME_BUDGET_EXHAUSTED


class TestTheTwoBudgetsAreIndependent:
    """spec §4.3: rounds cap cost exposure, time caps how long a buyer waits.

    Each must be able to fire while the other is nowhere near its limit — a
    single collapsed condition would pass a test that only ever tripped both.
    """

    def test_the_round_budget_fires_with_the_deadline_a_month_away(self) -> None:
        state = make_state(
            **{
                **CHASEABLE,
                "round_no": 3,
                "rounds_budget": 3,
                "deadline_virtual": NOW + timedelta(days=30),
            }
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.ROUND_BUDGET_EXHAUSTED

    def test_the_time_budget_fires_on_round_zero_of_a_hundred(self) -> None:
        state = make_state(
            **{
                **CHASEABLE,
                "round_no": 0,
                "rounds_budget": 100,
                "deadline_virtual": NOW - timedelta(hours=1),
            }
        )
        assert escalation(select_action(state, NOW)) is EscalationReason.TIME_BUDGET_EXHAUSTED

    def test_neither_fires_when_both_have_room(self) -> None:
        state = make_state(
            **{
                **CHASEABLE,
                "round_no": 0,
                "rounds_budget": 100,
                "deadline_virtual": NOW + timedelta(days=30),
            }
        )
        assert isinstance(select_action(state, NOW), Chase)


# ------------------------------------------------------------- the whole space


@dataclass(frozen=True)
class Flags:
    """The eight facts that decide the action, as plan.md Prompt 22 names them."""

    has_blocking: bool
    has_advisory: bool
    extraction_failed: bool
    outstanding_empty: bool
    all_confident: bool
    round_at_budget: bool
    past_deadline: bool
    no_progress_at_limit: bool

    def state(self) -> AgentState:
        present = ((BLOCKING, self.has_blocking), (ADVISORY, self.has_advisory))
        findings = [finding for finding, on in present if on]
        return make_state(
            round_no=4 if self.round_at_budget else 1,
            rounds_budget=4,
            deadline_virtual=NOW - timedelta(hours=1) if self.past_deadline else FAR_FUTURE,
            outstanding_fields={} if self.outstanding_empty else {1: frozenset({"unit_price"})},
            risk_findings=make_report(*findings),
            extraction_failed_after_repair=self.extraction_failed,
            consecutive_no_progress=DEFAULT_NO_PROGRESS_LIMIT if self.no_progress_at_limit else 0,
            all_lines_confident=self.all_confident,
        )

    def label(self) -> str:
        on = [f.name for f in self.__dataclass_fields__.values() if getattr(self, f.name)]
        return "+".join(on) or "nothing_wrong"


ALL_FLAGS = [Flags(*bits) for bits in itertools.product((False, True), repeat=8)]


def oracle(f: Flags) -> tuple[type, EscalationReason | None]:
    """The expected (action type, reason) stated as an ordered first-match table.

    Deliberately written against the flag names rather than the state fields, so
    a mistake in translating a flag into an ``AgentState`` shows up as a
    disagreement rather than cancelling out.
    """
    if f.has_blocking:
        return Escalate, EscalationReason.RISK_BLOCKING
    if f.extraction_failed:
        return Escalate, EscalationReason.EXTRACTION_FAILED
    if f.outstanding_empty:
        if f.has_advisory:
            return Escalate, EscalationReason.RISK_ADVISORY
        if not f.all_confident:
            return Escalate, EscalationReason.LOW_CONFIDENCE
        return Accept, None
    if f.round_at_budget:
        return Escalate, EscalationReason.ROUND_BUDGET_EXHAUSTED
    if f.past_deadline:
        return Escalate, EscalationReason.TIME_BUDGET_EXHAUSTED
    if f.no_progress_at_limit:
        return Escalate, EscalationReason.SUPPLIER_UNRESPONSIVE
    return Chase, None


class TestTheWholeSpace:
    """All 2**8 combinations of the eight decisive flags. No hand-picking."""

    def test_the_matrix_is_the_full_cartesian_product(self) -> None:
        assert len(ALL_FLAGS) == 256
        assert len(set(ALL_FLAGS)) == 256

    @pytest.mark.parametrize("flags", ALL_FLAGS, ids=lambda f: f.label())
    def test_exactly_one_action_and_it_is_the_specified_one(self, flags: Flags) -> None:
        action = select_action(flags.state(), NOW)
        assert len(kinds_matched(action)) == 1, f"ambiguous action {action!r}"
        expected_type, expected_reason = oracle(flags)
        assert isinstance(action, expected_type), f"{flags.label()} -> {action!r}"
        if expected_reason is None:
            assert not isinstance(action, Escalate)
        else:
            assert escalation(action) is expected_reason

    @pytest.mark.parametrize("flags", ALL_FLAGS, ids=lambda f: f.label())
    def test_accept_happens_exactly_when_the_quote_is_finished(self, flags: Flags) -> None:
        # Stated as a biconditional over the flags, not as a rule order: this
        # holds even if the precedence table above were wrong.
        finished = (
            flags.outstanding_empty
            and flags.all_confident
            and not flags.has_blocking
            and not flags.has_advisory
            and not flags.extraction_failed
        )
        assert isinstance(select_action(flags.state(), NOW), Accept) is finished

    @pytest.mark.parametrize("flags", ALL_FLAGS, ids=lambda f: f.label())
    def test_chase_happens_exactly_when_work_remains_and_nothing_stops_it(
        self, flags: Flags
    ) -> None:
        workable = not flags.outstanding_empty and not (
            flags.has_blocking
            or flags.extraction_failed
            or flags.round_at_budget
            or flags.past_deadline
            or flags.no_progress_at_limit
        )
        assert isinstance(select_action(flags.state(), NOW), Chase) is workable

    @pytest.mark.parametrize(
        "flags", [f for f in ALL_FLAGS if f.has_blocking], ids=lambda f: f.label()
    )
    def test_a_blocking_finding_always_wins(self, flags: Flags) -> None:
        assert escalation(select_action(flags.state(), NOW)) is EscalationReason.RISK_BLOCKING

    @pytest.mark.parametrize("flags", ALL_FLAGS, ids=lambda f: f.label())
    def test_the_policy_never_abandons(self, flags: Flags) -> None:
        # ABANDON exists in the action space (spec §4.2) but spec §4.3 never
        # returns it; the executor, not the policy, decides to give up.
        assert not isinstance(select_action(flags.state(), NOW), Abandon)

    @pytest.mark.parametrize("flags", ALL_FLAGS, ids=lambda f: f.label())
    def test_a_chase_always_names_the_states_outstanding_fields(self, flags: Flags) -> None:
        state = flags.state()
        action = select_action(state, NOW)
        if isinstance(action, Chase):
            assert dict(action.fields) == dict(state.outstanding_fields)


# --------------------------------------------------------------- property tests


def random_state(rng: random.Random) -> AgentState:
    """A well-formed ``AgentState`` — every field independently varied."""
    severities = rng.sample([Severity.BLOCKING, Severity.ADVISORY], k=rng.randint(0, 2))
    outstanding: dict[int, frozenset[str]] = {
        line: frozenset(
            rng.sample(["unit_price", "quantity", "moq", "incoterm", "lead_time_days"], k=n)
        )
        for line in range(1, rng.randint(1, 4))
        if (n := rng.randint(0, 3))
    }
    return AgentState(
        quote_id=UUID(int=rng.getrandbits(128), version=4),
        round_no=rng.randint(0, 12),
        rounds_budget=rng.randint(0, 12),
        deadline_virtual=NOW + timedelta(seconds=rng.randint(-500_000, 500_000)),
        outstanding_fields=outstanding,
        risk_findings=make_report(
            *(make_finding(rule_code=f"R{i}", severity=s) for i, s in enumerate(severities))
        ),
        extraction_failed_after_repair=rng.random() < 0.3,
        consecutive_no_progress=rng.randint(0, 6),
        all_lines_confident=rng.random() < 0.5,
    )


class TestProperties:
    def test_select_action_is_deterministic(self) -> None:
        rng = random.Random(20260813)
        for _ in range(2000):
            state = random_state(rng)
            now = NOW + timedelta(seconds=rng.randint(-500_000, 500_000))
            first = select_action(state, now)
            second = select_action(state, now)
            assert first == second
            assert type(first) is type(second)

    def test_select_action_never_raises_for_a_well_formed_state(self) -> None:
        rng = random.Random(4242)
        for _ in range(2000):
            state = random_state(rng)
            now = NOW + timedelta(seconds=rng.randint(-500_000, 500_000))
            action = select_action(state, now, no_progress_limit=rng.randint(1, 4))
            assert len(kinds_matched(action)) == 1

    def test_select_action_does_not_mutate_the_state_it_is_given(self) -> None:
        rng = random.Random(7)
        for _ in range(200):
            state = random_state(rng)
            before = (
                dict(state.outstanding_fields),
                state.risk_findings.findings,
                state.round_no,
                state.consecutive_no_progress,
            )
            select_action(state, NOW)
            assert (
                dict(state.outstanding_fields),
                state.risk_findings.findings,
                state.round_no,
                state.consecutive_no_progress,
            ) == before

    def test_two_states_that_differ_only_in_quote_id_decide_alike(self) -> None:
        # The policy reasons about the situation, not about which quote it is.
        common: dict[str, Any] = {**CHASEABLE, "outstanding_fields": {1: frozenset({"moq"})}}
        a = make_state(**common, quote_id=UUID(int=1, version=4))
        b = make_state(**common, quote_id=UUID(int=2, version=4))
        assert select_action(a, NOW) == select_action(b, NOW)


# ------------------------------------------------------------------ input guards


class TestGuards:
    def test_a_naive_now_is_rejected_rather_than_silently_compared(self) -> None:
        state = make_state(**CHASEABLE)
        with pytest.raises(ValueError, match="timezone-aware"):
            select_action(state, datetime(2026, 1, 5, 9, 0))

    def test_a_naive_now_is_rejected_even_when_the_deadline_is_never_read(self) -> None:
        # Rule 3 returns before rule 5 compares; the guard must still fire, so
        # that a naive clock cannot hide behind a complete quote.
        state = make_state(**COMPLETE)
        with pytest.raises(ValueError, match="timezone-aware"):
            select_action(state, datetime(2026, 1, 5, 9, 0))

    def test_a_non_positive_no_progress_limit_is_rejected(self) -> None:
        state = make_state(**CHASEABLE)
        with pytest.raises(ValueError, match="no_progress_limit"):
            select_action(state, NOW, no_progress_limit=0)

    def test_a_now_in_another_timezone_is_compared_as_an_instant(self) -> None:
        state = make_state(**{**CHASEABLE, "deadline_virtual": NOW})
        eastern = NOW.astimezone(timezone(timedelta(hours=-5)))
        assert eastern.tzinfo is not UTC and eastern == NOW
        assert escalation(select_action(state, eastern)) is EscalationReason.TIME_BUDGET_EXHAUSTED
        earlier = eastern - timedelta(minutes=1)
        assert isinstance(select_action(state, earlier), Chase)


# ------------------------------------------------------------------------ purity


class TestPurity:
    def test_the_policy_module_imports_nothing_from_infra_or_the_orm(self) -> None:
        import ast
        import pathlib

        import titrate.decision.policy as policy

        tree = ast.parse(pathlib.Path(policy.__file__).read_text(encoding="utf-8"))
        imported: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                imported += [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                imported.append(node.module)
        forbidden = [
            m
            for m in imported
            if m.startswith("titrate.infra")
            or m.startswith("titrate.domain.models")
            or m in {"logging", "time", "os", "sqlalchemy", "structlog"}
        ]
        assert not forbidden, f"policy.py must stay pure; it imports {forbidden}"

    def test_the_policy_module_never_reads_a_clock(self) -> None:
        import pathlib

        import titrate.decision.policy as policy

        source = pathlib.Path(policy.__file__).read_text(encoding="utf-8")
        for banned in ("datetime.now", "utcnow", "time.time", "date.today"):
            assert banned not in source, f"policy.py reads the clock via {banned}"

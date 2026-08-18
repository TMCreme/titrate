"""The wake mechanism, the silence path, and four persona scenarios.

Everything here needs real PostgreSQL. The two properties under test that no
fake can be convincingly wrong about are transactional: ``FOR UPDATE SKIP
LOCKED`` is a lock manager's behaviour, and "the claim survives the lock being
dropped" is a statement about commits. The two-worker test therefore uses two
real sessions on two real connections with real commits, and cleans up after
itself rather than relying on the rollback fixture it deliberately does not use.

**The persona scenarios are driven from the seven committed recordings in
``fixtures/conversations/``.** They dispatch no model call and cost $0.00: the
replayer holds no client and can dispatch nothing, and it verifies the chase text
it is handed, so a chase that changed wording raises ``ConversationDivergence``
rather than quietly replaying an answer to a different question.

**Two stand-ins live in this file and nowhere else.** :class:`StandInRunner`
delegates to the real executor and only supplies what it *raises* on, and
:class:`MergeStandIn` fills NULL columns and nothing more. What the executor
raises on has shrunk since this file was written: plan.md Prompts 27-29 landed
``ESCALATE``, ``ABANDON`` and the real merge, so those paths are now the
executor's own and are exercised as such here. ``CHASE`` still falls to the
stand-in, and deliberately — the scenarios below are wired to no drafter, so the
executor raises ``DrafterNotConfiguredError`` before it drafts anything, and the
chase text stays :data:`SCRIPTED_CHASES`. That is what keeps the seven recorded
conversations replayable and this module free: a real draft would be new wording
and the replayer would (correctly) raise ``ConversationDivergence``. Driving the
whole loop through the real drafter is plan.md Prompt 31's job, in
``tests/test_end_to_end.py``.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterable, Mapping, Sequence
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, Table, select, text
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.decision.agent_types import (
    Abandon,
    Accept,
    Chase,
    Escalate,
    EscalationReason,
)
from titrate.decision.policy import select_action
from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, QuoteLine, Supplier
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS, NewQuote, QuoteRepository
from titrate.domain.task_models import ApprovalTask, ReviewTask
from titrate.infra.clock import VirtualClock
from titrate.infra.config import Settings
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.demo_driver import DemoDriver, DemoResult
from titrate.orchestration.executor import AgentExecutor, RoundOutcome
from titrate.orchestration.scheduler import (
    BEAT_ENTRY_NAME,
    DEFAULT_TICK_SECONDS,
    RUN_ROUND_TASK_NAME,
    TICK_TASK_NAME,
    Scheduler,
    SchedulerNotConfiguredError,
    SimulatedSupplier,
    build_celery_app,
    current_runtime,
    document_for,
    install_runtime,
    next_wake_after,
)
from titrate.orchestration.state_builder import build_state, required_line_fields
from titrate.simulation.messages import Silence, SupplierReply
from titrate.simulation.recording import (
    SCRIPTED_CHASES,
    SCRIPTED_SEED,
    ConversationReplayer,
    build_conversation_source,
    conversations_dir,
)

NOW = VIRTUAL_EPOCH

# The scripted conversations were recorded against this line (recording.py's
# ``scripted_quote`` line 1) plus the header currency, so the values a persona
# "restates" are the ones already here and only the NULLs are genuinely supplied.
# Every scenario below starts from a copy with one or two columns removed, and
# which columns those are is the whole scenario: the outstanding set is exactly
# the NULL required columns (spec §3.5).
COMPLETE_LINE: dict[str, Any] = {
    "product_text": "Amoxicillin 500 mg capsules, blister",
    "inn": "amoxicillin",
    "strength_value": Decimal("500"),
    "strength_unit": "mg",
    "dosage_form": "capsule",
    "pack_size": 100,
    "quantity": 10_000,
    "unit_price": Decimal("2.5000"),
    "currency": "USD",
    "incoterm": "FOB",
    "lead_time_days": None,
    "shelf_life_months": 24,
    "confidence": Decimal("0.900"),
}


def without(*fields: str) -> dict[str, Any]:
    """``COMPLETE_LINE`` with ``fields`` set to NULL — i.e. outstanding."""
    return {**COMPLETE_LINE, **dict.fromkeys(fields)}


def tuned(settings: Settings, **agent: int) -> Settings:
    """``settings`` with some of ``agent.*`` overridden.

    ``model_copy`` rather than a YAML overlay or an environment variable: the
    budget a scenario needs is part of the scenario, and reading it from a file
    would make these tests depend on a config the integrator owns.
    """
    return settings.model_copy(update={"agent": settings.agent.model_copy(update=agent)})


# --------------------------------------------------------------------------
# the stand-ins for plan.md Prompts 27-29
# --------------------------------------------------------------------------


class ScriptedChases:
    """The Wave 5 stand-in drafter, as a :class:`ChaseSource`.

    Returns exactly ``recording.SCRIPTED_CHASES``, which is what the seven
    committed conversations were recorded against. Any other text makes the
    replayer raise ``ConversationDivergence``, which is the point: this is the
    contract Prompt 27's real drafter has to either match or deliberately
    re-record against.
    """

    def __init__(self, chases: Sequence[str] = SCRIPTED_CHASES) -> None:
        self.chases = tuple(chases)
        self.asked: list[int] = []

    def chase_for(self, session: Session, quote_id: UUID, round_no: int) -> str | None:
        self.asked.append(round_no)
        if 1 <= round_no <= len(self.chases):
            return self.chases[round_no - 1]
        return None


class MergeStandIn:
    """plan.md Prompt 28-29's ``merge_reply`` / ``ingest_reply``, minimally.

    Two rules, and both are decisions the real merge has to make:

    * **A NULL column is filled; a stated one is left alone.** First value wins,
      so a persona that revises a price mid-thread does not silently overwrite
      the one the agent is holding — that contradiction is
      ``PRICE_REVISED_MID_THREAD``'s to report, not the merge's to hide.
    * **Progress is measured against the outstanding set, not against "something
      changed".** ``evasive_on_price`` answers every chase with a lead time
      nobody is chasing for; counting that as progress would reset
      ``consecutive_no_progress`` for ever and spec §4.3 rule 6 would never fire.
      ``lead_time_days`` is never outstanding (``NEVER_OUTSTANDING``), so filling
      it is not progress.
    """

    def __init__(self, *, settings: Settings, quotes: QuoteRepository) -> None:
        self._settings = settings
        self._quotes = quotes
        self._runs = AgentRunRepository()
        self.merged: list[tuple[int, str]] = []

    def ingest_reply(
        self, session: Session, quote_id: UUID, reply: SupplierReply, *, received_at: datetime
    ) -> None:
        quote = self._quotes.get_with_lines(session, quote_id)
        assert quote is not None
        lines = {line.line_no: line for line in quote.lines}
        required = required_line_fields(self._settings)

        progressed = False
        for item in reply.supplied:
            line = lines.get(item.line_no)
            if line is None or item.field not in EXTRACTED_LINE_COLUMNS:
                continue
            if getattr(line, item.field) is not None:
                continue
            setattr(line, item.field, item.value)
            self.merged.append((item.line_no, item.field))
            progressed = progressed or item.field in required
        session.flush()

        if progressed:
            self._runs.reset_no_progress(session, quote_id)
        else:
            self._runs.record_no_progress(session, quote_id)

        # spec §3.4: a reply re-enters the loop at EXTRACTED and is re-assessed.
        self._quotes.transition(session, quote_id, QuoteStatus.EXTRACTED, reason="supplier replied")
        self._quotes.transition(
            session, quote_id, QuoteStatus.ASSESSED, reason="re-assessed after reply"
        )


class StandInRunner:
    """The executor, plus whatever it still raises on.

    Delegates first and only handles what the real executor *raises* on, so the
    decision is made by the real ``build_state`` and the real ``select_action``,
    the ``DECISION`` event is written and committed by the real executor, and
    ``ACCEPT``, ``ESCALATE`` and ``ABANDON`` are all the real branches. What is
    left is ``CHASE`` against no drafter — ``DrafterNotConfiguredError`` is a
    ``NotImplementedError``, and it is raised before anything is drafted or
    written, which is why re-deriving the round here is sound rather than a
    second half of a half-run round.

    The action is re-derived after the executor rolls back rather than parsed out
    of the exception: ``select_action`` is pure and the clock has not moved, so
    it necessarily returns the action whose ``DECISION`` row is already
    committed. The ``Escalate`` and ``Abandon`` arms below are kept for the same
    reason the ``match`` is exhaustive — a future raise on either must land on a
    branch rather than on an unhandled case — and are not reached while the
    executor implements them.
    """

    def __init__(self, *, clock: VirtualClock, settings: Settings) -> None:
        self._clock = clock
        self._settings = settings
        self._quotes = QuoteRepository(clock)
        self._runs = AgentRunRepository()
        self._executor = AgentExecutor(clock=clock, settings=settings)

    def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome:
        try:
            return self._executor.run_round(session, quote_id)
        except NotImplementedError:
            pass

        state = build_state(session, quote_id, self._settings)
        now = self._clock.now()
        action = select_action(state, now, no_progress_limit=self._settings.agent.no_progress_limit)

        match action:
            case Chase():
                status, run_state, name = self._chase(session, quote_id, action, now)
            case Escalate():
                status, run_state, name = self._escalate(session, quote_id, action)
            case Abandon():
                status, run_state, name = self._abandon(session, quote_id)
            case Accept():  # pragma: no cover - the executor never raises on Accept
                raise AssertionError("Accept is implemented; the executor should not have raised")

        action_event = QuoteEvent(
            quote_id=quote_id,
            event_type=QuoteEventType.ACTION.value,
            payload={"action": name, "quote_status": status.value, "run_state": run_state.value},
            created_at_virtual=now,
        )
        session.add(action_event)
        session.flush()
        session.commit()

        return RoundOutcome(
            quote_id=quote_id,
            action=action,
            action_name=name,
            reason=_reason_of(action),
            quote_status=status,
            run_state=run_state,
            offers_written=0,
            decision_event_id=_latest_decision_id(session, quote_id),
            action_event_id=action_event.id,
        )

    def _chase(
        self, session: Session, quote_id: UUID, action: Chase, now: datetime
    ) -> tuple[QuoteStatus, AgentRunState, str]:
        quote = self._quotes.require(session, quote_id)
        if quote.status is not QuoteStatus.AWAITING_SUPPLIER:
            # A second chase on a quotation already awaiting one is not a state
            # change, and spec §3.4 has no AWAITING_SUPPLIER -> AWAITING_SUPPLIER
            # edge. Prompt 27 has to make the same distinction.
            self._quotes.transition(
                session, quote_id, QuoteStatus.AWAITING_SUPPLIER, reason="chasing the supplier"
            )
        run = self._runs.increment_round(session, quote_id)
        self._runs.set_outstanding_fields(session, quote_id, action.fields)
        self._runs.set_last_action(session, quote_id, "CHASE")
        self._runs.set_next_wake(
            session,
            quote_id,
            next_wake_after(
                now=now,
                deadline=run.deadline_virtual,
                chase_interval_hours=self._settings.agent.chase_interval_hours,
            ),
        )
        return QuoteStatus.AWAITING_SUPPLIER, AgentRunState.ACTIVE, "CHASE"

    def _escalate(
        self, session: Session, quote_id: UUID, action: Escalate
    ) -> tuple[QuoteStatus, AgentRunState, str]:
        self._quotes.transition(
            session,
            quote_id,
            QuoteStatus.IN_REVIEW,
            reason=action.reason.value,
            payload={"action": "ESCALATE"},
        )
        self._runs.set_state(session, quote_id, AgentRunState.ESCALATED)
        self._runs.set_last_action(session, quote_id, f"ESCALATE:{action.reason.value}")
        self._runs.set_next_wake(session, quote_id, None)
        return QuoteStatus.IN_REVIEW, AgentRunState.ESCALATED, "ESCALATE"

    def _abandon(self, session: Session, quote_id: UUID) -> tuple[QuoteStatus, AgentRunState, str]:
        self._quotes.transition(session, quote_id, QuoteStatus.ABANDONED, reason="agent abandoned")
        self._runs.set_state(session, quote_id, AgentRunState.ABANDONED)
        self._runs.set_last_action(session, quote_id, "ABANDON")
        self._runs.set_next_wake(session, quote_id, None)
        return QuoteStatus.ABANDONED, AgentRunState.ABANDONED, "ABANDON"


def _reason_of(action: Chase | Escalate | Abandon) -> str:
    match action:
        case Chase():
            return "fields outstanding, within both budgets"
        case Escalate():
            return action.reason.value
        case Abandon():
            return action.reason


def _latest_decision_id(session: Session, quote_id: UUID) -> UUID:
    row = session.execute(
        select(QuoteEvent.id)
        .where(
            QuoteEvent.quote_id == quote_id,
            QuoteEvent.event_type == QuoteEventType.DECISION.value,
        )
        .order_by(QuoteEvent.created_at_real.desc())
        .limit(1)
    ).scalar_one()
    return row


class RecordingRunner:
    """A :class:`RoundRunner` that records and does nothing else.

    Used where the test is about the sweep rather than about the round, so that
    a claim can be observed without a decision being made about it.
    """

    def __init__(self) -> None:
        self.calls: list[UUID] = []

    def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome:
        self.calls.append(quote_id)
        return RoundOutcome(
            quote_id=quote_id,
            action=Accept(),
            action_name="ACCEPT",
            reason="test double",
            quote_status=QuoteStatus.ASSESSED,
            run_state=AgentRunState.ACTIVE,
            offers_written=0,
            decision_event_id=uuid4(),
            action_event_id=uuid4(),
        )


# --------------------------------------------------------------------------
# scenario construction
# --------------------------------------------------------------------------


def ensure_task_tables(session: Session) -> None:
    """Create ``approval_task`` and ``review_task`` until their migration lands.

    The executor's ``ESCALATE`` branch opens a ``review_task`` (plan.md Prompt
    29), so a scenario that escalates — ``silent`` on the time budget,
    ``evasive_on_price`` on the no-progress rule — reads a table the migrated
    schema does not have yet. AGENT_CONTRACT §6 forbids a build agent from
    authoring an Alembic revision, so the wave that declares a table cannot also
    migrate it; ``checkfirst`` makes this a no-op the moment the integrator's
    revision exists, and the DDL comes from the same metadata that revision is
    generated from, so it cannot diverge from what production will have.
    PostgreSQL DDL is transactional, so the tables leave with the rollback
    fixture.
    """
    connection = session.connection()
    for model in (ApprovalTask, ReviewTask):
        table = model.__table__
        assert isinstance(table, Table)
        table.create(bind=connection, checkfirst=True)


def make_quote(
    session: Session,
    *,
    persona: str,
    lines: Iterable[Mapping[str, Any]],
    seed: int = SCRIPTED_SEED,
    clock: VirtualClock | None = None,
) -> Quote:
    """An ``ASSESSED`` quotation from a supplier who answers as ``persona``.

    Walked to ``ASSESSED`` through ``transition`` rather than assigned, because
    that is the only writer of the status column and because it is where the
    pipeline leaves a quotation.
    """
    repository = QuoteRepository(clock or VirtualClock(NOW))
    supplier = Supplier(
        name=f"Simulated {persona}",
        email=f"quotes+{uuid4().hex[:8]}@example.test",
        is_approved=True,
        persona=persona,
        persona_seed=seed,
    )
    session.add(supplier)
    session.flush()

    quote = repository.create(
        session,
        NewQuote(
            supplier_id=supplier.id,
            source_type="pdf",
            source_uri="file:///corpus/scripted.pdf",
            raw_text="a quotation",
            received_at=NOW,
        ),
    )
    for index, fields in enumerate(lines, start=1):
        session.add(QuoteLine(quote_id=quote.id, line_no=index, **dict(fields)))
    session.flush()
    repository.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="extracted")
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    return quote


class Scenario:
    """A quotation, a scheduler wired to the recorded conversations, and a driver."""

    def __init__(
        self,
        session: Session,
        settings: Settings,
        *,
        persona: str,
        lines: Iterable[Mapping[str, Any]],
        max_iterations: int = 20,
    ) -> None:
        self.settings = settings
        self.clock = VirtualClock(NOW)
        ensure_task_tables(session)
        self.quote = make_quote(session, persona=persona, lines=lines, clock=self.clock)
        self.chases = ScriptedChases()
        self.merge = MergeStandIn(settings=settings, quotes=QuoteRepository(self.clock))
        self.source = build_conversation_source(settings, directory=conversations_dir(settings))
        assert isinstance(self.source, ConversationReplayer), (
            "the suite must replay recorded conversations, never dispatch a model call; "
            f"got {type(self.source).__name__}"
        )
        self.scheduler = Scheduler(
            clock=self.clock,
            settings=settings,
            rounds=StandInRunner(clock=self.clock, settings=settings),
            gateway=SimulatedSupplier(self.source, chases=self.chases, ingest=self.merge),
        )
        self.driver = DemoDriver(
            self.scheduler,
            clock=self.clock,
            max_iterations=max_iterations,
            quote_ids=[self.quote.id],
        )

    def drive(self, session: Session) -> DemoResult:
        return self.driver.run(session, start=[self.quote.id])

    def run(self, session: Session) -> AgentRun:
        session.expire_all()
        return AgentRunRepository().require(session, self.quote.id)

    def status(self, session: Session) -> QuoteStatus:
        session.expire_all()
        return QuoteRepository(self.clock).require(session, self.quote.id).status


def escalation_reasons(result: DemoResult) -> list[str]:
    return [
        outcome.round.action.reason.value
        for outcome in result.outcomes
        if isinstance(outcome.round.action, Escalate)
    ]


# --------------------------------------------------------------------------
# next_wake_after — pure, no database
# --------------------------------------------------------------------------


class TestNextWakeAfter:
    def test_one_chase_interval_when_the_deadline_is_far_away(self) -> None:
        assert next_wake_after(
            now=NOW, deadline=NOW + timedelta(hours=500), chase_interval_hours=48
        ) == NOW + timedelta(hours=48)

    def test_capped_at_the_deadline_when_it_falls_inside_the_interval(self) -> None:
        # Without this the time budget fires up to one chase interval late — or
        # never, if the run would have resolved first. spec §4.3 rule 5.
        deadline = NOW + timedelta(hours=6)
        assert next_wake_after(now=NOW, deadline=deadline, chase_interval_hours=48) == deadline

    @pytest.mark.parametrize("hours_ago", [0, 1, 400])
    def test_a_deadline_already_reached_is_not_scheduled(self, hours_ago: int) -> None:
        # A wake at or before now is a run that is due the instant it is claimed,
        # which is an infinite sweep. The past deadline is ignored and the
        # ordinary interval applies; the next round is what ends the run.
        when = next_wake_after(
            now=NOW, deadline=NOW - timedelta(hours=hours_ago), chase_interval_hours=48
        )
        assert when > NOW
        assert when == NOW + timedelta(hours=48)


# --------------------------------------------------------------------------
# the Celery app
# --------------------------------------------------------------------------


class TestCeleryApp:
    def test_broker_and_backend_come_from_settings(self, settings: Settings) -> None:
        app = build_celery_app(settings)
        assert app.conf.broker_url == settings.redis.url
        assert app.conf.result_backend == settings.redis.url

    def test_the_beat_schedule_holds_the_sweep(self, settings: Settings) -> None:
        app = build_celery_app(settings)
        entry = app.conf.beat_schedule[BEAT_ENTRY_NAME]
        assert entry["task"] == TICK_TASK_NAME
        assert entry["schedule"] == DEFAULT_TICK_SECONDS

    def test_both_tasks_are_registered(self, settings: Settings) -> None:
        app = build_celery_app(settings)
        assert TICK_TASK_NAME in app.tasks
        assert RUN_ROUND_TASK_NAME in app.tasks

    def test_a_round_is_acknowledged_late_and_never_prefetched(self, settings: Settings) -> None:
        # A round writes offers and moves a status: it is not idempotent, so the
        # message must not be acked before the work finishes, and a worker must
        # not hold wakes it has claimed nothing for.
        app = build_celery_app(settings)
        assert app.conf.task_acks_late is True
        assert app.conf.worker_prefetch_multiplier == 1

    def test_a_task_in_an_unconfigured_process_says_so(self) -> None:
        install_runtime(None)
        with pytest.raises(SchedulerNotConfiguredError, match="install_runtime"):
            current_runtime()

    def test_the_module_attribute_builds_an_app(self) -> None:
        import titrate.orchestration.scheduler as module

        assert module.celery_app.conf.beat_schedule[BEAT_ENTRY_NAME]["task"] == TICK_TASK_NAME
        with pytest.raises(AttributeError):
            module.no_such_attribute  # noqa: B018 - the assertion is the raise


# --------------------------------------------------------------------------
# the sweep
# --------------------------------------------------------------------------


class TestSweep:
    def test_a_run_with_no_wake_is_never_claimed(
        self, db_session: Session, settings: Settings
    ) -> None:
        quote = make_quote(db_session, persona="cooperative", lines=[COMPLETE_LINE])
        AgentRunRepository().start_run(
            db_session, quote.id, clock=VirtualClock(NOW), settings=settings
        )
        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=RecordingRunner())

        # NULL means nothing is scheduled, which is what a terminal run and a
        # run that has never chased both look like.
        assert scheduler.claim(db_session, now=NOW + timedelta(days=365)) == []

    def test_claiming_leases_the_run_forward(self, db_session: Session, settings: Settings) -> None:
        quote = make_quote(db_session, persona="cooperative", lines=[COMPLETE_LINE])
        runs = AgentRunRepository()
        runs.start_run(db_session, quote.id, clock=VirtualClock(NOW), settings=settings)
        runs.set_next_wake(db_session, quote.id, NOW)
        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=RecordingRunner())

        claimed = scheduler.claim(db_session, now=NOW)

        assert [run.quote_id for run in claimed] == [quote.id]
        # A lease, not a cancellation: a round that crashes mid-dispatch must
        # still wake again.
        assert runs.require(db_session, quote.id).next_wake_virtual == NOW + timedelta(
            hours=settings.agent.chase_interval_hours
        )

    def test_a_claimed_run_is_not_due_again_at_the_same_instant(
        self, db_session: Session, settings: Settings
    ) -> None:
        quote = make_quote(db_session, persona="cooperative", lines=[COMPLETE_LINE])
        runs = AgentRunRepository()
        runs.start_run(db_session, quote.id, clock=VirtualClock(NOW), settings=settings)
        runs.set_next_wake(db_session, quote.id, NOW)
        runner = RecordingRunner()
        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=runner)

        first = scheduler.tick(db_session, now=NOW)
        second = scheduler.tick(db_session, now=NOW)

        assert first.claimed == (quote.id,)
        assert second.claimed == ()
        assert runner.calls == [quote.id]

    def test_the_gateway_is_not_asked_before_a_chase_has_gone_out(
        self, db_session: Session, settings: Settings
    ) -> None:
        # An ASSESSED quotation has been written to by nobody. Asking the
        # supplier for an answer would invent a reply to a chase never sent.
        scenario = Scenario(db_session, settings, persona="cooperative", lines=[COMPLETE_LINE])
        outcome = scenario.scheduler.wake(db_session, scenario.quote.id)

        assert outcome.reply is None
        assert scenario.chases.asked == []
        assert isinstance(outcome.round.action, Accept)


class TestDocumentFor:
    def test_the_document_carries_every_extracted_column(
        self, db_session: Session, settings: Settings
    ) -> None:
        quote = make_quote(db_session, persona="cooperative", lines=[without("shelf_life_months")])

        document = document_for(db_session, quote.id)

        assert len(document.lines) == 1
        line = document.lines[0]
        assert line.line_no == 1
        assert line.unit_price == Decimal("2.5000")
        assert line.currency == "USD"
        # NULL stays NULL: absence is the signal the whole chase loop runs on.
        assert line.shelf_life_months is None
        assert document.currency == "USD"

    def test_an_unknown_quote_is_an_empty_document(self, db_session: Session) -> None:
        assert document_for(db_session, uuid4()).lines == []


# --------------------------------------------------------------------------
# the four persona scenarios
# --------------------------------------------------------------------------


class TestSilentPersona:
    def test_the_time_budget_expires_with_no_wall_clock_waiting(
        self, db_session: Session, settings: Settings
    ) -> None:
        # 72 virtual hours of budget against a 48-hour chase interval: the third
        # wake lands on the deadline with round 2 of 3 spent, so the run cannot
        # reach the round budget first. The two are different failures and the
        # assertion below on round_no is what tells them apart.
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=72),
            persona="silent",
            lines=[without("shelf_life_months")],
        )

        started = time.perf_counter()
        result = scenario.drive(db_session)
        wall = time.perf_counter() - started

        run = scenario.run(db_session)
        assert run.state == AgentRunState.ESCALATED.value
        assert scenario.status(db_session) is QuoteStatus.IN_REVIEW
        assert escalation_reasons(result) == [EscalationReason.TIME_BUDGET_EXHAUSTED.value]
        # Not the round budget. If these were equal the assertion above would
        # pass for the wrong reason.
        assert run.round_no < run.rounds_budget

        # Three virtual days simulated. The wall clock is the claim being made:
        # a scenario that actually waited would take 72 hours.
        assert result.ended_virtual - result.started_virtual >= timedelta(hours=72)
        assert wall < 5.0, f"the silent scenario took {wall:.2f}s of real time"
        assert result.wall_seconds < 5.0

    def test_silence_is_never_merged_and_never_counted_as_no_progress(
        self, db_session: Session, settings: Settings
    ) -> None:
        # spec §5.2 gives silence and an unhelpful reply two personas because
        # they are two failures. Counting a silence against
        # consecutive_no_progress would make `silent` escalate as
        # SUPPLIER_UNRESPONSIVE and the time budget would never be reached.
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=72),
            persona="silent",
            lines=[without("shelf_life_months")],
        )

        result = scenario.drive(db_session)

        assert scenario.merge.merged == []
        assert scenario.run(db_session).consecutive_no_progress == 0
        assert all(
            isinstance(outcome.reply, Silence)
            for outcome in result.outcomes
            if outcome.reply is not None
        )


class TestCooperativePersona:
    def test_it_resolves_in_one_chase(self, db_session: Session, settings: Settings) -> None:
        scenario = Scenario(
            db_session, settings, persona="cooperative", lines=[without("shelf_life_months")]
        )

        result = scenario.drive(db_session)

        run = scenario.run(db_session)
        assert run.round_no == 1
        assert run.state == AgentRunState.RESOLVED.value
        assert run.last_action == "ACCEPT"
        assert scenario.status(db_session) is QuoteStatus.ACCEPTED
        assert (1, "shelf_life_months") in scenario.merge.merged
        # The offer is the real executor's ACCEPT branch, reached through the
        # scheduler rather than called directly.
        assert sum(outcome.round.offers_written for outcome in result.outcomes) == 1
        # And the run is unschedulable afterwards, so the sweep can never pick
        # it up again however far a demo fast-forwards.
        assert run.next_wake_virtual is None


class TestPartialPersona:
    def test_it_resolves_across_several_rounds_inside_the_budgets(
        self, db_session: Session, settings: Settings
    ) -> None:
        # Two outstanding fields, and `partial` answers a subset per round: round
        # 1 gives shelf life, round 2 restates values already held (no progress),
        # round 3 gives the delivery terms.
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=480),
            persona="partial",
            lines=[without("shelf_life_months", "incoterm")],
        )

        result = scenario.drive(db_session)

        run = scenario.run(db_session)
        assert run.state == AgentRunState.RESOLVED.value
        assert scenario.status(db_session) is QuoteStatus.ACCEPTED
        assert 1 < run.round_no <= run.rounds_budget
        assert result.ended_virtual < NOW + timedelta(hours=480)
        assert {field for _, field in scenario.merge.merged} >= {
            "shelf_life_months",
            "incoterm",
        }
        assert escalation_reasons(result) == []

    def test_a_round_that_supplies_nothing_new_does_not_stop_the_loop(
        self, db_session: Session, settings: Settings
    ) -> None:
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=480),
            persona="partial",
            lines=[without("shelf_life_months", "incoterm")],
        )

        scenario.drive(db_session)

        # The streak was broken by round 3's delivery terms rather than run to
        # the limit — which is the difference between `partial` and
        # `evasive_on_price`.
        assert scenario.run(db_session).consecutive_no_progress == 0


class TestEvasiveOnPricePersona:
    def test_the_no_progress_rule_fires_before_either_budget(
        self, db_session: Session, settings: Settings
    ) -> None:
        # The one outstanding field is the one this persona will never state.
        # The time budget is set far out on purpose: TIME_BUDGET_EXHAUSTED takes
        # precedence over SUPPLIER_UNRESPONSIVE (spec §4.3 rules 5 and 6), so a
        # scenario that let the clock run would prove the wrong rule.
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=480),
            persona="evasive_on_price",
            lines=[without("unit_price")],
        )

        result = scenario.drive(db_session)

        run = scenario.run(db_session)
        assert escalation_reasons(result) == [EscalationReason.SUPPLIER_UNRESPONSIVE.value]
        assert run.state == AgentRunState.ESCALATED.value
        assert scenario.status(db_session) is QuoteStatus.IN_REVIEW

        # The two failure modes this test exists to keep apart. Neither budget
        # was reached: the rounds were still available and the deadline was days
        # away, so the escalation can only be spec §4.3 rule 6.
        assert run.round_no < run.rounds_budget
        assert result.ended_virtual < NOW + timedelta(hours=480)
        assert run.consecutive_no_progress >= settings.agent.no_progress_limit

    def test_answering_a_field_nobody_asked_for_is_not_progress(
        self, db_session: Session, settings: Settings
    ) -> None:
        # Round 1 supplies a lead time. lead_time_days is in the schema and is
        # never chased for (NEVER_OUTSTANDING, spec §3.5), so merging it is a
        # change to the row and not progress against the outstanding set. A merge
        # that counted it would reset the streak every round and rule 6 would be
        # unreachable for this persona.
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=480),
            persona="evasive_on_price",
            lines=[without("unit_price")],
        )

        scenario.drive(db_session)

        assert (1, "lead_time_days") in scenario.merge.merged
        assert "unit_price" not in {field for _, field in scenario.merge.merged}


# --------------------------------------------------------------------------
# the demo driver
# --------------------------------------------------------------------------


class TestDemoDriver:
    def test_the_iteration_cap_is_reported_when_hit(
        self, db_session: Session, settings: Settings, caplog: pytest.LogCaptureFixture
    ) -> None:
        scenario = Scenario(
            db_session,
            tuned(settings, time_budget_hours=480),
            persona="silent",
            lines=[without("shelf_life_months")],
            max_iterations=1,
        )

        with caplog.at_level(logging.WARNING, logger="titrate.orchestration.demo_driver"):
            result = scenario.drive(db_session)

        assert result.cap_hit is True
        assert result.iterations == result.max_iterations == 1
        assert result.still_active == (scenario.quote.id,)
        # Reported twice over: a flag for a caller that checks, and a warning
        # naming the runs for a human reading a log. A cap that is hit silently
        # is the bug it exists to surface.
        warnings = [record.getMessage() for record in caplog.records]
        assert any("iteration cap" in message for message in warnings)
        assert any(str(scenario.quote.id) in message for message in warnings)
        assert "CAP HIT" in result.summary()

    def test_a_settled_scenario_does_not_report_a_cap(
        self, db_session: Session, settings: Settings
    ) -> None:
        scenario = Scenario(
            db_session, settings, persona="cooperative", lines=[without("shelf_life_months")]
        )

        result = scenario.drive(db_session)

        assert result.cap_hit is False
        assert result.still_active == ()
        assert result.iterations < result.max_iterations
        assert "settled" in result.summary()

    def test_it_refuses_a_cap_below_one(self, db_session: Session, settings: Settings) -> None:
        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=RecordingRunner())
        with pytest.raises(ValueError, match="max_iterations"):
            DemoDriver(scheduler, clock=VirtualClock(NOW), max_iterations=0)

    def test_it_is_scoped_to_the_quotes_it_was_given(
        self, db_session: Session, settings: Settings
    ) -> None:
        # A demo of one quotation must not be steered — or stopped — by a run
        # belonging to something else in the same database.
        mine = Scenario(
            db_session, settings, persona="cooperative", lines=[without("shelf_life_months")]
        )
        other = make_quote(db_session, persona="silent", lines=[without("shelf_life_months")])
        runs = AgentRunRepository()
        runs.start_run(db_session, other.id, clock=VirtualClock(NOW), settings=settings)
        runs.set_next_wake(db_session, other.id, NOW + timedelta(days=3650))

        result = mine.drive(db_session)

        assert result.cap_hit is False
        assert mine.status(db_session) is QuoteStatus.ACCEPTED
        # The far-future run is still there and was never woken.
        assert runs.require(db_session, other.id).state == AgentRunState.ACTIVE.value


# --------------------------------------------------------------------------
# SKIP LOCKED, with two real sessions
# --------------------------------------------------------------------------


@pytest.fixture
def committed_run(db_engine: Engine, settings: Settings) -> Any:
    """A quotation and a due ``agent_run``, **committed** and cleaned up after.

    The rollback fixture cannot be used here: two workers on one connection
    inside one transaction are not two workers, and ``FOR UPDATE SKIP LOCKED``
    has nothing to skip when both statements belong to the same transaction. So
    this writes for real and deletes what it wrote, in foreign-key order.
    """
    with Session(db_engine, expire_on_commit=False) as setup:
        quote = make_quote(setup, persona="silent", lines=[without("shelf_life_months")])
        runs = AgentRunRepository()
        runs.start_run(setup, quote.id, clock=VirtualClock(NOW), settings=settings)
        runs.set_next_wake(setup, quote.id, NOW)
        setup.commit()
        quote_id, supplier_id = quote.id, quote.supplier_id

    try:
        yield quote_id
    finally:
        with Session(db_engine) as cleanup:
            for table in ("offer", "quote_event", "risk_finding", "quote_line", "agent_run"):
                cleanup.execute(
                    text(f"DELETE FROM {table} WHERE quote_id = :quote_id"),
                    {"quote_id": quote_id},
                )
            cleanup.execute(text("DELETE FROM quote WHERE id = :id"), {"id": quote_id})
            cleanup.execute(text("DELETE FROM supplier WHERE id = :id"), {"id": supplier_id})
            cleanup.commit()


class TestSkipLocked:
    def test_two_workers_cannot_serve_the_same_wake(
        self, db_engine: Engine, settings: Settings, committed_run: UUID
    ) -> None:
        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=RecordingRunner())

        with Session(db_engine) as worker_a, Session(db_engine) as worker_b:
            claimed_a = scheduler.claim(worker_a, now=NOW)
            assert [run.quote_id for run in claimed_a] == [committed_run]

            # A holds the row lock and has not committed. SKIP LOCKED means B
            # returns immediately with nothing rather than blocking behind a
            # peer while other runs go unserved.
            assert scheduler.claim(worker_b, now=NOW) == []

            worker_a.commit()

            # And the claim outlives the lock. This is the half a lock alone
            # cannot buy: run_round commits twice on its own, so by the time the
            # round is finished the row is unlocked — the committed lease is what
            # stops the next worker taking the wake again.
            assert scheduler.claim(worker_b, now=NOW) == []
            worker_b.rollback()

    def test_a_tick_commits_its_claim_before_the_round_runs(
        self, db_engine: Engine, settings: Settings, committed_run: UUID
    ) -> None:
        observed: list[datetime | None] = []

        class ObservingRunner(RecordingRunner):
            def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome:
                # Read through a *different* connection: what a second worker
                # would see at the moment this round is running.
                with Session(db_engine) as peer:
                    observed.append(
                        peer.execute(
                            select(AgentRun.next_wake_virtual).where(AgentRun.quote_id == quote_id)
                        ).scalar_one()
                    )
                return super().run_round(session, quote_id)

        scheduler = Scheduler(clock=VirtualClock(NOW), settings=settings, rounds=ObservingRunner())
        with Session(db_engine) as worker:
            scheduler.tick(worker, now=NOW)

        assert observed == [NOW + timedelta(hours=settings.agent.chase_interval_hours)]


# --------------------------------------------------------------------------
# the replay guard
# --------------------------------------------------------------------------


def test_the_conversations_replay_and_dispatch_nothing(settings: Settings) -> None:
    """The scenarios above are free. Assert it rather than assume it."""
    source = build_conversation_source(settings, directory=conversations_dir(settings))
    assert isinstance(source, ConversationReplayer)
    assert not hasattr(source, "_llm")
    for persona in ("silent", "cooperative", "partial", "evasive_on_price"):
        conversation = source.conversation(persona, SCRIPTED_SEED)
        assert conversation is not None, f"no recording for {persona}/{SCRIPTED_SEED}"
        assert conversation.rounds == len(SCRIPTED_CHASES)


def test_utc_epoch_is_what_the_scenarios_start_from() -> None:
    assert NOW.tzinfo is UTC

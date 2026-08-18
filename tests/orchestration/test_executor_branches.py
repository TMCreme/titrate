"""The three branches Prompt 29 closes, and reply ingestion — spec §4.4, §4.6, §9.1.

Real PostgreSQL throughout, because every property here is about rows: an
approval task that exists exactly once, a review task carrying the reviewer's
case, a risk finding written in the same evaluation as the rules', and a status
that only ever moves along an edge spec §3.4 draws.

**No model call is made and none can be.** The ``CHASE`` branch takes its drafter
as a collaborator (:class:`~titrate.orchestration.executor.Drafter`), so every
test here scripts one. That is not a stand-in for a missing fixture: the
recorded drafts in ``fixtures/llm/drafting/`` were recorded against
``scripted_quote()`` with an outstanding set containing ``lead_time_days``, which
``state_builder.NEVER_OUTSTANDING`` means ``build_state`` can never produce — so
no end-to-end round can replay them, and recording a fourth was out of budget.
What the executor owes the drafter is *arguments*, and the assertions here are on
those: the document, the supplier, the outstanding map, the round number and the
thread. What the drafter owes the executor is a ``ChaseDraft`` or a
``DraftGuardFailure``, and ``tests/orchestration/test_drafting.py`` is where the
real model is held to that.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Table, select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.decision.agent_types import Abandon, Chase, Escalate, EscalationReason
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.agent_run_model import AgentRunState
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.domain.schemas import QuoteDocument
from titrate.domain.task_models import ApprovalStatus, ApprovalTask, ReviewStatus, ReviewTask
from titrate.infra.clock import VirtualClock
from titrate.infra.config import Settings
from titrate.infra.llm.base import ModelCall
from titrate.orchestration import executor as executor_module
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.drafting import (
    CHASE_FIELD_ASKS,
    ChaseDraft,
    DraftGuardFailure,
    DraftOutcome,
    GuardFinding,
    SupplierContact,
)
from titrate.orchestration.executor import (
    AgentExecutor,
    ApprovalTaskNotFound,
    DrafterNotConfiguredError,
    RoundOutcome,
)
from titrate.orchestration.scheduler import ChaseSource, ReplyIngestor, RoundRunner
from titrate.simulation.messages import Message, MessageRole, SuppliedField, SupplierReply

NOW = VIRTUAL_EPOCH

# A line answered on every field spec §3.5 requires. Values are deliberately
# unrepeated so a column carrying the wrong line's value is visible rather than
# plausible.
COMPLETE_LINE: dict[str, Any] = {
    "product_text": "amoxicillin 500 mg capsule",
    "inn": "amoxicillin",
    "strength_value": Decimal("500"),
    "strength_unit": "mg",
    "dosage_form": "capsule",
    "pack_size": 100,
    "quantity": 5_000,
    "unit_price": Decimal("1.2345"),
    "currency": "EUR",
    "incoterm": "CIF",
    "lead_time_days": 45,
    "shelf_life_months": 36,
    "confidence": Decimal("0.900"),
}

RAW_TEXT = (
    "Kigali Pharma Distribution Ltd — quotation Q-2026-0184\n"
    "Dear buyer, we are pleased to quote as follows.\n"
    "1. amoxicillin 500 mg capsule, pack of 100, 5,000 packs, EUR 1.2345 each, CIF.\n"
    "Payment 30 days net. This quotation is valid for two weeks.\n"
)


# --------------------------------------------------------------------- scaffolding


@pytest.fixture
def task_tables(db_session: Session) -> None:
    """Create ``approval_task`` and ``review_task`` until their migration lands.

    AGENT_CONTRACT §6 forbids a build agent from authoring an Alembic revision,
    so the wave that declares a table cannot also migrate it. ``checkfirst``
    makes this a no-op the moment the integrator's revision exists, and the DDL
    comes from the same metadata that revision is generated from — so it cannot
    diverge from what production will have. PostgreSQL DDL is transactional, so
    the tables leave with the fixture's rollback.
    """
    connection = db_session.connection()
    for model in (ApprovalTask, ReviewTask):
        table = model.__table__
        assert isinstance(table, Table)
        table.create(bind=connection, checkfirst=True)


def _model_call(cost: str = "0.005346") -> ModelCall:
    return ModelCall(
        prompt_tokens=673,
        completion_tokens=221,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal(cost),
        latency_ms=900,
        model_id="claude-sonnet-5",
        purpose="drafting",
    )


def _body_for(outstanding: dict[int, frozenset[str]], round_no: int) -> str:
    """A plausible chase, phrased with the drafter's own field vocabulary.

    Built from ``CHASE_FIELD_ASKS`` rather than hand-written prose so that a test
    reading the body back sees the same cues the simulator parses (seam 3 of
    WAVE_5_REPORT §7.1). It states no number, which is what the guard the real
    drafter runs would insist on.
    """
    asks = ", ".join(
        CHASE_FIELD_ASKS[name] for names in outstanding.values() for name in sorted(names)
    )
    return (
        "Dear Sir or Madam,\n\n"
        f"Thank you for your quotation. Could you please confirm {asks}?\n\n"
        f"Kind regards,\nAxmed Procurement (follow-up {round_no})"
    )


def _draft_for(outstanding: dict[int, frozenset[str]], round_no: int, **kwargs: Any) -> ChaseDraft:
    return ChaseDraft(
        subject=f"Follow-up: outstanding details (round {round_no})",
        body=_body_for(outstanding, round_no),
        outstanding_fields=outstanding,
        model_call=kwargs.pop("model_call", _model_call()),
        round_no=round_no,
        **kwargs,
    )


def _guard_failure(outstanding: dict[int, frozenset[str]], round_no: int) -> DraftGuardFailure:
    findings = (
        GuardFinding(
            code="lead_time_invented", token="14", context="we would need it within 14 days"
        ),
    )
    return DraftGuardFailure(
        escalation=Escalate(
            EscalationReason.DRAFT_GUARD_FAILED,
            {
                "round_no": round_no,
                "attempts": 2,
                "outstanding_fields": {
                    str(line_no): sorted(names) for line_no, names in outstanding.items()
                },
                "findings": [finding.to_dict() for finding in findings],
            },
        ),
        rejected_bodies=("Subject: x\n\nwithin 14 days", "Subject: x\n\nwithin 14 days"),
        findings=findings,
        calls=(_model_call(), _model_call()),
        outstanding_fields=outstanding,
    )


@dataclass(frozen=True, slots=True)
class DraftRequest:
    """Exactly what the executor asked the drafter for. Plain data, not a mock record."""

    quote: QuoteDocument
    supplier: SupplierContact | str
    outstanding_fields: dict[int, frozenset[str]]
    round_no: int
    history: tuple[Message, ...]


class ScriptedDrafter:
    """Returns prepared outcomes in order and records every request it was given.

    Satisfies :class:`~titrate.orchestration.executor.Drafter` structurally. With
    no script it produces a clean draft for whatever was asked, which is the
    ordinary case; a test that cares about the guard failure hands one in.
    """

    def __init__(self, *outcomes: DraftOutcome) -> None:
        self._outcomes = list(outcomes)
        self.requests: list[DraftRequest] = []

    async def draft(
        self,
        *,
        quote: QuoteDocument,
        supplier: SupplierContact | str,
        outstanding_fields: Any,
        round_no: int,
        history: Any = (),
    ) -> DraftOutcome:
        frozen = {int(k): frozenset(v) for k, v in dict(outstanding_fields).items()}
        self.requests.append(
            DraftRequest(
                quote=quote,
                supplier=supplier,
                outstanding_fields=frozen,
                round_no=round_no,
                history=tuple(history),
            )
        )
        if self._outcomes:
            return self._outcomes.pop(0)
        return _draft_for(frozen, round_no)

    @property
    def call_count(self) -> int:
        return len(self.requests)


def _supplier(session: Session, *, approved: bool = True) -> Supplier:
    supplier = Supplier(
        name="Kigali Pharma Distribution Ltd",
        email=f"quotes+{uuid4().hex[:8]}@kigalipharma.example",
        is_approved=approved,
        persona=PersonaName.COOPERATIVE.value,
        persona_seed=20260817,
    )
    session.add(supplier)
    session.flush()
    return supplier


def _product(session: Session) -> CatalogueProduct:
    product = CatalogueProduct(
        inn="amoxicillin",
        inn_normalised="amoxicillin",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form="capsule",
    )
    session.add(product)
    session.flush()
    return product


def _quote(
    session: Session,
    *,
    lines: list[dict[str, Any]] | None = None,
    status: QuoteStatus = QuoteStatus.ASSESSED,
    extraction_failed: bool = False,
) -> Quote:
    """A quotation at ``status``, walked there through ``transition`` and nowhere else.

    Lines are matched to a catalogue product on purpose: an unmatched line trips
    ``PRODUCT_NOT_IN_CATALOGUE``, which is blocking, and every re-evaluation
    after a merge would then escalate for a reason no test here is about.
    """
    repository = QuoteRepository(VirtualClock(NOW))
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=_supplier(session).id,
            source_type="pdf",
            source_uri="file:///corpus/quote.pdf",
            raw_text=RAW_TEXT,
            received_at=NOW,
        ),
    )
    quote.extraction_failed_after_repair = extraction_failed
    product = _product(session)
    for index, fields in enumerate(lines if lines is not None else [COMPLETE_LINE], start=1):
        session.add(
            QuoteLine(
                quote_id=quote.id,
                line_no=index,
                matched_product_id=product.id,
                match_tier="exact",
                **fields,
            )
        )
    session.flush()
    if status is QuoteStatus.RECEIVED:
        return quote
    repository.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="extracted")
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    if status is QuoteStatus.AWAITING_SUPPLIER:
        repository.transition(session, quote.id, QuoteStatus.AWAITING_SUPPLIER, reason="chased")
    return quote


def _executor(
    settings: Settings,
    clock: VirtualClock | None = None,
    drafter: ScriptedDrafter | None = None,
) -> AgentExecutor:
    return AgentExecutor(
        clock=clock or VirtualClock(NOW),
        settings=settings,
        drafter=drafter if drafter is not None else ScriptedDrafter(),
    )


def _reply(
    *,
    round_no: int = 1,
    supplied: tuple[SuppliedField, ...] = (),
    body: str = "Thank you for chasing. Please see our answer below.",
) -> SupplierReply:
    return SupplierReply(
        persona=PersonaName.COOPERATIVE,
        seed=20260817,
        round_no=round_no,
        body=body,
        supplied=supplied,
    )


def _events(session: Session, quote_id: UUID, *types: QuoteEventType) -> list[QuoteEvent]:
    stmt = select(QuoteEvent).where(QuoteEvent.quote_id == quote_id)
    if types:
        stmt = stmt.where(QuoteEvent.event_type.in_([t.value for t in types]))
    return list(session.execute(stmt.order_by(QuoteEvent.created_at_real)).scalars())


def _approval_tasks(session: Session, quote_id: UUID) -> list[ApprovalTask]:
    return list(
        session.execute(
            select(ApprovalTask)
            .where(ApprovalTask.quote_id == quote_id)
            .order_by(ApprovalTask.round_no)
        ).scalars()
    )


def _review_tasks(session: Session, quote_id: UUID) -> list[ReviewTask]:
    return list(
        session.execute(
            select(ReviewTask)
            .where(ReviewTask.quote_id == quote_id)
            .order_by(ReviewTask.created_at_virtual)
        ).scalars()
    )


def _findings(session: Session, quote_id: UUID) -> list[RiskFindingRow]:
    return list(
        session.execute(select(RiskFindingRow).where(RiskFindingRow.quote_id == quote_id)).scalars()
    )


def _line(session: Session, quote_id: UUID, line_no: int = 1) -> QuoteLine:
    return session.execute(
        select(QuoteLine).where(QuoteLine.quote_id == quote_id, QuoteLine.line_no == line_no)
    ).scalar_one()


def _blocking(line_id: UUID) -> RiskReport:
    return RiskReport(
        (
            RiskFinding(
                rule_code=str(RuleCode.PRICE_OUTSIDE_BAND),
                severity=Severity.BLOCKING,
                line_id=line_id,
                observed_value="EUR 1.2345",
                expected_bound="EUR 0.7464 - EUR 0.9000",
                message="unit price outside the trailing band",
            ),
        )
    )


def _advisory(line_id: UUID) -> RiskReport:
    return RiskReport(
        (
            RiskFinding(
                rule_code=str(RuleCode.LEAD_TIME_EXCESSIVE),
                severity=Severity.ADVISORY,
                line_id=line_id,
                observed_value="240 days",
                expected_bound="at most 180 days",
                message="lead time beyond the configured maximum",
            ),
        )
    )


# ==========================================================================
# CHASE — and the fact that it cannot send
# ==========================================================================


class TestChase:
    def test_a_chase_creates_exactly_one_approval_task(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])

        outcome = _executor(settings).run_round(db_session, quote.id)

        assert isinstance(outcome.action, Chase)
        assert outcome.action_name == "CHASE"
        db_session.expire_all()
        tasks = _approval_tasks(db_session, quote.id)
        assert len(tasks) == 1
        (task,) = tasks
        assert task.id == outcome.approval_task_id
        assert task.status == ApprovalStatus.PENDING.value
        assert task.round_no == 1
        assert task.agent_run_id == AgentRunRepository().require(db_session, quote.id).id
        assert task.draft_subject.strip()
        assert task.draft_body.strip()
        assert task.edited_body is None
        assert task.created_at_virtual == NOW

    def test_a_chase_sends_nothing(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Three assertions, because "nothing was sent" is not one fact. The draft
        # is still PENDING (no approval, so no send is even possible); the trace
        # says so rather than leaving a reader to infer it from an absence; and
        # the branch made exactly one drafting call and no other outbound work.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        drafter = ScriptedDrafter()

        _executor(settings, drafter=drafter).run_round(db_session, quote.id)

        db_session.expire_all()
        (task,) = _approval_tasks(db_session, quote.id)
        assert task.status == ApprovalStatus.PENDING.value
        assert task.decided_at_virtual is None
        assert task.decided_by is None
        assert drafter.call_count == 1

        (action,) = _events(db_session, quote.id, QuoteEventType.ACTION)
        assert action.payload["detail"]["sent"] is False

    def test_the_module_has_no_send_path_at_all(self) -> None:
        """Asserted against the AST, not against the prose that promises it.

        A substring search would pass on the docstring above saying "cannot
        send". What must be absent is a *name*: no transport imported, nothing
        called ``send``, and no branch that marks a draft ``APPROVED``.
        """
        source = Path(executor_module.__file__ or "").read_text(encoding="utf-8")
        tree = ast.parse(source)
        names: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                names.add(node.id)
            elif isinstance(node, ast.Attribute):
                names.add(node.attr)
            elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
                names.add(node.name)
            elif isinstance(node, ast.Import):
                names.update(alias.name.split(".")[0] for alias in node.names)
            elif isinstance(node, ast.ImportFrom):
                names.add((node.module or "").split(".")[0])

        forbidden = {
            "smtplib",
            "email",
            "requests",
            "httpx",
            "urllib",
            "socket",
            "send",
            "sendmail",
            "send_message",
            "send_task",
            "publish",
            "transmit",
        }
        assert names & forbidden == set(), "the executor has acquired a transport"
        # Only a human moves a draft out of PENDING. The rejection path exists
        # here (spec §9.2) precisely because rejecting is not sending.
        assert "ApprovalStatus.APPROVED" not in source

    def test_the_chase_sets_next_wake_to_now_plus_the_interval_on_the_virtual_clock(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        clock = VirtualClock(NOW)
        clock.advance(timedelta(hours=6))
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])

        _executor(settings, clock=clock).run_round(db_session, quote.id)

        db_session.expire_all()
        run = AgentRunRepository().require(db_session, quote.id)
        expected = NOW + timedelta(hours=6 + settings.agent.chase_interval_hours)
        assert run.next_wake_virtual == expected
        # Virtual, not real: the wake is 48 simulated hours after a round that
        # took milliseconds of wall time.
        assert run.next_wake_virtual > datetime(2026, 1, 7, 14, 59, tzinfo=UTC)

    def test_the_wake_is_capped_at_the_deadline_rather_than_overshooting_it(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # The scheduler leases with the same function (next_wake_after). Two
        # different answers would make a chase move a wake the sweep just set,
        # and the cap is what makes spec §4.3 rule 5 fire *at* the deadline.
        clock = VirtualClock(NOW)
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        run = AgentRunRepository().start_run(db_session, quote.id, clock=clock, settings=settings)
        deadline = run.deadline_virtual
        clock.advance(timedelta(hours=settings.agent.time_budget_hours - 1))

        _executor(settings, clock=clock).run_round(db_session, quote.id)

        db_session.expire_all()
        assert AgentRunRepository().require(db_session, quote.id).next_wake_virtual == deadline

    def test_the_round_is_counted_and_the_quote_awaits_the_supplier(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])

        outcome = _executor(settings).run_round(db_session, quote.id)

        assert outcome.quote_status is QuoteStatus.AWAITING_SUPPLIER
        assert outcome.run_state is AgentRunState.ACTIVE
        db_session.expire_all()
        run = AgentRunRepository().require(db_session, quote.id)
        assert run.round_no == 1
        assert run.last_action == "CHASE"
        assert run.outstanding_fields == {"1": ["unit_price"]}
        assert QuoteRepository(VirtualClock(NOW)).require(db_session, quote.id).status is (
            QuoteStatus.AWAITING_SUPPLIER
        )

    def test_a_second_chase_does_not_transition_a_quote_that_already_awaits_one(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Spec §3.4 draws no AWAITING_SUPPLIER -> AWAITING_SUPPLIER edge, and
        # every chase after a silence starts from that status. An unconditional
        # transition would raise InvalidTransition on every silent supplier.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)

        agent.run_round(db_session, quote.id)
        outcome = agent.run_round(db_session, quote.id)

        assert outcome.action_name == "CHASE"
        db_session.expire_all()
        assert AgentRunRepository().require(db_session, quote.id).round_no == 2
        assert len(_approval_tasks(db_session, quote.id)) == 2
        awaiting = [
            event
            for event in _events(db_session, quote.id, QuoteEventType.STATE_CHANGE)
            if event.payload["to"] == QuoteStatus.AWAITING_SUPPLIER.value
        ]
        assert len(awaiting) == 1

    def test_the_task_records_every_call_the_draft_cost_including_a_regeneration(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # A regenerated draft that reported only the accepted call would
        # under-report its own spend by half, exactly when the agent had the
        # most trouble writing it.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        draft = _draft_for(
            {1: frozenset({"unit_price"})},
            1,
            model_call=_model_call("0.006210"),
            discarded_calls=(_model_call("0.004431"),),
        )

        _executor(settings, drafter=ScriptedDrafter(draft)).run_round(db_session, quote.id)

        db_session.expire_all()
        (task,) = _approval_tasks(db_session, quote.id)
        assert task.cost_usd == Decimal("0.010641")

    def test_the_task_records_what_the_chase_asks_for(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "currency": None}, COMPLETE_LINE],
        )

        _executor(settings).run_round(db_session, quote.id)

        db_session.expire_all()
        (task,) = _approval_tasks(db_session, quote.id)
        assert task.outstanding_fields == {"1": ["currency", "unit_price"]}

    def test_the_drafter_is_given_the_document_the_supplier_sent(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        drafter = ScriptedDrafter()

        _executor(settings, drafter=drafter).run_round(db_session, quote.id)

        (request,) = drafter.requests
        assert request.round_no == 1
        assert request.supplier == SupplierContact(name="Kigali Pharma Distribution Ltd")
        assert request.outstanding_fields == {1: frozenset({"unit_price"})}
        assert [line.line_no for line in request.quote.lines] == [1]
        assert request.quote.lines[0].inn == "amoxicillin"
        # The price the supplier did not state is absent, not zero: the drafter
        # is never told a value it could restate (spec §4.5).
        assert request.quote.lines[0].unit_price is None

    def test_the_second_chase_is_drafted_against_the_thread_so_far(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        drafter = ScriptedDrafter()
        agent = _executor(settings, drafter=drafter)

        agent.run_round(db_session, quote.id)
        agent.ingest_reply(
            db_session,
            quote.id,
            _reply(body="Sorry, still checking with our factory.", round_no=1),
            received_at=NOW + timedelta(hours=48),
        )
        agent.run_round(db_session, quote.id)

        assert drafter.requests[0].history == ()
        history = drafter.requests[1].history
        assert [(m.role, m.round_no) for m in history] == [
            (MessageRole.AGENT, 1),
            (MessageRole.SUPPLIER, 1),
        ]
        assert history[1].body == "Sorry, still checking with our factory."

    def test_a_draft_that_fails_the_guard_creates_no_approval_task_and_escalates(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Asking a human to approve a draft the guard rejected is asking them to
        # launder it, so the branch produces no approval task at all.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        failure = _guard_failure({1: frozenset({"unit_price"})}, 1)

        outcome = _executor(settings, drafter=ScriptedDrafter(failure)).run_round(
            db_session, quote.id
        )

        assert outcome.action_name == "CHASE"
        assert outcome.quote_status is QuoteStatus.IN_REVIEW
        assert outcome.run_state is AgentRunState.ESCALATED
        assert outcome.approval_task_id is None
        db_session.expire_all()
        assert _approval_tasks(db_session, quote.id) == []
        (task,) = _review_tasks(db_session, quote.id)
        assert task.reason_code == EscalationReason.DRAFT_GUARD_FAILED.value
        # The round was not counted and no wake was set: nothing went out.
        run = AgentRunRepository().require(db_session, quote.id)
        assert run.round_no == 0
        assert run.next_wake_virtual is None
        (action,) = _events(db_session, quote.id, QuoteEventType.ACTION)
        assert action.payload["detail"]["escalated_from"] == "CHASE"

    def test_an_executor_with_no_drafter_refuses_to_chase_and_says_why(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = AgentExecutor(clock=VirtualClock(NOW), settings=settings)

        with pytest.raises(DrafterNotConfiguredError, match="drafter"):
            agent.run_round(db_session, quote.id)

        db_session.expire_all()
        # The decision survives the refusal, which is the whole point of spec
        # §4.4 step 3: an unexecutable round is still a readable one.
        (decision,) = _events(db_session, quote.id, QuoteEventType.DECISION)
        assert decision.payload["action"] == "CHASE"
        assert _approval_tasks(db_session, quote.id) == []
        assert QuoteRepository(VirtualClock(NOW)).require(db_session, quote.id).status is (
            QuoteStatus.ASSESSED
        )


# ==========================================================================
# ESCALATE
# ==========================================================================


class TestEscalate:
    def test_the_review_task_payload_contains_the_flagged_fields(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "incoterm": None}],
        )
        AgentRunRepository().start_run(
            db_session, quote.id, clock=VirtualClock(NOW), settings=settings
        )
        for _ in range(settings.agent.rounds_budget):
            AgentRunRepository().increment_round(db_session, quote.id)

        outcome = _executor(settings).run_round(db_session, quote.id)

        assert outcome.action_name == "ESCALATE"
        db_session.expire_all()
        (task,) = _review_tasks(db_session, quote.id)
        assert task.id == outcome.review_task_id
        assert task.reason_code == EscalationReason.ROUND_BUDGET_EXHAUSTED.value
        assert task.status == ReviewStatus.PENDING.value
        assert task.payload["flagged_fields"] == {"1": ["incoterm", "unit_price"]}
        assert task.payload["reason_code"] == EscalationReason.ROUND_BUDGET_EXHAUSTED.value

    def test_the_review_task_carries_the_risk_findings_and_a_source_snippet(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # A reviewer's first act is to judge a value against the text it came
        # from, so a task that could not show both would send them back to the
        # raw document.
        quote = _quote(db_session)
        persist_risk(
            _blocking(quote.lines[0].id),
            db_session,
            quote_id=quote.id,
            evaluated_at_virtual=NOW,
        )

        _executor(settings).run_round(db_session, quote.id)

        db_session.expire_all()
        (task,) = _review_tasks(db_session, quote.id)
        (finding,) = task.payload["risk_findings"]
        assert finding["rule_code"] == RuleCode.PRICE_OUTSIDE_BAND.value
        assert finding["severity"] == Severity.BLOCKING.value
        assert finding["observed_value"] == "EUR 1.2345"
        assert "amoxicillin 500 mg capsule" in task.payload["source_snippets"]["1"]
        # The snippet is a window, not the whole document.
        assert len(task.payload["source_snippets"]["1"]) < len(RAW_TEXT) + 10

    def test_the_quote_goes_to_in_review_and_the_run_stops_waking(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session)
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )

        outcome = _executor(settings).run_round(db_session, quote.id)

        assert outcome.quote_status is QuoteStatus.IN_REVIEW
        assert outcome.run_state is AgentRunState.ESCALATED
        db_session.expire_all()
        run = AgentRunRepository().require(db_session, quote.id)
        assert run.state == AgentRunState.ESCALATED.value
        assert run.last_action == f"ESCALATE:{EscalationReason.RISK_BLOCKING.value}"
        # NULL: an escalated run waits for a person, not for a clock.
        assert run.next_wake_virtual is None

    def test_an_escalation_event_is_written_beside_the_action(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session)
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )

        outcome = _executor(settings).run_round(db_session, quote.id)

        db_session.expire_all()
        (event,) = _events(db_session, quote.id, QuoteEventType.ESCALATION)
        assert event.payload["reason"] == EscalationReason.RISK_BLOCKING.value
        assert event.payload["review_task_id"] == str(outcome.review_task_id)
        assert event.created_at_virtual == NOW

    def test_re_escalating_for_the_same_reason_refreshes_the_open_task(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # The executor re-escalates on every wake for as long as the cause
        # persists. Six copies of one unapproved supplier is a queue nobody reads.
        quote = _quote(db_session)
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )
        agent = _executor(settings)

        first = agent.run_round(db_session, quote.id)
        second = agent.run_round(db_session, quote.id)

        assert first.review_task_id == second.review_task_id
        db_session.expire_all()
        assert len(_review_tasks(db_session, quote.id)) == 1

    def test_a_resolved_task_does_not_block_the_same_problem_recurring(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session)
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )
        agent = _executor(settings)
        first = agent.run_round(db_session, quote.id)

        db_session.expire_all()
        resolved = db_session.get(ReviewTask, first.review_task_id)
        assert resolved is not None
        resolved.status = ReviewStatus.RESOLVED.value
        db_session.flush()

        second = agent.run_round(db_session, quote.id)

        assert second.review_task_id != first.review_task_id
        assert len(_review_tasks(db_session, quote.id)) == 2

    def test_a_single_line_escalation_names_that_line_and_a_wider_one_does_not(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Spec §9.1 makes line_id nullable and calls NULL quote-level. An
        # escalation naming two lines is not two tasks, and pointing at one of
        # them would tell the reviewer the wrong story.
        single = _quote(db_session)
        persist_risk(
            _blocking(single.lines[0].id), db_session, quote_id=single.id, evaluated_at_virtual=NOW
        )
        _executor(settings).run_round(db_session, single.id)

        wide = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}, {**COMPLETE_LINE, "quantity": None}],
        )
        AgentRunRepository().start_run(
            db_session, wide.id, clock=VirtualClock(NOW), settings=settings
        )
        for _ in range(settings.agent.rounds_budget):
            AgentRunRepository().increment_round(db_session, wide.id)
        _executor(settings).run_round(db_session, wide.id)

        db_session.expire_all()
        (narrow_task,) = _review_tasks(db_session, single.id)
        (wide_task,) = _review_tasks(db_session, wide.id)
        assert narrow_task.line_id == single.lines[0].id
        assert wide_task.line_id is None


# ==========================================================================
# every EscalationReason has a path to it
# ==========================================================================


def _reach_risk_blocking(session: Session, settings: Settings) -> UUID:
    quote = _quote(session)
    persist_risk(_blocking(quote.lines[0].id), session, quote_id=quote.id, evaluated_at_virtual=NOW)
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_risk_advisory(session: Session, settings: Settings) -> UUID:
    quote = _quote(session)
    persist_risk(_advisory(quote.lines[0].id), session, quote_id=quote.id, evaluated_at_virtual=NOW)
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_extraction_failed(session: Session, settings: Settings) -> UUID:
    # The document was unusable even after the repair pass, so the quotation
    # never left RECEIVED — which is the one other status spec §3.4 draws an
    # IN_REVIEW edge from.
    quote = _quote(session, status=QuoteStatus.RECEIVED, extraction_failed=True)
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_round_budget_exhausted(session: Session, settings: Settings) -> UUID:
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}])
    AgentRunRepository().start_run(session, quote.id, clock=VirtualClock(NOW), settings=settings)
    for _ in range(settings.agent.rounds_budget):
        AgentRunRepository().increment_round(session, quote.id)
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_time_budget_exhausted(session: Session, settings: Settings) -> UUID:
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}])
    clock = VirtualClock(NOW)
    AgentRunRepository().start_run(session, quote.id, clock=clock, settings=settings)
    clock.advance(timedelta(hours=settings.agent.time_budget_hours + 1))
    _executor(settings, clock=clock).run_round(session, quote.id)
    return quote.id


def _reach_supplier_unresponsive(session: Session, settings: Settings) -> UUID:
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}])
    runs = AgentRunRepository()
    runs.start_run(session, quote.id, clock=VirtualClock(NOW), settings=settings)
    for _ in range(settings.agent.no_progress_limit):
        runs.record_no_progress(session, quote.id)
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_low_confidence(session: Session, settings: Settings) -> UUID:
    # Complete and risk-clear, but never scored. NULL is not confident: "not yet
    # measured" must not read as "measured and fine".
    quote = _quote(session, lines=[{**COMPLETE_LINE, "confidence": None}])
    _executor(settings).run_round(session, quote.id)
    return quote.id


def _reach_contradictory_value(session: Session, settings: Settings) -> UUID:
    quote = _quote(
        session,
        lines=[{**COMPLETE_LINE, "shelf_life_months": None}],
        status=QuoteStatus.AWAITING_SUPPLIER,
    )
    _executor(settings).ingest_reply(
        session,
        quote.id,
        _reply(supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),)),
        received_at=NOW + timedelta(hours=48),
    )
    return quote.id


def _reach_draft_guard_failed(session: Session, settings: Settings) -> UUID:
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}])
    failure = _guard_failure({1: frozenset({"unit_price"})}, 1)
    _executor(settings, drafter=ScriptedDrafter(failure)).run_round(session, quote.id)
    return quote.id


def _reach_draft_rejected(session: Session, settings: Settings) -> UUID:
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}])
    agent = _executor(settings)
    outcome = agent.run_round(session, quote.id)
    assert outcome.approval_task_id is not None
    agent.reject_draft(
        session,
        quote.id,
        task_id=outcome.approval_task_id,
        reason="the tone is wrong for this supplier",
        rejected_by="ops@axmed.example",
    )
    return quote.id


#: One arranger per reason code. A reason with no entry fails at collection
#: rather than being quietly untested — plan.md Prompt 29 calls an unreachable
#: reason a defect, because the eval suite scores the whole policy surface.
REACHES = {
    EscalationReason.RISK_BLOCKING: _reach_risk_blocking,
    EscalationReason.RISK_ADVISORY: _reach_risk_advisory,
    EscalationReason.EXTRACTION_FAILED: _reach_extraction_failed,
    EscalationReason.ROUND_BUDGET_EXHAUSTED: _reach_round_budget_exhausted,
    EscalationReason.TIME_BUDGET_EXHAUSTED: _reach_time_budget_exhausted,
    EscalationReason.SUPPLIER_UNRESPONSIVE: _reach_supplier_unresponsive,
    EscalationReason.CONTRADICTORY_VALUE: _reach_contradictory_value,
    EscalationReason.LOW_CONFIDENCE: _reach_low_confidence,
    EscalationReason.DRAFT_GUARD_FAILED: _reach_draft_guard_failed,
    EscalationReason.DRAFT_REJECTED: _reach_draft_rejected,
}


class TestEveryReasonIsReachable:
    def test_every_reason_code_has_an_arranger(self) -> None:
        assert set(REACHES) == set(EscalationReason)

    @pytest.mark.parametrize("reason", list(EscalationReason), ids=lambda r: r.value)
    def test_the_reason_is_reachable_and_opens_a_review_task(
        self,
        reason: EscalationReason,
        db_session: Session,
        task_tables: None,
        settings: Settings,
    ) -> None:
        quote_id = REACHES[reason](db_session, settings)

        db_session.expire_all()
        tasks = _review_tasks(db_session, quote_id)
        assert reason.value in {task.reason_code for task in tasks}
        assert QuoteRepository(VirtualClock(NOW)).require(db_session, quote_id).status is (
            QuoteStatus.IN_REVIEW
        )
        assert AgentRunRepository().require(db_session, quote_id).state == (
            AgentRunState.ESCALATED.value
        )
        (task,) = [t for t in tasks if t.reason_code == reason.value]
        assert task.payload["reason_code"] == reason.value
        assert "flagged_fields" in task.payload
        assert "risk_findings" in task.payload
        assert "source_snippets" in task.payload


class TestDraftRejection:
    def test_rejecting_a_draft_marks_the_task_and_escalates(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)
        chased = agent.run_round(db_session, quote.id)
        assert chased.approval_task_id is not None

        outcome = agent.reject_draft(
            db_session, quote.id, task_id=chased.approval_task_id, rejected_by="ops@axmed.example"
        )

        assert outcome.action_name == "ESCALATE"
        assert outcome.reason == EscalationReason.DRAFT_REJECTED.value
        db_session.expire_all()
        (task,) = _approval_tasks(db_session, quote.id)
        assert task.status == ApprovalStatus.REJECTED.value
        assert task.decided_by == "ops@axmed.example"
        assert task.decided_at_virtual == NOW
        (review,) = _review_tasks(db_session, quote.id)
        assert review.payload["detail"]["approval_task_id"] == str(task.id)

    def test_rejecting_a_task_that_is_not_this_quotes_raises(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])

        with pytest.raises(ApprovalTaskNotFound):
            _executor(settings).reject_draft(db_session, quote.id, task_id=uuid4())


# ==========================================================================
# ABANDON
# ==========================================================================


class TestAbandon:
    def test_abandoning_ends_the_quote_and_the_run(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # ABANDONED is only reachable from AWAITING_SUPPLIER (spec §3.4), which
        # is where a quotation the agent gives up on actually sits.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        outcome = _executor(settings).abandon(
            db_session, quote.id, reason="supplier withdrew from the tender"
        )

        assert isinstance(outcome.action, Abandon)
        assert outcome.action_name == "ABANDON"
        assert outcome.quote_status is QuoteStatus.ABANDONED
        assert outcome.run_state is AgentRunState.ABANDONED
        db_session.expire_all()
        assert QuoteRepository(VirtualClock(NOW)).require(db_session, quote.id).status is (
            QuoteStatus.ABANDONED
        )
        run = AgentRunRepository().require(db_session, quote.id)
        assert run.state == AgentRunState.ABANDONED.value
        assert run.last_action == "ABANDON"
        assert run.next_wake_virtual is None

    def test_the_action_event_carries_what_was_outstanding_at_the_point_of_giving_up(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        """The snapshot is the whole value of the event.

        Everything else about an abandoned quotation can be recomputed from its
        rows; what the agent was still waiting for when it stopped cannot,
        because the loop stops recomputing it. The second half of this test edits
        a line afterwards and shows the snapshot does not move.
        """
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "incoterm": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).abandon(db_session, quote.id, reason="no answer in six weeks")

        db_session.expire_all()
        (action,) = _events(db_session, quote.id, QuoteEventType.ACTION)
        snapshot = action.payload["detail"]["abandonment"]
        assert snapshot["outstanding_fields"] == {"1": ["incoterm", "unit_price"]}
        assert snapshot["reason"] == "no answer in six weeks"
        assert snapshot["abandoned_at_virtual"] == NOW.isoformat()

        line = _line(db_session, quote.id)
        line.unit_price = Decimal("2.0000")
        line.incoterm = "FOB"
        db_session.flush()
        db_session.expire_all()
        (again,) = _events(db_session, quote.id, QuoteEventType.ACTION)
        assert again.payload["detail"]["abandonment"]["outstanding_fields"] == {
            "1": ["incoterm", "unit_price"]
        }

    def test_the_decision_is_written_and_committed_before_the_abandonment(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # An abandonment enters through its own method because spec §4.3 has no
        # rule that returns Abandon — but it is recorded exactly like a decision
        # the policy made, so it is as reviewable as a chase.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).abandon(db_session, quote.id, reason="buyer cancelled the requirement")

        db_session.expire_all()
        events = _events(db_session, quote.id, QuoteEventType.DECISION, QuoteEventType.ACTION)
        assert [event.event_type for event in events] == ["DECISION", "ACTION"]
        decision, action = events
        assert decision.payload["action"] == "ABANDON"
        assert decision.payload["reason"] == "buyer cancelled the requirement"
        assert decision.created_at_real < action.created_at_real

    def test_the_outstanding_map_stays_on_the_run_rather_than_being_cleared(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "quantity": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).abandon(db_session, quote.id, reason="gave up")

        db_session.expire_all()
        run = AgentRunRepository().require(db_session, quote.id)
        assert run.outstanding_fields == {"1": ["quantity"]}


# ==========================================================================
# reply ingestion — spec §4.6
# ==========================================================================


class TestIngestReply:
    def test_a_reply_with_no_new_information_increments_the_no_progress_counter(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(body="We are still waiting on our factory, sorry."),
            received_at=NOW + timedelta(hours=48),
        )

        assert merged.made_progress is False
        assert merged.consecutive_no_progress == 1
        db_session.expire_all()
        assert AgentRunRepository().require(db_session, quote.id).consecutive_no_progress == 1

    def test_a_reply_that_fills_an_outstanding_field_resets_the_counter_to_zero(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )
        runs = AgentRunRepository()
        runs.start_run(db_session, quote.id, clock=VirtualClock(NOW), settings=settings)
        runs.record_no_progress(db_session, quote.id)
        runs.record_no_progress(db_session, quote.id)

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),)
            ),
            received_at=NOW + timedelta(hours=48),
        )

        assert merged.made_progress is True
        assert merged.consecutive_no_progress == 0
        db_session.expire_all()
        assert AgentRunRepository().require(db_session, quote.id).consecutive_no_progress == 0
        assert _line(db_session, quote.id).unit_price == Decimal("2.5000")

    def test_a_field_nobody_asked_for_is_kept_and_is_not_progress(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        """The `misunderstands` persona, and the rule that keeps spec §4.3 rule 5 alive.

        If activity counted as progress, ``consecutive_no_progress`` would reset
        for ever, ``SUPPLIER_UNRESPONSIVE`` would be unreachable, and a supplier
        answering a question nobody asked would look like one making progress.
        """
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "lead_time_days": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="lead_time_days", value=21),)),
            received_at=NOW + timedelta(hours=48),
        )

        # Kept — it is a fact the supplier stated and the quote had a hole.
        assert merged.filled == {1: frozenset({"lead_time_days"})}
        db_session.expire_all()
        assert _line(db_session, quote.id).lead_time_days == 21
        # But not progress: lead_time_days is never chased for (spec §3.5), so it
        # was not in the outstanding set the chase was measured against.
        assert merged.made_progress is False
        assert AgentRunRepository().require(db_session, quote.id).consecutive_no_progress == 1

    def test_the_outstanding_map_shrinks_to_what_is_still_missing(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "incoterm": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="incoterm", value="FOB"),)),
            received_at=NOW + timedelta(hours=48),
        )

        assert dict(merged.outstanding) == {1: frozenset({"unit_price"})}
        db_session.expire_all()
        assert AgentRunRepository().require(db_session, quote.id).outstanding_fields == {
            "1": ["unit_price"]
        }

    def test_a_contradiction_is_persisted_as_a_risk_finding_and_escalates(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "shelf_life_months": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),)
            ),
            received_at=NOW + timedelta(hours=48),
        )

        assert merged.has_contradictions
        (contradiction,) = merged.contradictions
        assert (contradiction.line_no, contradiction.field) == (1, "unit_price")
        assert merged.escalated is True

        db_session.expire_all()
        revised = [
            row
            for row in _findings(db_session, quote.id)
            if row.rule_code == RuleCode.PRICE_REVISED_MID_THREAD.value
        ]
        assert len(revised) == 1
        assert revised[0].severity == Severity.BLOCKING.value
        assert "1.2345" in revised[0].expected_bound
        assert "2.5000" in revised[0].observed_value

        (task,) = _review_tasks(db_session, quote.id)
        assert task.reason_code == EscalationReason.CONTRADICTORY_VALUE.value
        assert task.payload["detail"]["contradictions"][0]["existing"] == "1.2345"
        assert task.payload["detail"]["contradictions"][0]["incoming"] == "2.5000"

    def test_a_contradicted_value_is_never_overwritten(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Spec §4.6: both values are kept and a human decides. A merge that took
        # the newer one would leave no trace that it happened.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "shelf_life_months": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),)
            ),
            received_at=NOW + timedelta(hours=48),
        )

        db_session.expire_all()
        assert _line(db_session, quote.id).unit_price == Decimal("1.2345")

    def test_risk_is_re_evaluated_against_the_merged_quotation(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Nothing else in the system re-runs the rules, so without this a reply
        # introducing a blocking value stays invisible until a human looks.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "shelf_life_months": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )
        agent = _executor(settings)

        agent.merge_reply_into(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="shelf_life_months", value=6),)),
            received_at=NOW + timedelta(hours=48),
        )

        db_session.expire_all()
        codes = {row.rule_code for row in _findings(db_session, quote.id)}
        assert RuleCode.SHELF_LIFE_BELOW_MIN.value in codes
        # And the finding is what the next round decides on.
        outcome = agent.run_round(db_session, quote.id)
        assert outcome.action_name == "ESCALATE"
        assert outcome.reason == EscalationReason.RISK_BLOCKING.value

    def test_the_reply_re_enters_the_loop_at_extracted_and_is_re_assessed(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5")),)),
            received_at=NOW + timedelta(hours=48),
        )

        db_session.expire_all()
        changes = [
            (event.payload["from"], event.payload["to"])
            for event in _events(db_session, quote.id, QuoteEventType.STATE_CHANGE)
        ]
        assert changes[-2:] == [
            ("AWAITING_SUPPLIER", "EXTRACTED"),
            ("EXTRACTED", "ASSESSED"),
        ]

    def test_the_merge_event_records_the_reply_and_what_it_changed(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None, "incoterm": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        merged = _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="incoterm", value="FOB"),),
                body="Delivery would be FOB Mombasa.",
            ),
            received_at=NOW + timedelta(hours=48),
        )

        db_session.expire_all()
        (event,) = _events(db_session, quote.id, QuoteEventType.MERGE)
        assert event.id == merged.merge_event_id
        assert event.payload["reply"]["body"] == "Delivery would be FOB Mombasa."
        assert event.payload["reply"]["round_no"] == 1
        assert event.payload["filled"] == {"1": ["incoterm"]}
        assert event.payload["made_progress"] is True
        assert event.payload["outstanding"] == {"1": ["unit_price"]}
        assert event.created_at_virtual == NOW + timedelta(hours=48)

    def test_ingest_reply_commits_nothing_of_its_own(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        """The scheduler commits after this returns, deliberately.

        A received reply is a fact independent of the round that then reasons
        about it, and the transaction boundary belongs to the caller. Asserted by
        rolling back and finding the merge gone — which is only meaningful
        because the arrangement was committed first.
        """
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )
        db_session.commit()

        _executor(settings).ingest_reply(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5")),)),
            received_at=NOW + timedelta(hours=48),
        )
        assert _line(db_session, quote.id).unit_price == Decimal("2.5")

        db_session.rollback()
        db_session.expire_all()
        assert _line(db_session, quote.id).unit_price is None
        assert _events(db_session, quote.id, QuoteEventType.MERGE) == []

    def test_receive_reply_ingests_and_then_runs_a_round(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        outcome = _executor(settings).receive_reply(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5")),)),
            received_at=NOW + timedelta(hours=48),
        )

        assert isinstance(outcome, RoundOutcome)
        # Nothing outstanding, risk-clear, confident: the round accepts.
        assert outcome.action_name == "ACCEPT"
        assert outcome.quote_status is QuoteStatus.ACCEPTED

    def test_receive_reply_runs_no_round_when_the_merge_escalated(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # The quotation is with a human. A further round would decide about a
        # quotation that is no longer the agent's.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "shelf_life_months": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        outcome = _executor(settings).receive_reply(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("9.9900")),)
            ),
            received_at=NOW + timedelta(hours=48),
        )

        assert outcome is None
        db_session.expire_all()
        assert QuoteRepository(VirtualClock(NOW)).require(db_session, quote.id).status is (
            QuoteStatus.IN_REVIEW
        )

    def test_a_reply_about_a_line_the_quotation_does_not_have_is_reported_not_appended(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # An unquoted line has been through no extraction scoring, no catalogue
        # match and no risk evaluation; appending it would let a supplier
        # introduce a commercial line that skipped every check.
        quote = _quote(
            db_session,
            lines=[{**COMPLETE_LINE, "unit_price": None}],
            status=QuoteStatus.AWAITING_SUPPLIER,
        )

        _executor(settings).merge_reply_into(
            db_session,
            quote.id,
            _reply(supplied=(SuppliedField(line_no=7, field="unit_price", value=Decimal("3.0")),)),
            received_at=NOW + timedelta(hours=48),
        )

        db_session.expire_all()
        assert [line.line_no for line in _quote_lines(db_session, quote.id)] == [1]
        (event,) = _events(db_session, quote.id, QuoteEventType.MERGE)
        assert event.payload["unmatched_lines"] == [7]


def _quote_lines(session: Session, quote_id: UUID) -> list[QuoteLine]:
    return list(
        session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == quote_id).order_by(QuoteLine.line_no)
        ).scalars()
    )


# ==========================================================================
# the thread
# ==========================================================================


class TestThread:
    def test_the_thread_is_rebuilt_from_the_drafts_and_the_merge_events(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # This is what SimulatedSupplier(history=...) wants: the `contradictory`
        # persona revises a price it can only know about by reading its own turn.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)

        agent.run_round(db_session, quote.id)
        agent.ingest_reply(
            db_session,
            quote.id,
            _reply(
                supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),),
                body="Our price is EUR 2.5000 per pack.",
            ),
            received_at=NOW + timedelta(hours=48),
        )

        thread = agent.thread_for(db_session, quote.id)
        assert [(m.role, m.round_no) for m in thread] == [
            (MessageRole.AGENT, 1),
            (MessageRole.SUPPLIER, 1),
        ]
        assert thread[1].supplied == (
            SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),
        )
        assert thread[0].sent_at_virtual == NOW
        assert thread[1].sent_at_virtual == NOW + timedelta(hours=48)

    def test_the_thread_can_be_bounded_by_the_round_being_written(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)
        agent.run_round(db_session, quote.id)

        assert agent.thread_for(db_session, quote.id, 1) == ()
        assert len(agent.thread_for(db_session, quote.id, 2)) == 1

    def test_the_chase_text_of_a_round_can_be_read_back(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        # Seam I7 forbids handing the simulator the outstanding-field list, so
        # the prose is the only channel by which a supplier learns what was
        # asked, and approval_task is where that prose lives.
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)
        agent.run_round(db_session, quote.id)

        chase = agent.chase_for(db_session, quote.id, 1)
        assert chase is not None
        assert CHASE_FIELD_ASKS["unit_price"] in chase
        assert agent.chase_for(db_session, quote.id, 2) is None

    def test_a_reviewers_edit_wins_over_the_draft(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)
        agent.run_round(db_session, quote.id)
        (task,) = _approval_tasks(db_session, quote.id)
        task.edited_body = "Please confirm the unit price. — sent by a human"
        db_session.flush()

        assert agent.chase_for(db_session, quote.id, 1) == task.edited_body
        assert agent.thread_for(db_session, quote.id)[0].body == task.edited_body


class TestTheSchedulerSeams:
    def test_the_executor_satisfies_the_round_runner_and_reply_ingestor_protocols(
        self, settings: Settings
    ) -> None:
        """Annotations, checked by mypy; identity, checked here.

        ``mypy`` covers ``tests/`` (pyproject ``files``), so the three bindings
        below fail the typecheck if a signature drifts from the protocol the
        scheduler wires them into — which is the failure a unit test on either
        side alone would miss.
        """
        agent = _executor(settings)
        runner: RoundRunner = agent
        ingestor: ReplyIngestor = agent
        chases: ChaseSource = agent
        assert runner is agent
        assert ingestor is agent
        assert chases is agent


# ==========================================================================
# the boundary
# ==========================================================================


class TestTheBoundary:
    def test_the_executor_reads_no_wall_time(self) -> None:
        source = Path(executor_module.__file__ or "").read_text(encoding="utf-8")
        assert "datetime.now" not in source
        assert "utcnow" not in source

    def test_every_virtual_timestamp_comes_from_the_injected_clock(
        self, db_session: Session, task_tables: None, settings: Settings
    ) -> None:
        clock = VirtualClock(NOW)
        clock.advance(timedelta(days=14))
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])

        _executor(settings, clock=clock).run_round(db_session, quote.id)

        db_session.expire_all()
        (task,) = _approval_tasks(db_session, quote.id)
        assert task.created_at_virtual == datetime(2026, 1, 19, 9, 0, tzinfo=UTC)
        (decision,) = _events(db_session, quote.id, QuoteEventType.DECISION)
        assert decision.created_at_virtual == datetime(2026, 1, 19, 9, 0, tzinfo=UTC)

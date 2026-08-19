"""The approval queue and the outbound dispatch site — spec §9.2, plan.md Prompt 34.

**Every approval task these tests act on was written by a real ``CHASE``.**
``AgentExecutor.run_round`` drafts it, parks it and stops, exactly as it did 61
times in the Wave 6 end-to-end run; nothing here inserts an ``ApprovalTask`` by
hand. That matters more here than it does for the review UI, because the thing
under test is what happens *between* a parked draft and a supplier, and a
hand-built row could carry a status, a round number or an outstanding-field map
the executor never produces.

**The invariant is tested as a bypass, not as a happy path.**
:class:`TestTheInvariant` does what an impatient caller would do — takes the
``PENDING`` row and calls the dispatch site directly, then takes a ``REJECTED``
one and does it again, then tries to build the message a transport takes — and
asserts each attempt raises *and* that the spy transport was never entered. A
test that only checked the route's behaviour would prove that today's caller is
polite, which is not the property spec §4.5 needs.

**No model call is made and none can be.** The drafter is scripted
(:class:`StubDrafter`), the supplier simulator runs with ``llm=None`` — its free,
deterministic path — and ``conftest`` forces ``LLM__MODE=replay`` regardless.
"""

from __future__ import annotations

import ast
import inspect
from collections.abc import Iterator, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.decision.agent_types import EscalationReason
from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.domain.schemas import QuoteDocument
from titrate.domain.task_models import ApprovalStatus, ApprovalTask, ReviewStatus, ReviewTask
from titrate.infra.clock import VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.infra.llm.base import ModelCall
from titrate.main import create_app
from titrate.orchestration import dispatch
from titrate.orchestration.dispatch import (
    CHASE_SENT,
    DRAFT_EDITED,
    ApprovedChaseSource,
    DeliveryReceipt,
    NotApprovedError,
    OutboundMessage,
    SimulatorTransport,
    dispatch_chase,
    get_transport,
)
from titrate.orchestration.drafting import ChaseDraft, SupplierContact
from titrate.orchestration.executor import AgentExecutor
from titrate.presentation.routes import approvals
from titrate.simulation.messages import Message, ReplyOutcome
from titrate.simulation.simulator import SupplierSimulator

NOW = VIRTUAL_EPOCH
SRC = Path(__file__).resolve().parents[2] / "src" / "titrate"

RAW_TEXT = (
    "Kigali Pharma Distribution Ltd — quotation Q-2026-0184\n"
    "Dear buyer, we are pleased to quote as follows.\n"
    "1. amoxicillin 500 mg capsule, pack of 100, 5,000 packs, CIF Mombasa.\n"
    "Payment 30 days net. This quotation is valid for two weeks.\n"
)

# A line missing exactly one commercial field. That is what makes the policy
# CHASE rather than ACCEPT or ESCALATE, and it is also the shape of the 61
# chases the Wave 6 corpus run produced.
CHASEABLE_LINE: dict[str, Any] = {
    "product_text": "amoxicillin 500 mg capsule",
    "inn": "amoxicillin",
    "strength_value": Decimal("500"),
    "strength_unit": "mg",
    "dosage_form": "capsule",
    "pack_size": 100,
    "quantity": 5_000,
    "unit_price": None,
    "currency": "EUR",
    "incoterm": "CIF",
    "lead_time_days": 45,
    "shelf_life_months": 36,
    "confidence": Decimal("0.900"),
}

DRAFT_BODY = (
    "Dear Sir or Madam,\n\nCould you please confirm the unit price for the line "
    "below?\n\nKind regards,\nAxmed Procurement"
)


# --------------------------------------------------------------------- scaffolding


class StubDrafter:
    """A drafter that writes the same numberless chase every time.

    Satisfies :class:`~titrate.orchestration.executor.Drafter` structurally. The
    drafting *prompt* is held to account in ``tests/orchestration/test_drafting.py``;
    what this file needs is a ``PENDING`` approval task with a body whose exact
    characters are known, so that "the edited body was sent" is an assertion
    about bytes rather than about a substring.
    """

    async def draft(
        self,
        *,
        quote: QuoteDocument,
        supplier: SupplierContact | str,
        outstanding_fields: Any,
        round_no: int,
        history: Any = (),
    ) -> ChaseDraft:
        return ChaseDraft(
            subject=f"Follow-up: outstanding details (round {round_no})",
            body=DRAFT_BODY,
            outstanding_fields={int(k): frozenset(v) for k, v in dict(outstanding_fields).items()},
            model_call=ModelCall(
                prompt_tokens=673,
                completion_tokens=221,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal("0.005346"),
                latency_ms=900,
                model_id="claude-sonnet-5",
                purpose="drafting",
            ),
            round_no=round_no,
        )


class SpyTransport:
    """A transport that records what it was handed and delivers nothing.

    The point of the spy is the *absence* assertions. ``sent`` staying empty
    after a bypass attempt is what says no outbound message exists — and because
    the only argument this method can be called with is an
    :class:`OutboundMessage`, which cannot be constructed for an unapproved task,
    an entry here is itself proof that a human approved.
    """

    name = "spy"

    def __init__(self) -> None:
        self.sent: list[OutboundMessage] = []

    def send(self, session: Session, message: OutboundMessage) -> DeliveryReceipt:
        self.sent.append(message)
        return DeliveryReceipt(transport=self.name, detail={"delivered": False})

    @property
    def bodies(self) -> list[str]:
        return [message.body for message in self.sent]


class SpySource:
    """A :class:`~titrate.simulation.recording.ConversationSource` that keeps the chase.

    Wraps the free simulator (``llm=None``) rather than replacing it, so what the
    persona does with the chase is the real seam I7 behaviour and only the
    observation is fake.
    """

    def __init__(self) -> None:
        self._simulator = SupplierSimulator(llm=None)
        self.chases: list[str] = []

    async def reply(
        self,
        *,
        persona: Any,
        seed: int,
        original_quote: QuoteDocument,
        chase_message: str,
        round_no: int,
        history: Sequence[Message] = (),
    ) -> ReplyOutcome:
        self.chases.append(chase_message)
        return await self._simulator.reply(
            persona=persona,
            seed=seed,
            original_quote=original_quote,
            chase_message=chase_message,
            round_no=round_no,
            history=history,
        )


def _supplier(session: Session, name: str = "Kigali Pharma Distribution Ltd") -> Supplier:
    supplier = Supplier(
        name=name,
        email=f"quotes+{uuid4().hex[:8]}@kigalipharma.example",
        is_approved=True,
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
    supplier_name: str = "Kigali Pharma Distribution Ltd",
    source_uri: str = "file:///corpus/train/quote-0184.pdf",
    at: datetime = NOW,
) -> Quote:
    """A quotation at ``ASSESSED``, walked there through ``transition`` only."""
    repository = QuoteRepository(VirtualClock(at))
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=_supplier(session, supplier_name).id,
            source_type="pdf",
            source_uri=source_uri,
            raw_text=RAW_TEXT,
            received_at=at,
        ),
    )
    product = _product(session)
    session.add(
        QuoteLine(
            quote_id=quote.id,
            line_no=1,
            matched_product_id=product.id,
            match_tier="exact",
            **CHASEABLE_LINE,
        )
    )
    session.flush()
    repository.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="extracted")
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    return quote


def _executor(settings: Settings, at: datetime = NOW) -> AgentExecutor:
    return AgentExecutor(clock=VirtualClock(at), settings=settings, drafter=StubDrafter())


def _chase(
    session: Session, settings: Settings, *, at: datetime = NOW, **quote_kwargs: Any
) -> ApprovalTask:
    """A real ``CHASE``: the executor drafts, parks the draft and sends nothing."""
    quote = _quote(session, at=at, **quote_kwargs)
    outcome = _executor(settings, at).run_round(session, quote.id)
    assert outcome.action_name == "CHASE", f"arranged a {outcome.action_name}, not a CHASE"
    assert outcome.approval_task_id is not None
    session.expire_all()
    task = session.get(ApprovalTask, outcome.approval_task_id)
    assert task is not None
    assert task.status == ApprovalStatus.PENDING.value
    return task


def _sent_events(session: Session, quote_id: UUID | None = None) -> list[QuoteEvent]:
    """Every event in the database claiming a message left. Deliberately unfiltered."""
    stmt = select(QuoteEvent).where(
        QuoteEvent.event_type == QuoteEventType.ACTION.value,
        QuoteEvent.payload["action"].astext == CHASE_SENT,
    )
    if quote_id is not None:
        stmt = stmt.where(QuoteEvent.quote_id == quote_id)
    return list(session.execute(stmt.order_by(QuoteEvent.created_at_real)).scalars())


def _edit_events(session: Session, quote_id: UUID) -> list[QuoteEvent]:
    return list(
        session.execute(
            select(QuoteEvent).where(
                QuoteEvent.quote_id == quote_id,
                QuoteEvent.event_type == QuoteEventType.ACTION.value,
                QuoteEvent.payload["action"].astext == DRAFT_EDITED,
            )
        ).scalars()
    )


@pytest.fixture
def transport() -> SpyTransport:
    return SpyTransport()


@pytest.fixture
def app(
    db_session: Session,
    settings: Settings,
    transport: SpyTransport,
) -> Iterator[FastAPI]:
    """The real app with the real router, on the test's rolled-back session.

    The transport is supplied the same way the session and the clock are —
    through ``dependency_overrides``, because it is already a dependency. Nothing
    here patches a module global, so a route that reached past its dependencies
    to find a transport would not be exercised by these tests and would fail
    them.
    """
    application = create_app(settings=settings)
    application.include_router(approvals.router)
    application.dependency_overrides[get_session] = lambda: db_session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(NOW)
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_transport] = lambda: transport
    yield application
    application.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


# ============================================================ GET /approvals


class TestTheQueue:
    def test_it_lists_pending_drafts_with_every_column_prompt_34_asks_for(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        response = client.get("/approvals")

        assert response.status_code == 200
        html = response.text
        assert "quote-0184.pdf" in html  # quote ref
        assert "Kigali Pharma Distribution Ltd" in html  # supplier
        assert "line 1: unit_price" in html  # the fields being asked about
        assert f"/approvals/{task.id}" in html
        row = _queue_row(html, task.id)
        assert f'<td class="num">{task.round_no}</td>' in row  # round number

    def test_the_queue_says_that_nothing_on_it_has_been_sent(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Spec §4.5 on the page. A reviewer who does not know the drafts are
        # unsent cannot know what approving one means.
        _chase(db_session, settings)

        assert "Nothing below has been sent" in client.get("/approvals").text

    def test_age_is_measured_on_the_virtual_clock_not_the_wall_clock(
        self, app: FastAPI, db_session: Session, settings: Settings
    ) -> None:
        _chase(db_session, settings)
        app.dependency_overrides[get_clock] = lambda: VirtualClock(NOW + timedelta(days=2, hours=6))

        with TestClient(app) as client:
            html = client.get("/approvals").text

        assert "2d 6h" in html

    def test_the_oldest_draft_comes_first_because_its_supplier_has_waited_longest(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        older = _chase(db_session, settings, source_uri="file:///a/older.pdf")
        newer = _chase(
            db_session,
            settings,
            at=NOW + timedelta(days=2),
            source_uri="file:///a/newer.pdf",
        )

        html = client.get("/approvals").text

        assert html.index(str(older.id)) < html.index(str(newer.id))

    def test_a_decided_draft_leaves_the_queue(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)

        client.post(f"/approvals/{task.id}/approve", data={"body": DRAFT_BODY})

        assert str(task.id) not in client.get("/approvals").text
        assert len(transport.sent) == 1


def _queue_row(html: str, task_id: UUID) -> str:
    for row in html.split("<tr>"):
        if str(task_id) in row:
            return row
    raise AssertionError(f"no queue row for {task_id}")


# ======================================================= GET /approvals/{id}


class TestTheDraftView:
    def test_the_body_is_editable_and_the_subject_is_not(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        html = client.get(f"/approvals/{task.id}").text

        assert '<textarea id="body" name="body"' in html
        assert "Could you please confirm the unit price" in html
        # spec §9.1 has edited_body and no edited_subject: an editable subject
        # would be a control whose value is discarded on submit.
        assert 'name="subject"' in html
        assert "readonly" in html.split('name="subject"')[1].split(">")[0]

    def test_it_shows_the_quotation_and_the_outstanding_fields_beside_the_draft(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # "So the reviewer can judge whether the ask is right" (Prompt 34) — which
        # is not answerable from the prose alone.
        task = _chase(db_session, settings)

        html = client.get(f"/approvals/{task.id}").text

        assert "amoxicillin 500 mg capsule" in html  # the extracted line
        assert "quotation Q-2026-0184" in html  # the source document
        assert "line 1: unit_price" in html  # what is being asked for
        assert "not extracted, and asked for: unit_price" in html

    def test_a_pending_draft_offers_both_decisions_and_no_outbound_record(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        html = client.get(f"/approvals/{task.id}").text

        assert f'action="/approvals/{task.id}/approve"' in html
        assert f'action="/approvals/{task.id}/reject"' in html
        assert "Nothing has been sent for this draft." in html

    def test_an_unknown_task_is_a_404(self, client: TestClient) -> None:
        assert client.get(f"/approvals/{uuid4()}").status_code == 404


# ================================================ POST /approvals/{id}/approve


class TestApprove:
    def test_it_marks_the_task_approved_dispatches_and_leaves_the_quote_awaiting_supplier(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)
        quote_id = task.quote_id

        response = client.post(
            f"/approvals/{task.id}/approve",
            data={"body": DRAFT_BODY, "decided_by": "ops@axmed.example"},
            follow_redirects=False,
        )

        assert response.status_code == 303
        db_session.expire_all()
        decided = db_session.get(ApprovalTask, task.id)
        assert decided is not None
        assert decided.status == ApprovalStatus.APPROVED.value
        assert decided.decided_at_virtual == NOW
        assert decided.decided_by == "ops@axmed.example"
        assert decided.edited_body is None
        # The one message, carrying exactly the draft.
        assert transport.bodies == [DRAFT_BODY]
        # Spec §9.2: approving does not move the quotation. It was already
        # AWAITING_SUPPLIER before the human ever saw the draft.
        quote = db_session.get(Quote, quote_id)
        assert quote is not None
        assert quote.status is QuoteStatus.AWAITING_SUPPLIER

    def test_the_send_is_traced_with_sent_true_and_a_digest_of_what_left(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        client.post(f"/approvals/{task.id}/approve", data={"body": DRAFT_BODY})

        events = _sent_events(db_session, task.quote_id)
        assert len(events) == 1
        detail = events[0].payload["detail"]
        # The counterpart of the CHASE branch's "sent": false — a trace reader
        # concludes a message left from a value, never from a missing row.
        assert detail["sent"] is True
        assert detail["approval_task_id"] == str(task.id)
        assert detail["transport"] == "spy"
        assert detail["body_chars"] == len(DRAFT_BODY)
        assert events[0].round_no == task.round_no
        assert events[0].created_at_virtual == NOW

    def test_an_edited_approval_sends_the_edited_body_and_records_the_edit_as_an_event(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)
        # A textarea posts CRLF whatever it was given, so the edit arrives the
        # way a browser would really send it.
        edited = "Dear Sir or Madam,\r\n\r\nPlease confirm your unit price.\r\n\r\nAxmed"

        client.post(
            f"/approvals/{task.id}/approve",
            data={"body": edited, "decided_by": "ops@axmed.example"},
        )

        db_session.expire_all()
        decided = db_session.get(ApprovalTask, task.id)
        assert decided is not None
        assert (
            decided.edited_body == "Dear Sir or Madam,\n\nPlease confirm your unit price.\n\nAxmed"
        )
        # The draft itself is untouched: what the agent wrote and what a human
        # sent instead is the whole signal, and an in-place edit destroys it.
        assert decided.draft_body == DRAFT_BODY
        assert transport.bodies == [decided.edited_body]

        edits = _edit_events(db_session, task.quote_id)
        assert len(edits) == 1
        detail = edits[0].payload["detail"]
        assert detail["draft_body"] == DRAFT_BODY
        assert detail["edited_body"] == decided.edited_body
        assert detail["edited_by"] == "ops@axmed.example"
        assert _sent_events(db_session, task.quote_id)[0].payload["detail"]["edited"] is True

    def test_posting_the_untouched_textarea_back_is_not_an_edit(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # The mutation this catches: drop the CRLF normalisation and this body —
        # which is the draft, as a browser re-submits it — is recorded as an
        # edit, and spec §10.2's approval-edit rate reads 100% for ever.
        task = _chase(db_session, settings)
        as_the_browser_sends_it = DRAFT_BODY.replace("\n", "\r\n")
        assert as_the_browser_sends_it != DRAFT_BODY

        client.post(f"/approvals/{task.id}/approve", data={"body": as_the_browser_sends_it})

        db_session.expire_all()
        decided = db_session.get(ApprovalTask, task.id)
        assert decided is not None
        assert decided.edited_body is None
        assert _edit_events(db_session, task.quote_id) == []

    def test_a_cleared_textarea_is_refused_rather_than_falling_back_to_the_draft(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        # The textarea arrives prefilled, so an empty one is a reviewer who
        # deleted the draft. Sending it anyway would send words they had just
        # removed; sending nothing at all would spend the round on silence.
        task = _chase(db_session, settings)

        response = client.post(f"/approvals/{task.id}/approve", data={"body": "   "})

        assert response.status_code == 400
        assert transport.sent == []
        db_session.expire_all()
        untouched = db_session.get(ApprovalTask, task.id)
        assert untouched is not None
        assert untouched.status == ApprovalStatus.PENDING.value

    def test_approving_twice_is_refused_and_sends_once(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)

        first = client.post(f"/approvals/{task.id}/approve", data={"body": DRAFT_BODY})
        second = client.post(f"/approvals/{task.id}/approve", data={"body": DRAFT_BODY})

        assert first.status_code == 200
        assert second.status_code == 409
        assert len(transport.sent) == 1
        assert len(_sent_events(db_session, task.quote_id)) == 1

    def test_the_decided_page_shows_what_was_sent(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        html = client.post(
            f"/approvals/{task.id}/approve",
            data={"body": DRAFT_BODY, "decided_by": "ops@axmed.example"},
        ).text

        assert "outbound record" in html
        assert "ops@axmed.example" in html
        assert ApprovalStatus.APPROVED.value in html


# ================================================= POST /approvals/{id}/reject


class TestReject:
    def test_rejecting_escalates_the_quote_with_draft_rejected(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)

        response = client.post(
            f"/approvals/{task.id}/reject",
            data={"reason": "asks for the wrong field", "decided_by": "ops@axmed.example"},
            follow_redirects=False,
        )

        assert response.status_code == 303
        db_session.expire_all()
        decided = db_session.get(ApprovalTask, task.id)
        assert decided is not None
        assert decided.status == ApprovalStatus.REJECTED.value
        assert decided.decided_by == "ops@axmed.example"

        review = db_session.execute(
            select(ReviewTask).where(ReviewTask.quote_id == task.quote_id)
        ).scalar_one()
        assert review.reason_code == EscalationReason.DRAFT_REJECTED.value
        assert review.status == ReviewStatus.PENDING.value

        quote = db_session.get(Quote, task.quote_id)
        assert quote is not None
        assert quote.status is QuoteStatus.IN_REVIEW
        run = db_session.execute(
            select(AgentRun).where(AgentRun.quote_id == task.quote_id)
        ).scalar_one()
        assert run.state == AgentRunState.ESCALATED.value

        # The whole point: a refused draft goes nowhere.
        assert transport.sent == []
        assert _sent_events(db_session) == []

    def test_rejecting_twice_is_refused(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        client.post(f"/approvals/{task.id}/reject", data={"reason": "no"})
        second = client.post(f"/approvals/{task.id}/reject", data={"reason": "no"})

        assert second.status_code == 409


# ==================================================== the invariant, attacked


class TestTheInvariant:
    """spec §4.5: **no outbound message may exist without a human approving it.**

    These are bypass attempts, written as a caller in a hurry would write them.
    Each one asserts both halves — that the attempt raised, and that the spy
    transport was never entered — because a guard that raises *after* handing the
    message to a transport would pass the first half alone.
    """

    def test_dispatching_a_pending_draft_raises_and_sends_nothing(
        self, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)
        assert task.status == ApprovalStatus.PENDING.value

        with pytest.raises(NotApprovedError) as raised:
            dispatch_chase(
                db_session, task, clock=VirtualClock(NOW), transport=transport, sent_by="me"
            )

        assert raised.value.status == ApprovalStatus.PENDING.value
        assert transport.sent == []
        assert _sent_events(db_session) == []

    def test_dispatching_a_rejected_draft_raises_too(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)
        client.post(f"/approvals/{task.id}/reject", data={"reason": "wrong ask"})
        db_session.expire_all()
        rejected = db_session.get(ApprovalTask, task.id)
        assert rejected is not None

        with pytest.raises(NotApprovedError):
            dispatch_chase(db_session, rejected, clock=VirtualClock(NOW), transport=transport)

        assert transport.sent == []

    def test_the_message_a_transport_takes_cannot_be_built_for_an_unapproved_task(
        self, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        # The bypass that skips dispatch_chase entirely and calls the transport
        # directly still has to build its argument, and the argument will not
        # build. This is the mechanism that survives someone else's shortcut.
        task = _chase(db_session, settings)

        with pytest.raises(NotApprovedError):
            transport.send(db_session, OutboundMessage.for_task(task, at=NOW))

        assert transport.sent == []

    def test_a_forged_approval_status_on_the_message_is_the_only_thing_that_would_work(
        self, db_session: Session, settings: Settings
    ) -> None:
        # Stated as a test so the residual risk is visible rather than implied:
        # the guard is a check on a value, so a caller who writes the word
        # APPROVED into the message defeats it. What it cannot do is defeat it by
        # accident, and the row in the database still says PENDING — which is
        # what the "no outbound record" test below actually checks.
        task = _chase(db_session, settings)

        forged = OutboundMessage(
            approval_task_id=task.id,
            quote_id=task.quote_id,
            agent_run_id=task.agent_run_id,
            round_no=task.round_no,
            approval_status=ApprovalStatus.APPROVED.value,
            subject=task.draft_subject,
            body=task.draft_body,
            edited=False,
            sent_at_virtual=NOW,
        )

        assert forged.approval_status == ApprovalStatus.APPROVED.value
        assert db_session.get(ApprovalTask, task.id).status == ApprovalStatus.PENDING.value  # type: ignore[union-attr]

    def test_the_dispatch_site_takes_no_body_parameter(self) -> None:
        # Seam I7 asserts its boundary on inspect.signature for the same reason:
        # "approve this task but send that text" must not be expressible, and the
        # way to guarantee it is that there is nowhere to put the text.
        parameters = set(inspect.signature(dispatch_chase).parameters)

        assert parameters == {"session", "task", "clock", "transport", "sent_by"}

    def test_a_draft_that_was_never_approved_leaves_no_outbound_record_anywhere(
        self, client: TestClient, db_session: Session, settings: Settings, transport: SpyTransport
    ) -> None:
        task = _chase(db_session, settings)
        with pytest.raises(NotApprovedError):
            dispatch_chase(db_session, task, clock=VirtualClock(NOW), transport=transport)

        # Four places an outbound record could hide, checked without filtering on
        # this quote: the transport, the trace, the row's own decision columns,
        # and the only channel by which a supplier ever learns what was asked.
        assert transport.sent == []
        assert _sent_events(db_session) == []
        db_session.expire_all()
        unchanged = db_session.get(ApprovalTask, task.id)
        assert unchanged is not None
        assert unchanged.status == ApprovalStatus.PENDING.value
        assert unchanged.decided_at_virtual is None
        assert unchanged.edited_body is None
        assert ApprovedChaseSource().chase_for(db_session, task.quote_id, task.round_no) is None
        # And the page still offers the draft for approval rather than showing it
        # as gone out.
        assert "Nothing has been sent for this draft." in client.get(f"/approvals/{task.id}").text


class TestApprovedChaseSource:
    """The gate on the *inbound* half: a supplier is only answered for what was sent."""

    def test_it_yields_nothing_for_a_pending_draft(
        self, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)

        assert ApprovedChaseSource().chase_for(db_session, task.quote_id, task.round_no) is None

    def test_it_yields_the_edited_body_once_approved(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _chase(db_session, settings)
        client.post(f"/approvals/{task.id}/approve", data={"body": "Please send your price."})

        chase = ApprovedChaseSource().chase_for(db_session, task.quote_id, task.round_no)

        # What the supplier received, not what we proposed.
        assert chase == "Please send your price."


class TestTheSimulatorTransport:
    """spec §5.1 is the only correspondent this project has, so it is the send target."""

    def test_an_approved_chase_reaches_the_simulator_and_the_quote_stays_awaiting(
        self, app: FastAPI, db_session: Session, settings: Settings
    ) -> None:
        source = SpySource()
        app.dependency_overrides[get_transport] = lambda: SimulatorTransport(source)
        task = _chase(db_session, settings)

        with TestClient(app) as client:
            client.post(f"/approvals/{task.id}/approve", data={"body": "What is your unit price?"})

        # Seam I7: the prose is the only channel. The persona reads the ask out
        # of these words, which is why the edited body is what must arrive.
        assert source.chases == ["What is your unit price?"]
        detail = _sent_events(db_session, task.quote_id)[0].payload["detail"]
        assert detail["transport"] == "simulator"
        assert detail["receipt"]["delivered"] is True
        assert "supplier_will_reply" in detail["receipt"]

        # The reply has not arrived — SupplierReply.delay_virtual is hours of
        # simulated time — so nothing is merged here and the quotation is still
        # waiting. Ingestion stays in the scheduler's wake.
        db_session.expire_all()
        quote = db_session.get(Quote, task.quote_id)
        assert quote is not None
        assert quote.status is QuoteStatus.AWAITING_SUPPLIER


class TestTheModuleItself:
    def test_the_installed_transport_is_what_the_dependency_yields(self) -> None:
        # The one process-wide wiring point, and the reason the route takes the
        # transport as a dependency rather than constructing one: a deployment
        # (or the demo driver) installs a simulator-backed transport at startup
        # and nothing downstream changes.
        spy = SpyTransport()
        try:
            dispatch.install_transport(spy)
            assert get_transport() is spy
        finally:
            dispatch.install_transport(None)
        assert isinstance(get_transport(), dispatch.LoggingTransport)

    def test_dispatch_is_the_only_module_of_the_loop_or_the_ui_that_can_send(self) -> None:
        """WAVE_6_REPORT §3(f) proved there was no transport anywhere. There is one now.

        So the claim becomes "there is exactly one", and it is checked the way
        that report checked the absence: by walking every module of
        ``orchestration/`` and ``presentation/`` as an **AST** rather than by
        grepping. A second module growing a ``send`` — or importing an HTTP or
        mail library — fails this test, and the reviewer is asked whether the
        autonomy boundary moved on purpose.

        Scoped to the agent loop and the UI, which is where a message to a
        supplier could originate. ``telemetry/`` is excluded deliberately: its
        alert webhook (plan.md Prompt 37) is outbound to *us*, not to a supplier,
        and folding the two together would make this assertion about networking
        instead of about spec §4.5.
        """
        # Dotted prefixes, not bare roots: ``urllib.parse`` is string handling
        # and ``urllib.request`` is a transport, and a check that could not tell
        # them apart would have to be either useless or wrong.
        transports = (
            "smtplib",
            "httpx",
            "requests",
            "socket",
            "boto3",
            "aiohttp",
            "urllib.request",
            "email.message",
            "email.mime",
        )
        send_words = ("send", "deliver", "transmit", "smtp")
        offenders: set[str] = set()
        roots = [SRC / "orchestration", SRC / "presentation"]
        modules = sorted(path for root in roots for path in root.rglob("*.py"))
        assert len(modules) > 8, "the walk found almost nothing; the paths are wrong"

        for path in modules:
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    named = {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    named = {node.module or ""}
                elif isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
                    named = set()
                    if any(word in node.name.lower() for word in send_words):
                        offenders.add(path.name)
                else:
                    continue
                if any(name.startswith(transports) for name in named):
                    offenders.add(path.name)

        assert offenders == {"dispatch.py"}

    def test_the_default_transport_delivers_nothing_and_says_so(self) -> None:
        # A deployment with no supplier channel must not silently invent a
        # delivery: the reviewer's approval is still recorded, and the receipt
        # says the message went nowhere.
        receipt = dispatch.LoggingTransport().send(
            None,  # type: ignore[arg-type]
            OutboundMessage(
                approval_task_id=uuid4(),
                quote_id=uuid4(),
                agent_run_id=uuid4(),
                round_no=1,
                approval_status=ApprovalStatus.APPROVED.value,
                subject="s",
                body="b",
                edited=False,
                sent_at_virtual=NOW,
            ),
        )
        assert receipt.detail["delivered"] is False

    def test_an_approved_message_with_an_empty_body_is_refused(self) -> None:
        with pytest.raises(ValueError, match="empty body"):
            OutboundMessage(
                approval_task_id=uuid4(),
                quote_id=uuid4(),
                agent_run_id=uuid4(),
                round_no=1,
                approval_status=ApprovalStatus.APPROVED.value,
                subject="s",
                body="   \n  ",
                edited=False,
                sent_at_virtual=NOW,
            )

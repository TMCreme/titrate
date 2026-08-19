"""Correction write-back and loop re-entry — spec §9.3, plan.md Prompt 33.

**Every review task these tests act on was opened by ``AgentExecutor`` executing
a real ``ESCALATE``.** A test that inserted its own ``ReviewTask`` would post
corrections against a payload shape this project does not produce, and — worse
for this file specifically — would not have left behind the ``agent_run``,
``risk_finding`` and ``quote_event`` rows the correction path reads and rewrites.
The loop that re-enters at the end of ``TestTheLoopCloses`` is the same executor
that escalated in the arrangement.

**No model call is made and none can be.** The re-entry path can only reach
``ACCEPT`` or ``ESCALATE`` — a chase needs an outstanding field and the gate
requires there to be none — so the executor is built with no drafter at all, and
a code path that tried to draft would raise ``DrafterNotConfiguredError`` rather
than quietly spend money. ``conftest`` forces ``LLM__MODE=replay`` regardless.

Two assertions here are mutation-checked rather than merely asserted, because
both would pass against an implementation that did nothing:
``test_the_correction_row_captures_what_the_agent_believed`` reads the confidence
and the tier *out of the row the executor wrote* and fails if the correction
merely echoes the reviewer, and
``test_a_re_evaluation_never_shares_the_instant_it_supersedes`` pins the
one-microsecond rule in ``corrections._evaluation_instant`` by running the whole
flow on a clock that never moves.

Two tests — one per endpoint — assert a **limitation** rather than a behaviour,
and say so in their own docstrings: an evaluation that clears the last finding
writes no rows and is therefore invisible to the state builder. They exist so
that closing that seam fails here loudly instead of passing unnoticed.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.decision.agent_types import EscalationReason
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.correction_model import Correction
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.offer_model import Offer
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.domain.task_models import ReviewStatus, ReviewTask
from titrate.infra.clock import VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.main import create_app
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.executor import AgentExecutor
from titrate.presentation.routes import corrections, review
from titrate.presentation.routes.corrections import REVIEWER_CONFIDENCE

NOW = VIRTUAL_EPOCH

RAW_TEXT = (
    "Kigali Pharma Distribution Ltd — quotation Q-2026-0184\n"
    "1. amoxicillin 500 mg capsule, pack of 100, 5,000 packs, CIF.\n"
    "Shelf life 36 months from delivery. Price to follow under separate cover.\n"
)

#: A line the agent read completely and confidently. Individual tests knock out
#: the one or two fields whose absence they need.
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
}

#: What the extractor scored every field at. 0.950 is spec §7.3's ``verbatim``,
#: which is what makes the reviewer's 1.000 visibly a different thing.
EXTRACTED_SCORE = "0.950"

REQUIRED = (
    "inn",
    "strength_value",
    "strength_unit",
    "dosage_form",
    "pack_size",
    "quantity",
    "unit_price",
    "currency",
    "incoterm",
    "shelf_life_months",
)


# --------------------------------------------------------------------- scaffolding


@pytest.fixture
def app(db_session: Session, settings: Settings) -> Iterator[FastAPI]:
    """The real app with both routers, on the test's rolled-back session."""
    application = create_app(settings=settings)
    application.include_router(review.router)
    application.include_router(corrections.router)
    application.dependency_overrides[get_session] = lambda: db_session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(NOW)
    application.dependency_overrides[get_settings] = lambda: settings
    yield application
    application.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _supplier(session: Session) -> Supplier:
    supplier = Supplier(
        name="Kigali Pharma Distribution Ltd",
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


def _scores(line: dict[str, Any]) -> dict[str, str]:
    """The per-field confidence map the pipeline would have persisted for ``line``.

    Derived from which fields the line actually states, because that is what
    ``enrichment/pipeline.py`` does: a field the document never stated is
    *outstanding* and has no score at all (spec §7.3).
    """
    return {name: EXTRACTED_SCORE for name in REQUIRED if line.get(name) is not None}


def _quote(
    session: Session,
    *,
    line: dict[str, Any] | None = None,
    raw_text: str = RAW_TEXT,
    match_tier: str = "exact",
    similarity: float | None = None,
) -> Quote:
    """One quotation with one line, at ``ASSESSED``, walked there through ``transition``.

    ``similarity`` rides on the ``EXTRACTED`` transition inside a ``MatchTrace``
    shaped exactly as ``enrichment/pipeline.py`` writes one, which is the only
    place ``MatchResult.similarity`` is persisted (WAVE_4_REPORT §7) and
    therefore the only way the correction path can recompute a fuzzy line's
    match confidence.
    """
    fields = dict(COMPLETE_LINE if line is None else line)
    repository = QuoteRepository(VirtualClock(NOW))
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=_supplier(session).id,
            source_type="pdf",
            source_uri="file:///corpus/train/quote-0184.pdf",
            raw_text=raw_text,
            received_at=NOW,
        ),
    )
    session.add(
        QuoteLine(
            quote_id=quote.id,
            line_no=1,
            matched_product_id=_product(session).id,
            match_tier=match_tier,
            confidence=Decimal(EXTRACTED_SCORE),
            field_confidence=_scores(fields),
            **fields,
        )
    )
    session.flush()
    payload: dict[str, Any] | None = None
    if similarity is not None:
        payload = {
            "matching": {"traces": [{"line_no": 1, "tier": match_tier, "similarity": similarity}]}
        }
    repository.transition(
        session, quote.id, QuoteStatus.EXTRACTED, reason="extracted", payload=payload
    )
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    return quote


def _executor(settings: Settings, at: datetime = NOW) -> AgentExecutor:
    """No drafter, deliberately: nothing in this file may reach a model."""
    return AgentExecutor(clock=VirtualClock(at), settings=settings)


#: The default arrangement: everything read except the shelf life. It is
#: deliberately *incomplete* — a complete, confident, risk-clear quotation is
#: accepted by the executor and never produces a review task at all — and
#: deliberately incomplete on a field the tests below do not correct, so that a
#: correction to ``unit_price`` leaves the quotation outstanding and the task
#: open. The tests that want the loop to close knock out ``unit_price`` instead.
INCOMPLETE_LINE: dict[str, Any] = {**COMPLETE_LINE, "shelf_life_months": None}


def _escalate_on_round_budget(
    session: Session, settings: Settings, *, line: dict[str, Any] | None = None, **kwargs: Any
) -> tuple[Quote, ReviewTask]:
    """A real ``ROUND_BUDGET_EXHAUSTED`` escalation over an incomplete quotation."""
    quote = _quote(session, line=INCOMPLETE_LINE if line is None else line, **kwargs)
    runs = AgentRunRepository()
    runs.start_run(session, quote.id, clock=VirtualClock(NOW), settings=settings)
    for _ in range(settings.agent.rounds_budget):
        runs.increment_round(session, quote.id)
    _executor(settings).run_round(session, quote.id)
    session.expire_all()
    return quote, _task_for(session, quote.id)


def _escalate_on_risk(
    session: Session,
    settings: Settings,
    report_for: Callable[[UUID], RiskReport],
    **kwargs: Any,
) -> tuple[Quote, ReviewTask]:
    """A real risk escalation: the executor opens the task, not this test."""
    quote = _quote(session, **kwargs)
    persist_risk(
        report_for(quote.lines[0].id), session, quote_id=quote.id, evaluated_at_virtual=NOW
    )
    session.flush()
    _executor(settings).run_round(session, quote.id)
    session.expire_all()
    return quote, _task_for(session, quote.id)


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


def _short_shelf_life(line_id: UUID) -> RiskReport:
    """The one finding in this file the rule engine really produces.

    ``SHELF_LIFE_BELOW_MIN`` fires on ``risk.min_shelf_life_months`` = 24, so a
    re-evaluation reproduces it from the row rather than from this report — which
    is what makes the two timestamps in
    ``test_a_re_evaluation_never_shares_the_instant_it_supersedes`` comparable.
    """
    return RiskReport(
        (
            RiskFinding(
                rule_code=str(RuleCode.SHELF_LIFE_BELOW_MIN),
                severity=Severity.BLOCKING,
                line_id=line_id,
                observed_value="12 months",
                expected_bound="at least 24 months",
                message="shelf life below the configured minimum",
            ),
        )
    )


def _two_advisory(line_id: UUID) -> RiskReport:
    """Two advisory findings, so overriding one leaves an evaluation to write."""
    return RiskReport(
        (
            *_advisory(line_id),
            RiskFinding(
                rule_code=str(RuleCode.CURRENCY_UNEXPECTED),
                severity=Severity.ADVISORY,
                line_id=line_id,
                observed_value="EUR",
                expected_bound="USD, as this supplier has quoted before",
                message="currency differs from this supplier's history",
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
                observed_value="45 days",
                expected_bound="at most 180 days",
                message="lead time is long for this product",
            ),
        )
    )


def _task_for(session: Session, quote_id: UUID) -> ReviewTask:
    return session.execute(select(ReviewTask).where(ReviewTask.quote_id == quote_id)).scalar_one()


def _form(line: QuoteLine, **overrides: str) -> dict[str, str]:
    """The middle pane's form, posted back with ``overrides`` applied.

    Built from the row exactly as ``review_detail.html`` renders it — every
    editable cell, whether or not it was touched — so a test posts what a browser
    posts and the endpoint's "which of these actually changed" logic is exercised
    rather than bypassed.
    """
    posted = {
        f"line.{line.id}.{name}": review._render_value(getattr(line, name))
        for name in review.FIELD_ORDER
    }
    for name, value in overrides.items():
        # ``reviewer`` and friends are the form's own fields, not a line's; only
        # a name the middle pane renders as a cell gets the line prefix.
        posted[f"line.{line.id}.{name}" if name in review.FIELD_ORDER else name] = value
    return posted


def _corrections(session: Session, line_id: UUID) -> list[Correction]:
    return list(
        session.execute(
            select(Correction)
            .where(Correction.quote_line_id == line_id)
            .order_by(Correction.field_name)
        ).scalars()
    )


def _events(session: Session, quote_id: UUID, event_type: QuoteEventType) -> list[QuoteEvent]:
    return list(
        session.execute(
            select(QuoteEvent)
            .where(QuoteEvent.quote_id == quote_id, QuoteEvent.event_type == event_type.value)
            .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        ).scalars()
    )


def _payload(task: ReviewTask) -> dict[str, Any]:
    return dict(task.payload or {})


def _status(session: Session, quote_id: UUID) -> QuoteStatus:
    """The quotation's status, re-read from the database rather than from a stale row."""
    return session.execute(select(Quote).where(Quote.id == quote_id)).scalar_one().status


def _scored(line: QuoteLine) -> dict[str, Any]:
    """``quote_line.field_confidence``, which is only ``NULL`` on an unscored line."""
    assert line.field_confidence is not None, "the arrangement scores every line"
    return line.field_confidence


def _run(session: Session, quote_id: UUID) -> AgentRun:
    return session.execute(select(AgentRun).where(AgentRun.quote_id == quote_id)).scalar_one()


# ============================================ the demonstration: the loop closes


class TestTheLoopCloses:
    """Spec §9.3: *"the single most important thing to demonstrate"*."""

    def test_correcting_the_last_outstanding_field_re_enters_the_loop_and_accepts(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(
            db_session, settings, line={**COMPLETE_LINE, "unit_price": None}
        )
        assert quote.status is QuoteStatus.IN_REVIEW
        assert _run(db_session, quote.id).state == AgentRunState.ESCALATED.value
        line = quote.lines[0]

        response = client.post(
            f"/review/{task.id}/correct",
            data=_form(line, unit_price="1.2345", reviewer="ada"),
        )

        assert response.status_code == 200
        db_session.expire_all()
        assert _status(db_session, quote.id) is QuoteStatus.ACCEPTED
        assert _run(db_session, quote.id).state == AgentRunState.RESOLVED.value
        assert task.status == ReviewStatus.RESOLVED.value
        assert task.resolved_by == "ada"
        assert task.resolved_at_virtual == NOW
        # The ACCEPT wrote the offer, which is the thing that makes "the loop
        # re-entered" a commercial fact rather than a status change.
        offers = db_session.execute(select(Offer).where(Offer.quote_id == quote.id)).scalars()
        assert [offer.unit_price for offer in offers] == [Decimal("1.2345")]

    def test_the_result_page_says_the_loop_re_entered_and_what_it_chose(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(
            db_session, settings, line={**COMPLETE_LINE, "unit_price": None}
        )

        html = client.post(
            f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="1.2345")
        ).text

        assert "The loop re-entered" in html
        assert "ACCEPT" in html
        assert QuoteStatus.ACCEPTED.value in html

    def test_the_quote_walks_in_review_to_assessed_before_the_loop_runs(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Spec §3.4 draws IN_REVIEW -> ASSESSED for exactly this, and every edge
        # is an event. Without the intermediate hop the ACCEPT would be an
        # undrawn IN_REVIEW -> ACTIONABLE and the trace would skip a state the
        # quotation really passed through.
        quote, task = _escalate_on_round_budget(
            db_session, settings, line={**COMPLETE_LINE, "unit_price": None}
        )

        client.post(f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="1.2345"))

        walked = [
            (event.payload["from"], event.payload["to"])
            for event in _events(db_session, quote.id, QuoteEventType.STATE_CHANGE)
        ]
        assert walked[-3:] == [
            (QuoteStatus.IN_REVIEW.value, QuoteStatus.ASSESSED.value),
            (QuoteStatus.ASSESSED.value, QuoteStatus.ACTIONABLE.value),
            (QuoteStatus.ACTIONABLE.value, QuoteStatus.ACCEPTED.value),
        ]

    def test_correcting_a_non_final_field_leaves_the_task_open(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None, "shelf_life_months": None},
        )
        line = quote.lines[0]

        response = client.post(
            f"/review/{task.id}/correct", data=_form(line, shelf_life_months="36")
        )

        assert response.status_code == 200
        db_session.expire_all()
        assert task.status == ReviewStatus.PENDING.value
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW
        assert line.shelf_life_months == 36
        assert line.unit_price is None
        assert "The loop did not re-enter" in response.text
        assert "unit_price" in response.text

    def test_a_task_left_open_records_what_changed(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # plan.md Prompt 33 item 2: "if still incomplete, keep the task open and
        # record what changed". Recorded on the task, so a reviewer coming back
        # to it reads its history where the task is.
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None, "shelf_life_months": None},
        )

        client.post(
            f"/review/{task.id}/correct",
            data=_form(quote.lines[0], shelf_life_months="36", reviewer="grace"),
        )

        db_session.expire_all()
        recorded = _payload(task)["corrections"]
        assert [item["field"] for item in recorded] == ["shelf_life_months"]
        assert recorded[0]["to"] == "36"
        assert recorded[0]["reviewer"] == "grace"

    def test_a_quotation_still_carrying_a_blocking_finding_does_not_re_enter(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Complete after the correction, but not risk-clear. Spec §9.3's
        # condition is both, and the page names which half failed.
        quote = _quote(db_session, line={**COMPLETE_LINE, "shelf_life_months": None})
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )
        db_session.flush()
        _executor(settings).run_round(db_session, quote.id)
        db_session.expire_all()
        task = _task_for(db_session, quote.id)

        response = client.post(
            f"/review/{task.id}/correct", data=_form(quote.lines[0], shelf_life_months="36")
        )

        db_session.expire_all()
        assert task.status == ReviewStatus.PENDING.value
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW
        assert "risk is not clear" in response.text

    def test_a_re_evaluation_never_shares_the_instant_it_supersedes(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """The one-microsecond rule, on a clock that never moves.

        ``risk_finding`` is append-only and the state builder reads only the rows
        carrying the maximum ``created_at_virtual``, so a re-evaluation stamped
        at the same instant as the escalation's is *unioned* with it rather than
        replacing it. Every clock in this file is frozen at ``NOW`` — the
        ordinary case for a reviewer working a demo — so without
        ``_evaluation_instant`` the latest evaluation here would hold two copies
        of one finding and the report would grow on every correction.
        """
        quote, task = _escalate_on_risk(
            db_session,
            settings,
            _short_shelf_life,
            line={**COMPLETE_LINE, "shelf_life_months": 12},
        )
        assert task.reason_code == EscalationReason.RISK_BLOCKING.value

        client.post(f"/review/{task.id}/correct", data=_form(quote.lines[0], incoterm="FOB"))

        db_session.expire_all()
        stamps = sorted(
            {
                row.created_at_virtual
                for row in db_session.execute(
                    select(RiskFindingRow).where(RiskFindingRow.quote_id == quote.id)
                ).scalars()
            }
        )
        assert len(stamps) == 2, "the re-evaluation must not share the escalation's instant"
        assert stamps[1] > stamps[0]
        # And the current report is the new evaluation alone, not both unioned.
        assert _latest_codes(db_session, quote.id) == [str(RuleCode.SHELF_LIFE_BELOW_MIN)]

    def test_a_correction_that_clears_the_last_finding_cannot_yet_tell_the_loop(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """The one seam this task could not close from the files it owns.

        ``risk_finding`` has no evaluation identity: an evaluation *is* its rows.
        A re-evaluation that finds nothing therefore writes nothing and is
        indistinguishable from no evaluation at all, so
        ``state_builder._latest_risk_report`` keeps returning the superseded set
        and the loop is never told the quotation is clean. The correction itself
        lands — the shelf life is fixed, the ``correction`` row is written, and
        the ``RISK_EVAL`` event records the clean evaluation — but the quotation
        stays with the reviewer.

        **Invert this test when the handoff lands.** It asserts the current,
        honest behaviour and exists so that closing the seam fails here loudly
        rather than passing unnoticed.
        """
        quote, task = _escalate_on_risk(
            db_session,
            settings,
            _short_shelf_life,
            line={**COMPLETE_LINE, "shelf_life_months": 12},
        )

        response = client.post(
            f"/review/{task.id}/correct", data=_form(quote.lines[0], shelf_life_months="36")
        )

        db_session.expire_all()
        assert quote.lines[0].shelf_life_months == 36
        # The clean evaluation is on the record even though the table cannot hold it.
        assert _events(db_session, quote.id, QuoteEventType.RISK_EVAL)[-1].payload["findings"] == []
        # ...and the reviewer is told, rather than left wondering.
        assert "could not be told" in response.text
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW
        assert task.status == ReviewStatus.PENDING.value


# ================================================================ the correction row


class TestTheCorrectionRow:
    """Spec §9.1: *"the most important table in the system"*."""

    def test_the_correction_row_captures_what_the_agent_believed(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        line = quote.lines[0]
        # Read off the row rather than restated, so this cannot pass against an
        # implementation that echoes the reviewer's own submission back.
        agent_price = line.unit_price
        agent_confidence = Decimal(_scored(line)["unit_price"])
        agent_tier = line.match_tier
        assert agent_price == Decimal("1.2345")
        assert agent_tier == "exact"

        client.post(f"/review/{task.id}/correct", data=_form(line, unit_price="0.9900"))

        rows = _corrections(db_session, line.id)
        assert len(rows) == 1
        row = rows[0]
        assert row.field_name == "unit_price"
        assert row.agent_value == str(agent_price)
        assert row.corrected_value == "0.9900"
        assert row.agent_confidence == agent_confidence
        assert row.match_tier == agent_tier
        assert row.review_task_id == task.id

    def test_the_captured_confidence_is_the_one_the_correction_then_destroys(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # The whole reason the column exists: after the write, the line no longer
        # holds the number, so nothing joining to it later could recover it.
        quote, task = _escalate_on_round_budget(db_session, settings)
        line = quote.lines[0]

        client.post(f"/review/{task.id}/correct", data=_form(line, unit_price="0.9900"))

        db_session.expire_all()
        assert Decimal(_scored(line)["unit_price"]) == REVIEWER_CONFIDENCE
        assert _corrections(db_session, line.id)[0].agent_confidence == Decimal(EXTRACTED_SCORE)

    def test_one_row_is_written_per_changed_field_and_none_for_the_rest(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None, "shelf_life_months": None},
        )
        line = quote.lines[0]

        client.post(
            f"/review/{task.id}/correct",
            data=_form(line, unit_price="1.2345", shelf_life_months="36"),
        )

        assert [row.field_name for row in _corrections(db_session, line.id)] == [
            "shelf_life_months",
            "unit_price",
        ]

    def test_a_field_the_agent_never_extracted_has_no_confidence_to_record(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # NULL rather than the line's overall score. A field the extractor never
        # produced has no confidence, and lending it the line's would put a
        # number nobody measured into the table calibration is computed from —
        # and would make spec §10.3's alert 2 fire on a value never asserted.
        quote, task = _escalate_on_round_budget(
            db_session, settings, line={**COMPLETE_LINE, "unit_price": None}
        )
        line = quote.lines[0]
        assert "unit_price" not in _scored(line)

        client.post(f"/review/{task.id}/correct", data=_form(line, unit_price="1.2345"))

        row = _corrections(db_session, line.id)[0]
        assert row.agent_value is None
        assert row.agent_confidence is None

    def test_clearing_a_field_is_a_correction_the_table_can_hold(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # spec §9.1 makes corrected_value NOT NULL, so a cleared field stores the
        # JSON null literal. If SQLAlchemy wrote SQL NULL instead, the INSERT
        # would violate the constraint and this test would fail at the flush.
        quote, task = _escalate_on_round_budget(db_session, settings)
        line = quote.lines[0]

        client.post(f"/review/{task.id}/correct", data=_form(line, incoterm=""))

        db_session.expire_all()
        row = _corrections(db_session, line.id)[0]
        assert row.field_name == "incoterm"
        assert row.corrected_value is None
        assert line.incoterm is None
        # A cleared field has no value to be confident about, so it loses its
        # score and returns to the outstanding set rather than scoring 1.000.
        assert "incoterm" not in _scored(line)

    def test_resubmitting_the_form_unedited_writes_nothing(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        line = quote.lines[0]

        response = client.post(f"/review/{task.id}/correct", data=_form(line))

        assert response.status_code == 200
        assert _corrections(db_session, line.id) == []
        assert "no field was changed" in response.text


# ===================================================================== the event


class TestTheCorrectionEvent:
    """plan.md Prompt 33 item 5 — what spec §10.3's alert 2 consumes."""

    def test_a_correction_event_carries_both_values_and_the_agents_confidence(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        client.post(
            f"/review/{task.id}/correct",
            data=_form(quote.lines[0], unit_price="0.9900", reviewer="ada"),
        )

        events = _events(db_session, quote.id, QuoteEventType.CORRECTION)
        assert len(events) == 1
        payload = events[0].payload
        assert payload["field"] == "unit_price"
        assert payload["from_value"] == "1.2345"
        assert payload["to_value"] == "0.9900"
        # The confidence at *extraction* — the number alert 2 filters on, and the
        # one the correction has just overwritten on the line.
        assert Decimal(payload["confidence_at_extraction"]) == Decimal(EXTRACTED_SCORE)
        assert payload["line_no"] == 1
        assert payload["reviewer"] == "ada"
        assert payload["review_task_id"] == str(task.id)

    def test_the_event_is_stamped_on_both_clocks(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        client.post(f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="0.9900"))

        event = _events(db_session, quote.id, QuoteEventType.CORRECTION)[0]
        assert event.created_at_virtual == NOW
        assert event.created_at_real is not None

    def test_one_event_per_changed_field(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None, "shelf_life_months": None},
        )

        client.post(
            f"/review/{task.id}/correct",
            data=_form(quote.lines[0], unit_price="1.2345", shelf_life_months="36"),
        )

        events = _events(db_session, quote.id, QuoteEventType.CORRECTION)
        assert sorted(event.payload["field"] for event in events) == [
            "shelf_life_months",
            "unit_price",
        ]

    def test_the_batch_is_also_recorded_as_one_action_event(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        client.post(f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="0.9900"))

        actions = [
            event
            for event in _events(db_session, quote.id, QuoteEventType.ACTION)
            if event.payload["action"] == "CORRECT"
        ]
        assert len(actions) == 1
        assert actions[0].payload["detail"]["reentered"] is False


# ================================================================ confidence


class TestConfidenceIsRecomputed:
    def test_a_corrected_field_scores_above_every_extraction_provenance(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        line = quote.lines[0]

        client.post(f"/review/{task.id}/correct", data=_form(line, unit_price="0.9900"))

        db_session.expire_all()
        assert Decimal(_scored(line)["unit_price"]) == REVIEWER_CONFIDENCE
        # The line stays at the weakest of its remaining fields — the correction
        # raises one field, it does not launder the rest.
        assert line.confidence == Decimal(EXTRACTED_SCORE)

    def test_the_match_component_is_recovered_from_the_trace_not_guessed(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """A fuzzy line's match confidence is 0.70 + 0.25 x similarity (spec §7.1).

        ``quote_line`` has no column for similarity, so the number can only come
        from the ``MatchTrace`` in the extraction event. An implementation that
        fell back to the tier's floor would compute 0.700 here, which is below
        ``auto_accept_min`` — so this test also proves the fallback is not what
        ran.
        """
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None},
            match_tier="fuzzy",
            similarity=0.96,
        )
        line = quote.lines[0]

        client.post(f"/review/{task.id}/correct", data=_form(line, unit_price="1.2345"))

        db_session.expire_all()
        # min(0.70 + 0.25*0.96, 0.950) = min(0.940, 0.950)
        assert line.confidence == Decimal("0.940")

    def test_a_line_below_auto_accept_min_re_enters_and_is_escalated_again(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """Complete and risk-clear is the gate; accepting is the policy's call.

        With no trace to recover the similarity from, an ``embedding`` line falls
        back to that tier's floor of 0.550 — under ``auto_accept_min``. The loop
        is still handed the quotation back, and it escalates ``LOW_CONFIDENCE``,
        which is the correct outcome and the reason the gate is not "and the
        policy will accept".
        """
        quote, task = _escalate_on_round_budget(
            db_session,
            settings,
            line={**COMPLETE_LINE, "unit_price": None},
            match_tier="embedding",
        )

        response = client.post(
            f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="1.2345")
        )

        db_session.expire_all()
        assert "The loop re-entered" in response.text
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW
        assert task.status == ReviewStatus.RESOLVED.value
        reopened = db_session.execute(
            select(ReviewTask).where(
                ReviewTask.quote_id == quote.id,
                ReviewTask.status == ReviewStatus.PENDING.value,
            )
        ).scalar_one()
        assert reopened.reason_code == EscalationReason.LOW_CONFIDENCE.value


# ==================================================================== override


class TestOverride:
    def test_an_override_without_a_reason_is_rejected(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        _, task = _escalate_on_risk(db_session, settings, _advisory)

        response = client.post(
            f"/review/{task.id}/override", data={"rule_code": str(RuleCode.LEAD_TIME_EXCESSIVE)}
        )

        assert response.status_code == 400
        assert "reason" in response.text
        db_session.expire_all()
        assert task.status == ReviewStatus.PENDING.value
        assert "overrides" not in _payload(task)

    def test_a_blocking_finding_cannot_be_overridden(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_risk(db_session, settings, _blocking)

        response = client.post(
            f"/review/{task.id}/override",
            data={
                "rule_code": str(RuleCode.PRICE_OUTSIDE_BAND),
                "reason": "the band is wrong, this supplier ships a different pack",
            },
        )

        assert response.status_code == 400
        assert "BLOCKING" in response.text
        db_session.expire_all()
        # Nothing was set aside: the finding is still the one in force.
        assert task.status == ReviewStatus.PENDING.value
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW
        assert _latest_codes(db_session, quote.id) == [str(RuleCode.PRICE_OUTSIDE_BAND)]

    def test_an_override_sets_the_finding_aside(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """Overriding writes a fresh evaluation that omits the finding.

        Two advisory findings, and only one is overridden — so the replacement
        evaluation has a row to write and the supersession is expressible. The
        case where it is not is
        ``test_overriding_the_last_finding_cannot_yet_clear_the_quotation``.
        """
        quote, task = _escalate_on_risk(db_session, settings, _two_advisory)
        assert task.reason_code == EscalationReason.RISK_ADVISORY.value

        response = client.post(
            f"/review/{task.id}/override",
            data={
                "rule_code": str(RuleCode.LEAD_TIME_EXCESSIVE),
                "reason": "45 days is normal for this INN out of this corridor",
                "reviewer": "ada",
            },
        )

        assert response.status_code == 200
        db_session.expire_all()
        assert _latest_codes(db_session, quote.id) == [str(RuleCode.CURRENCY_UNEXPECTED)]
        overrides = _payload(task)["overrides"]
        assert overrides[0]["reason"] == "45 days is normal for this INN out of this corridor"
        assert overrides[0]["reviewer"] == "ada"
        assert task.status == ReviewStatus.RESOLVED.value

    def test_overriding_the_last_finding_cannot_yet_clear_the_quotation(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        """The same seam the correction path hits — see
        ``test_a_correction_that_clears_the_last_finding_cannot_yet_tell_the_loop``.

        The override is recorded in full and the task is resolved, but with no
        finding left to write the replacement evaluation is empty, and an empty
        evaluation is not expressible in ``risk_finding``. **Invert this test
        when the handoff lands.**
        """
        quote, task = _escalate_on_risk(db_session, settings, _advisory)

        response = client.post(
            f"/review/{task.id}/override",
            data={"rule_code": str(RuleCode.LEAD_TIME_EXCESSIVE), "reason": "normal for this INN"},
        )

        assert response.status_code == 200
        db_session.expire_all()
        assert task.status == ReviewStatus.RESOLVED.value
        assert _payload(task)["overrides"][0]["reason"] == "normal for this INN"
        assert "could not be told" in response.text
        assert _status(db_session, quote.id) is QuoteStatus.IN_REVIEW

    def test_an_override_is_never_silent(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_risk(db_session, settings, _two_advisory)

        client.post(
            f"/review/{task.id}/override",
            data={
                "rule_code": str(RuleCode.LEAD_TIME_EXCESSIVE),
                "reason": "45 days is normal for this INN",
                "reviewer": "ada",
            },
        )

        overridden = [
            event
            for event in _events(db_session, quote.id, QuoteEventType.ACTION)
            if event.payload["action"] == "OVERRIDE"
        ]
        assert len(overridden) == 1
        detail = overridden[0].payload["detail"]
        assert detail["reason"] == "45 days is normal for this INN"
        assert detail["rule_code"] == str(RuleCode.LEAD_TIME_EXCESSIVE)
        assert detail["reviewer"] == "ada"
        # And a RISK_EVAL naming the override, so the trace explains why the
        # finding stopped being in force rather than leaving it unexplained.
        evals = _events(db_session, quote.id, QuoteEventType.RISK_EVAL)
        assert evals[-1].payload["trigger"].startswith("reviewer override")

    def test_a_rule_that_is_not_in_force_cannot_be_overridden(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        response = client.post(
            f"/review/{task.id}/override",
            data={"rule_code": str(RuleCode.CURRENCY_UNEXPECTED), "reason": "EUR is fine"},
        )

        assert response.status_code == 400
        assert "no current finding" in response.text

    def test_the_superseded_finding_is_not_deleted(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # risk_finding is append-only. An override writes a fresh evaluation
        # omitting the finding; the row it set aside stays on the record, which
        # is what keeps "why was this flagged before the override" answerable.
        quote, task = _escalate_on_risk(db_session, settings, _two_advisory)

        client.post(
            f"/review/{task.id}/override",
            data={"rule_code": str(RuleCode.LEAD_TIME_EXCESSIVE), "reason": "normal"},
        )

        surviving = db_session.execute(
            select(RiskFindingRow).where(
                RiskFindingRow.quote_id == quote.id,
                RiskFindingRow.rule_code == str(RuleCode.LEAD_TIME_EXCESSIVE),
            )
        ).scalars()
        assert len(list(surviving)) == 1


def _latest_codes(session: Session, quote_id: UUID) -> list[str]:
    latest = (
        select(func.max(RiskFindingRow.created_at_virtual))
        .where(RiskFindingRow.quote_id == quote_id)
        .scalar_subquery()
    )
    return sorted(
        row.rule_code
        for row in session.execute(
            select(RiskFindingRow).where(
                RiskFindingRow.quote_id == quote_id,
                RiskFindingRow.created_at_virtual == latest,
            )
        ).scalars()
    )


# ====================================================== force-escalate and dismiss


class TestForceEscalate:
    def test_it_stops_the_loop_and_leaves_the_task_open(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        AgentRunRepository().set_next_wake(db_session, quote.id, NOW + timedelta(hours=48))
        db_session.flush()

        response = client.post(
            f"/review/{task.id}/escalate",
            data={"reason": "this supplier is under review", "reviewer": "ada"},
        )

        assert response.status_code == 200
        db_session.expire_all()
        run = _run(db_session, quote.id)
        assert run.state == AgentRunState.ESCALATED.value
        assert run.next_wake_virtual is None
        assert task.status == ReviewStatus.PENDING.value

    def test_it_records_the_reviewer_and_the_reason(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        client.post(
            f"/review/{task.id}/escalate",
            data={"reason": "supplier under review", "reviewer": "grace"},
        )

        forced = [
            event
            for event in _events(db_session, quote.id, QuoteEventType.ACTION)
            if event.payload["action"] == "FORCE_ESCALATE"
        ]
        assert len(forced) == 1
        assert forced[0].payload["detail"]["reason"] == "supplier under review"
        assert forced[0].payload["detail"]["reviewer"] == "grace"


class TestDismiss:
    def test_it_closes_the_task_and_changes_nothing_else(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        before = quote.status

        response = client.post(
            f"/review/{task.id}/dismiss", data={"reason": "duplicate", "reviewer": "ada"}
        )

        assert response.status_code == 200
        db_session.expire_all()
        assert task.status == ReviewStatus.DISMISSED.value
        assert task.resolved_by == "ada"
        assert task.resolved_at_virtual == NOW
        assert quote.status is before
        assert _run(db_session, quote.id).state == AgentRunState.ESCALATED.value

    def test_a_dismissed_task_leaves_the_queue(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        _, task = _escalate_on_round_budget(db_session, settings)

        client.post(f"/review/{task.id}/dismiss", data={"reason": "duplicate"})

        assert str(task.id) not in client.get("/review").text

    def test_a_dismissal_is_recorded(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        client.post(f"/review/{task.id}/dismiss", data={"reason": "duplicate of Q-2026-0181"})

        dismissed = [
            event
            for event in _events(db_session, quote.id, QuoteEventType.ACTION)
            if event.payload["action"] == "DISMISS"
        ]
        assert len(dismissed) == 1
        assert dismissed[0].payload["detail"]["reason"] == "duplicate of Q-2026-0181"


# ============================================================== the seam to Prompt 32


class TestTheFormsLineUp:
    """The endpoints and the markup that posts to them, checked against each other."""

    def test_the_middle_panes_form_posts_where_this_module_listens(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Prompt 32 renders the correction form and Prompt 33 answers it. Read
        # off the rendered page rather than off a constant, so a change to either
        # side that broke the pairing fails here rather than in a browser.
        _, task = _escalate_on_round_budget(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert f'action="/review/{task.id}/correct"' in html
        assert client.post(f"/review/{task.id}/correct", data={}).status_code == 200

    def test_the_actions_partial_renders_and_posts_to_all_three_endpoints(
        self, db_session: Session, settings: Settings
    ) -> None:
        """The partial review_detail.html has yet to include — see this wave's handoff.

        Rendered directly against the detail view's own context shape, because a
        partial nobody includes is a partial nobody would notice was broken.
        """
        _, task = _escalate_on_risk(db_session, settings, _advisory)
        findings = [
            review.Finding(
                rule_code=str(RuleCode.LEAD_TIME_EXCESSIVE),
                severity=str(Severity.ADVISORY),
                observed_value="45 days",
                expected_bound="at most 180 days",
                message="lead time is long",
                line_no="line 1",
                created_at_virtual=NOW,
            )
        ]

        html = review.templates.get_template("_review_actions.html").render(
            task=task, findings=findings
        )

        assert f'action="/review/{task.id}/override"' in html
        assert f'action="/review/{task.id}/escalate"' in html
        assert f'action="/review/{task.id}/dismiss"' in html
        assert str(RuleCode.LEAD_TIME_EXCESSIVE) in html
        # The mandatory reason is stated on the control, not only in the error.
        assert "(required)" in html

    def test_a_blocking_finding_is_never_offered_for_override(
        self, db_session: Session, settings: Settings
    ) -> None:
        _, task = _escalate_on_risk(db_session, settings, _blocking)
        findings = [
            review.Finding(
                rule_code=str(RuleCode.PRICE_OUTSIDE_BAND),
                severity=str(Severity.BLOCKING),
                observed_value="EUR 1.2345",
                expected_bound="EUR 0.7464 - EUR 0.9000",
                message="unit price outside the trailing band",
                line_no="line 1",
                created_at_virtual=NOW,
            )
        ]

        html = review.templates.get_template("_review_actions.html").render(
            task=task, findings=findings
        )

        assert str(RuleCode.PRICE_OUTSIDE_BAND) not in html
        assert "nothing to" in html


# ================================================================ refusals


class TestRefusals:
    def test_an_unknown_task_is_a_404(self, client: TestClient) -> None:
        response = client.post(f"/review/{uuid4()}/correct", data={})
        assert response.status_code == 404

    def test_a_task_that_is_already_resolved_cannot_be_acted_on_again(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)
        client.post(f"/review/{task.id}/dismiss", data={})

        response = client.post(
            f"/review/{task.id}/correct", data=_form(quote.lines[0], unit_price="0.9900")
        )

        assert response.status_code == 409
        assert _corrections(db_session, quote.lines[0].id) == []

    def test_a_line_from_another_quotation_is_refused(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        _, task = _escalate_on_round_budget(db_session, settings)
        other = _quote(db_session)

        response = client.post(
            f"/review/{task.id}/correct", data={f"line.{other.lines[0].id}.unit_price": "0.10"}
        )

        assert response.status_code == 400
        assert "does not belong" in response.text
        assert _corrections(db_session, other.lines[0].id) == []

    def test_a_field_that_is_not_editable_is_refused(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        response = client.post(
            f"/review/{task.id}/correct", data={f"line.{quote.lines[0].id}.match_tier": "llm"}
        )

        assert response.status_code == 400
        assert "not an editable field" in response.text

    def test_a_number_that_is_not_a_number_is_refused_by_name(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings)

        response = client.post(
            f"/review/{task.id}/correct",
            data=_form(quote.lines[0], unit_price="about a euro"),
        )

        assert response.status_code == 400
        assert "unit_price" in response.text
        assert _corrections(db_session, quote.lines[0].id) == []

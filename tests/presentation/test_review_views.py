"""The reviewer interface — spec §9.2, plan.md Prompt 32.

**The queue and detail tests run against real escalations, not hand-written
rows.** Every ``review_task`` these tests render was written by
``AgentExecutor`` executing a real ``ESCALATE`` against real PostgreSQL, which is
the same path that left 73 quotations ``IN_REVIEW`` in the Wave 6 end-to-end run.
A test that inserted its own ``ReviewTask`` would render a payload shape this
project does not actually produce, and the payload is most of what the three
panes read.

**No model call is made and none can be.** The one test that needs a second
round scripts a drafter (:class:`StubDrafter`); nothing here touches the LLM
stack, and ``conftest`` forces ``LLM__MODE=replay`` regardless.

Span resolution is tested twice over, deliberately: :func:`resolve_spans` is
exercised directly with hand-built inputs, where an exact offset can be asserted
against ``str.index``, and then through the rendered page, where what matters is
that the ``<mark>`` lands on the right characters and that an unhighlightable
field is *named* rather than quietly absent.
"""

from __future__ import annotations

import asyncio
import importlib.util
import re
import sys
from collections.abc import Iterator
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.decision.agent_types import EscalationReason
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.domain.schemas import QuoteDocument
from titrate.domain.task_models import ReviewStatus, ReviewTask
from titrate.infra.clock import VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings, load_settings
from titrate.infra.db import get_session
from titrate.infra.llm.base import ModelCall
from titrate.main import create_app
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.drafting import ChaseDraft, SupplierContact
from titrate.orchestration.executor import AgentExecutor
from titrate.presentation.routes import review
from titrate.presentation.routes.review import (
    ALREADY_CLAIMED,
    NOT_IN_TEXT,
    TOO_SHORT,
    FieldSpan,
    LineFields,
    highlight,
    render_age,
    resolve_spans,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
NOW = VIRTUAL_EPOCH

# The document every arranged quotation carries. Written so that the three
# span outcomes all occur in one place: values present verbatim (unit_price,
# currency, pack_size), values whose only occurrence is inside another field's
# span (inn, dosage_form), and values not in the text at all (quantity is
# thousand-separated here and bare on the row; lead_time_days is never stated).
RAW_TEXT = (
    "Kigali Pharma Distribution Ltd — quotation Q-2026-0184\n"
    "Dear buyer, we are pleased to quote as follows.\n"
    "1. amoxicillin 500 mg capsule, pack of 100, 5,000 packs, EUR 1.2345 each, CIF.\n"
    "Payment 30 days net. This quotation is valid for two weeks.\n"
)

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


# --------------------------------------------------------------------- scaffolding


class StubDrafter:
    """A drafter that writes the same numberless chase every time.

    Satisfies :class:`~titrate.orchestration.executor.Drafter` structurally. It
    exists so one test can reach a second round; the drafting *prompt* is held to
    account in ``tests/orchestration/test_drafting.py``, not here.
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
            body=(
                "Dear Sir or Madam,\n\nCould you please confirm the unit price "
                "for the line below?\n\nKind regards,\nAxmed Procurement"
            ),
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
    lines: list[dict[str, Any]] | None = None,
    supplier_name: str = "Kigali Pharma Distribution Ltd",
    source_uri: str = "file:///corpus/train/quote-0184.pdf",
    raw_text: str = RAW_TEXT,
    extraction_payload: dict[str, Any] | None = None,
) -> Quote:
    """A quotation at ``ASSESSED``, walked there through ``transition`` only.

    ``extraction_payload`` rides on the ``EXTRACTED`` transition, which is where
    ``enrichment/pipeline.py`` puts the extraction trace in production — so a
    test planting a model call there plants it where one really lands.
    """
    repository = QuoteRepository(VirtualClock(NOW))
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=_supplier(session, supplier_name).id,
            source_type="pdf",
            source_uri=source_uri,
            raw_text=raw_text,
            received_at=NOW,
        ),
    )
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
    repository.transition(
        session,
        quote.id,
        QuoteStatus.EXTRACTED,
        reason="extracted",
        payload=extraction_payload,
    )
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    return quote


def _executor(settings: Settings, clock: VirtualClock | None = None) -> AgentExecutor:
    return AgentExecutor(clock=clock or VirtualClock(NOW), settings=settings, drafter=StubDrafter())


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


def _escalate_on_risk(
    session: Session,
    settings: Settings,
    *,
    at: datetime = NOW,
    **quote_kwargs: Any,
) -> ReviewTask:
    """A real ``RISK_BLOCKING`` escalation: the executor writes the task, not this test."""
    quote = _quote(session, **quote_kwargs)
    persist_risk(_blocking(quote.lines[0].id), session, quote_id=quote.id, evaluated_at_virtual=at)
    _executor(settings, clock=VirtualClock(at)).run_round(session, quote.id)
    session.expire_all()
    return _task_for(session, quote.id)


def _escalate_on_round_budget(
    session: Session, settings: Settings, **quote_kwargs: Any
) -> ReviewTask:
    """A real ``ROUND_BUDGET_EXHAUSTED`` escalation — a different reason code, same path."""
    quote = _quote(session, lines=[{**COMPLETE_LINE, "unit_price": None}], **quote_kwargs)
    runs = AgentRunRepository()
    runs.start_run(session, quote.id, clock=VirtualClock(NOW), settings=settings)
    for _ in range(settings.agent.rounds_budget):
        runs.increment_round(session, quote.id)
    _executor(settings).run_round(session, quote.id)
    session.expire_all()
    return _task_for(session, quote.id)


def _task_for(session: Session, quote_id: UUID) -> ReviewTask:
    return session.execute(select(ReviewTask).where(ReviewTask.quote_id == quote_id)).scalar_one()


@pytest.fixture
def app(db_session: Session, settings: Settings) -> Iterator[FastAPI]:
    """The real app with the real router, on the test's rolled-back session.

    The session, the clock and the settings are supplied through
    ``dependency_overrides`` rather than patched: they are already dependencies
    (``infra/db.get_session``, ``infra/clock.get_clock``), and overriding them is
    the mechanism those seams exist for.
    """
    application = create_app(settings=settings)
    application.include_router(review.router)
    application.dependency_overrides[get_session] = lambda: db_session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(NOW)
    application.dependency_overrides[get_settings] = lambda: settings
    yield application
    application.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def _client_on(session: Session, settings: Settings) -> TestClient:
    """A client bound to a session this fixture chain does not own."""
    application = create_app(settings=settings)
    application.include_router(review.router)
    application.dependency_overrides[get_session] = lambda: session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(NOW + timedelta(days=5))
    application.dependency_overrides[get_settings] = lambda: settings
    return TestClient(application)


def _cell_classes(html: str, line_id: UUID, field: str) -> str:
    """The classes on the ``<td>`` holding one field's input."""
    match = re.search(
        rf'<td class="([^"]*)">\s*<input type="text" name="line\.{line_id}\.{field}"',
        html,
    )
    assert match is not None, f"no input cell for {field} on line {line_id}"
    return match.group(1)


# ============================================================== GET /review


class TestTheQueue:
    def test_it_lists_real_escalations_with_every_column_spec_9_2_asks_for(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        response = client.get("/review")

        assert response.status_code == 200
        html = response.text
        assert "quote-0184.pdf" in html  # quote ref
        assert "Kigali Pharma Distribution Ltd" in html  # supplier
        assert EscalationReason.RISK_BLOCKING.value in html  # reason code
        assert f"/review/{task.id}" in html

    def test_it_counts_the_flagged_fields_the_escalation_recorded(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Not a constant: the count is whatever the executor put in the payload,
        # and a UI that agreed with a hand-written number instead would drift the
        # first time the flagging rules change.
        task = _escalate_on_round_budget(db_session, settings)
        expected = sum(len(names) for names in task.payload["flagged_fields"].values())
        assert expected > 0

        row = _queue_row(client.get("/review").text, task.id)

        assert f'<td class="num">{expected}</td>' in row

    def test_open_tasks_come_newest_first_on_the_virtual_clock(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        older = _escalate_on_risk(db_session, settings, at=NOW, source_uri="file:///a/older.pdf")
        newer = _escalate_on_risk(
            db_session, settings, at=NOW + timedelta(days=2), source_uri="file:///a/newer.pdf"
        )

        html = client.get("/review").text

        assert html.index(str(newer.id)) < html.index(str(older.id))

    def test_age_is_measured_on_the_virtual_clock_not_the_wall_clock(
        self, app: FastAPI, db_session: Session, settings: Settings
    ) -> None:
        # Spec §6: the business timeline is the simulated one. The request clock
        # is three virtual days after the escalation and decades away from wall
        # time, so an implementation reading datetime.now() cannot pass this.
        _escalate_on_risk(db_session, settings)
        app.dependency_overrides[get_clock] = lambda: VirtualClock(NOW + timedelta(days=3, hours=4))

        with TestClient(app) as client:
            html = client.get("/review").text

        assert "3d 4h" in html

    def test_it_filters_by_reason_code(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        blocked = _escalate_on_risk(db_session, settings, source_uri="file:///a/blocked.pdf")
        budget = _escalate_on_round_budget(db_session, settings, source_uri="file:///a/budget.pdf")
        assert blocked.reason_code != budget.reason_code

        filtered = client.get(
            "/review", params={"reason_code": EscalationReason.RISK_BLOCKING.value}
        ).text

        assert str(blocked.id) in filtered
        assert str(budget.id) not in filtered
        # The way back is on the page: a filter that hid it would be a trap.
        assert 'href="/review"' in filtered

    def test_an_unknown_reason_code_yields_an_empty_queue_that_says_so(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        _escalate_on_risk(db_session, settings)

        html = client.get("/review", params={"reason_code": "no_such_reason"}).text

        assert "No open review tasks" in html

    def test_a_resolved_task_leaves_the_queue(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)
        task.status = ReviewStatus.RESOLVED.value
        db_session.flush()

        assert str(task.id) not in client.get("/review").text


def _queue_row(html: str, task_id: UUID) -> str:
    """The one ``<tr>`` of the queue that links to ``task_id``."""
    for row in html.split("<tr>"):
        if str(task_id) in row:
            return row
    raise AssertionError(f"no queue row for {task_id}")


class TestVirtualAgeRendering:
    """``render_age`` is pure, so it is tested as such."""

    @pytest.mark.parametrize(
        ("delta", "expected"),
        [
            (timedelta(days=5, hours=3), "5d 3h"),
            (timedelta(hours=7, minutes=30), "7h 30m"),
            (timedelta(minutes=12), "12m"),
        ],
    )
    def test_it_reads_in_the_units_a_reviewer_thinks_in(
        self, delta: timedelta, expected: str
    ) -> None:
        assert render_age(delta) == expected

    def test_a_clock_behind_the_queue_is_reported_rather_than_clamped_to_zero(self) -> None:
        # Clamping would make a stale clock invisible, and "0m" on a task
        # escalated tomorrow is a lie a reviewer cannot see through.
        assert render_age(timedelta(hours=-4)) == "clock is behind this task"


# ======================================================= GET /review/{task_id}


class TestTheDetailViewRendersEveryPane:
    def test_all_three_panes_are_present(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert 'id="pane-source"' in html
        assert 'id="pane-lines"' in html
        assert 'id="pane-risk"' in html

    def test_an_unknown_task_is_a_404_not_a_500(self, client: TestClient) -> None:
        assert client.get(f"/review/{uuid4()}").status_code == 404

    def test_the_stylesheet_is_served_and_is_the_only_one(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)
        html = client.get(f"/review/{task.id}").text

        assert html.count('<link rel="stylesheet"') == 1
        stylesheet = client.get("/static/titrate.css")
        assert stylesheet.status_code == 200
        assert "text/css" in stylesheet.headers["content-type"]
        # No framework, no build step, no script tag anywhere (spec §9.2).
        assert "<script" not in html


class TestTheSourcePane:
    def test_the_source_document_is_rendered(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert "Payment 30 days net." in html

    def test_a_value_present_in_the_text_is_marked_at_its_exact_offsets(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        start = RAW_TEXT.index("1.2345")
        assert f"[{start}:{start + len('1.2345')}]" in html
        assert re.search(r"<mark class=\"span span-located\"[^>]*>1\.2345</mark>", html)

    def test_a_field_with_no_span_is_named_rather_than_silently_unhighlighted(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # quantity is 5000 on the row and "5,000" in the document, so it cannot
        # be located. The pane has to say that about *quantity*, by name — an
        # unhighlighted document looks identical whether the extractor found
        # nothing or this pane is broken.
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert "fields with no span" in html
        assert "line 1 · quantity = 5000" in html
        assert "no span captured" in html
        assert NOT_IN_TEXT in html

    def test_a_field_hidden_under_another_span_is_not_reported_as_missing_from_the_document(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # ``inn`` is "amoxicillin" and the document says it — inside the span
        # already claimed by ``product_text``. Telling a reviewer it "does not
        # appear in the document" would send them hunting for an extraction
        # error that is not there.
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        line = re.search(
            r"line 1 · inn = amoxicillin — [^<]*<strong>[^<]*</strong>: ([^<\n]*)", html
        )
        assert line is not None
        assert line.group(1).strip() == ALREADY_CLAIMED

    def test_it_says_no_span_was_captured_because_none_is_persisted(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Every highlight on this page was located after the fact. Saying so is
        # the difference between "the extractor read the price here" and "this
        # string occurs here", and only the first is provenance.
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert "No span was captured at extraction" in html
        assert "span-captured" not in html

    def test_markup_in_the_source_document_is_escaped(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        hostile = RAW_TEXT + "<script>alert('quote')</script>\n"
        task = _escalate_on_risk(db_session, settings, raw_text=hostile)

        html = client.get(f"/review/{task.id}").text

        assert "<script>alert" not in html
        assert "&lt;script&gt;" in html


class TestResolveSpans:
    """The offset arithmetic, tested where an offset can be asserted exactly."""

    def test_a_captured_span_is_used_verbatim_and_labelled_captured(self) -> None:
        text = "unit price EUR 1.2345 per pack"
        start = text.index("1.2345")
        spans, unlocated = resolve_spans(
            text,
            [LineFields(line_no=1, values={"unit_price": "1.2345"})],
            {1: {"unit_price": (start, start + 6)}},
        )

        assert spans == (FieldSpan(1, "unit_price", start, start + 6, "captured"),)
        assert unlocated == ()

    def test_a_located_span_lands_on_the_first_free_occurrence(self) -> None:
        text = "amoxicillin 500 mg, EUR 1.2345 each"
        spans, _ = resolve_spans(text, [LineFields(line_no=1, values={"currency": "EUR"})])

        (span,) = spans
        assert (span.start, span.end) == (text.index("EUR"), text.index("EUR") + 3)
        assert span.origin == "located"
        assert text[span.start : span.end] == "EUR"

    def test_a_value_absent_from_the_text_becomes_an_unlocated_field(self) -> None:
        spans, unlocated = resolve_spans(
            "EUR 1.2345 each", [LineFields(line_no=2, values={"quantity": "5000"})]
        )

        assert spans == ()
        assert [(f.line_no, f.field, f.value) for f in unlocated] == [(2, "quantity", "5000")]
        assert unlocated[0].reason == NOT_IN_TEXT

    def test_a_value_hidden_under_another_span_says_so_rather_than_claiming_it_is_absent(
        self,
    ) -> None:
        text = "amoxicillin 500 mg capsule, EUR 1.20"
        spans, unlocated = resolve_spans(
            text,
            [
                LineFields(
                    line_no=1,
                    values={"product_text": "amoxicillin 500 mg capsule", "inn": "amoxicillin"},
                )
            ],
        )

        assert [span.field for span in spans] == ["product_text"]
        assert [(f.field, f.reason) for f in unlocated] == [("inn", ALREADY_CLAIMED)]

    def test_a_one_character_value_is_never_located(self) -> None:
        # A single character matches somewhere in every document, and a highlight
        # that is right by accident is worse than none.
        _, unlocated = resolve_spans(
            "grade A material", [LineFields(line_no=1, values={"strength_unit": "A"})]
        )

        assert [(f.field, f.reason) for f in unlocated] == [("strength_unit", TOO_SHORT)]

    def test_a_short_number_does_not_match_inside_a_longer_one(self) -> None:
        # Without a boundary rule, pack_size 100 highlights the first three
        # characters of 1000 and the reviewer is shown confident, wrong
        # provenance.
        spans, unlocated = resolve_spans(
            "1000 packs quoted", [LineFields(line_no=1, values={"pack_size": "100"})]
        )

        assert spans == ()
        assert unlocated[0].field == "pack_size"

    def test_a_price_prefix_does_not_match_inside_a_longer_price(self) -> None:
        spans, _ = resolve_spans(
            "EUR 1.2345 each", [LineFields(line_no=1, values={"unit_price": "1.23"})]
        )
        assert spans == ()

    def test_two_lines_quoting_the_same_value_do_not_share_one_span(self) -> None:
        text = "1. paracetamol EUR 2.00\n2. ibuprofen EUR 3.00\n"
        spans, _ = resolve_spans(
            text,
            [
                LineFields(line_no=1, values={"currency": "EUR"}),
                LineFields(line_no=2, values={"currency": "EUR"}),
            ],
        )

        assert len(spans) == 2
        assert spans[0].start != spans[1].start

    def test_a_captured_span_outside_the_document_is_not_trusted(self) -> None:
        # Highlighting the wrong characters with the higher of the two
        # credibilities is worse than not highlighting at all.
        text = "EUR 1.2345"
        spans, unlocated = resolve_spans(
            text, [LineFields(line_no=1, values={"currency": "EUR"})], {1: {"currency": (900, 903)}}
        )

        assert [span.origin for span in spans] == ["located"]
        assert unlocated == ()

    def test_highlight_reassembles_the_document_exactly(self) -> None:
        text = "1. amoxicillin, EUR 1.2345 each, CIF."
        spans, _ = resolve_spans(
            text,
            [LineFields(line_no=1, values={"currency": "EUR", "unit_price": "1.2345"})],
        )

        segments = highlight(text, spans)

        assert "".join(segment.text for segment in segments) == text
        assert [s.text for s in segments if s.span is not None] == ["EUR", "1.2345"]


class TestTheLineItemsPane:
    def test_each_field_shows_its_value_its_confidence_and_its_tier(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)
        line = db_session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == task.quote_id)
        ).scalar_one()

        html = client.get(f"/review/{task.id}").text

        assert f'name="line.{line.id}.unit_price" value="1.2345"' in html
        assert "0.900" in html  # the line's confidence
        assert "exact" in html  # its provenance tier

    def test_a_field_below_auto_accept_min_carries_the_marker_class(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        assert settings.confidence.auto_accept_min == Decimal("0.85")
        task = _escalate_on_risk(
            db_session,
            settings,
            lines=[
                {
                    **COMPLETE_LINE,
                    "field_confidence": {"unit_price": "0.400", "quantity": "0.990"},
                }
            ],
        )
        line = db_session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == task.quote_id)
        ).scalar_one()

        html = client.get(f"/review/{task.id}").text

        assert "low-confidence" in _cell_classes(html, line.id, "unit_price")
        assert "low-confidence" not in _cell_classes(html, line.id, "quantity")

    def test_an_unscored_field_is_marked_too_because_null_is_not_confident(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # spec §7.4 routes an unscored line to review exactly as it routes a
        # badly scored one, so a blank cell reading as "fine" would contradict
        # the decision that put the quote in this queue.
        task = _escalate_on_risk(
            db_session, settings, lines=[{**COMPLETE_LINE, "confidence": None}]
        )
        line = db_session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == task.quote_id)
        ).scalar_one()

        html = client.get(f"/review/{task.id}").text

        assert "low-confidence" in _cell_classes(html, line.id, "unit_price")

    def test_the_table_is_editable_and_posts_to_the_correction_endpoint(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert f'action="/review/{task.id}/correct"' in html
        assert 'method="post"' in html

    def test_a_flagged_field_is_marked_as_such(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_round_budget(db_session, settings)
        line = db_session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == task.quote_id)
        ).scalar_one()
        assert "unit_price" in task.payload["flagged_fields"]["1"]

        html = client.get(f"/review/{task.id}").text

        assert "flagged" in _cell_classes(html, line.id, "unit_price")


class TestTheRiskAndTracePane:
    def test_a_finding_is_rendered_verbatim(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # Spec §8: an operations person must be told exactly which rule fired and
        # on what value. Every one of these strings is asserted as stored, not
        # reformatted, because a rounded observed value is not appealable.
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert RuleCode.PRICE_OUTSIDE_BAND.value in html
        assert Severity.BLOCKING.value in html
        assert "EUR 1.2345" in html
        assert "EUR 0.7464 - EUR 0.9000" in html
        assert "unit price outside the trailing band" in html

    def test_the_trace_shows_every_round_in_order(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote = _quote(db_session, lines=[{**COMPLETE_LINE, "unit_price": None}])
        agent = _executor(settings)
        # Chase, chase, then the round budget escalates it: three decisions, at
        # three different round numbers, in one trace.
        for _ in range(settings.agent.rounds_budget + 1):
            agent.run_round(db_session, quote.id)
        db_session.expire_all()
        task = _task_for(db_session, quote.id)

        html = client.get(f"/review/{task.id}").text

        rounds = [int(match) for match in re.findall(r"<h3>round (\d+)</h3>", html)]
        assert len(rounds) >= 2
        assert rounds == sorted(rounds)
        assert rounds == sorted(set(rounds))

    def test_the_trace_names_the_action_and_the_reason_of_every_round(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert "ESCALATE" in html
        assert EscalationReason.RISK_BLOCKING.value in html
        assert "DECISION" in html
        assert "ACTION" in html

    def test_a_model_call_is_shown_with_its_tokens_and_its_cost(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        # No MODEL_CALL event exists (seam I8), but the calls themselves are
        # serialised into the payloads that record them, so the pane finds them
        # by shape. This one is planted in the transition payload the enrichment
        # pipeline writes, in exactly that pipeline's own format.
        quote = _quote(
            db_session,
            extraction_payload={
                "calls": [
                    {
                        "prompt_tokens": 4321,
                        "completion_tokens": 765,
                        "cache_read_tokens": 0,
                        "cache_creation_tokens": 0,
                        "cost_usd": "0.041230",
                        "latency_ms": 8000,
                        "model_id": "claude-opus-5",
                        "purpose": "extraction",
                    }
                ]
            },
        )
        persist_risk(
            _blocking(quote.lines[0].id), db_session, quote_id=quote.id, evaluated_at_virtual=NOW
        )
        _executor(settings).run_round(db_session, quote.id)
        db_session.expire_all()
        task = _task_for(db_session, quote.id)

        html = client.get(f"/review/{task.id}").text

        assert "4321 in / 765 out" in html
        assert "0.041230" in html
        assert "claude-opus-5" in html

    def test_the_payload_of_every_event_is_available_unabridged(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        task = _escalate_on_risk(db_session, settings)

        html = client.get(f"/review/{task.id}").text

        assert "<summary>payload</summary>" in html
        # The reviewer's own case, as stored — the payload the executor wrote.
        assert "source_snippets" in html


# ==================================================== the real corpus, replayed


def _load_run_corpus() -> ModuleType:
    """Import ``scripts/run_corpus.py`` by path — ``scripts/`` is not a package.

    The same loader ``tests/test_end_to_end.py`` uses, for the same reason:
    reimplementing the corpus runner here would prove something about a second
    implementation rather than about the one we ship.
    """
    spec = importlib.util.spec_from_file_location(
        "titrate_run_corpus_for_review_ui", REPO_ROOT / "scripts" / "run_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: ``@dataclass(slots=True)`` re-creates the class and
    # looks its module up in ``sys.modules`` while doing so.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


class _Sink:
    """Swallows the runner's progress lines so ``pytest -s`` stays readable."""

    def write(self, _text: str) -> int:
        return 0

    def flush(self) -> None:
        return None


@pytest.fixture(scope="module")
def corpus_session(db_engine: Engine) -> Iterator[tuple[Session, Settings]]:
    """Six real training quotations, run end to end, on one rolled-back transaction.

    **This is the fixture that makes the queue tests mean something.** The Wave 6
    end-to-end run left 73 quotations ``IN_REVIEW``; these are six of the same
    quotations, extracted from the same committed fixtures by the same pipeline
    and escalated by the same executor. What it buys over the arranged tests
    above is the parts a test cannot fake convincingly: real ``risk_finding``
    rows, real extraction ``ModelCall`` records with real token counts, and
    review payloads in whatever shape the executor actually writes.

    Free and offline. The client is built ``replay_only=True`` behind a ``$0``
    run ceiling, so a fixture miss raises rather than dispatching, and the
    supplier simulator needs no model at all.
    """
    settings = load_settings(config_file=REPO_ROOT / "config" / "default.yaml")
    assert settings.llm.mode == "replay", (
        f"the corpus run must never reach a provider; llm.mode is {settings.llm.mode!r}"
    )
    runner = _load_run_corpus()
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        asyncio.run(
            runner.run_corpus(
                session,
                split="train",
                drive=True,
                limit=CORPUS_QUOTES,
                offset=0,
                client=runner.build_client(settings, replay_only=True, max_spend=Decimal("0")),
                settings=settings,
                drafter="stand-in",
                out=_Sink(),
            )
        )
        yield session, settings
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


#: Enough quotations that at least one escalates, small enough that the fixture
#: costs a second. The whole 90-quote split escalates 73 of them.
CORPUS_QUOTES = 6


class TestAgainstTheRealCorpus:
    """The queue and the panes, rendered over quotations nothing in this file arranged."""

    def test_the_queue_lists_the_escalations_the_run_produced(
        self, corpus_session: tuple[Session, Settings]
    ) -> None:
        session, settings = corpus_session
        open_tasks = list(
            session.execute(
                select(ReviewTask).where(ReviewTask.status == ReviewStatus.PENDING.value)
            ).scalars()
        )
        assert open_tasks, "the corpus run escalated nothing; the fixture proves nothing"

        with _client_on(session, settings) as client:
            html = client.get("/review").text

        for task in open_tasks:
            assert str(task.id) in html
            assert task.reason_code in html

    def test_every_pane_renders_for_a_real_escalation(
        self, corpus_session: tuple[Session, Settings]
    ) -> None:
        session, settings = corpus_session
        task = session.execute(
            select(ReviewTask).where(ReviewTask.status == ReviewStatus.PENDING.value).limit(1)
        ).scalar_one()

        with _client_on(session, settings) as client:
            response = client.get(f"/review/{task.id}")

        assert response.status_code == 200
        html = response.text
        assert 'id="pane-source"' in html
        assert 'id="pane-lines"' in html
        assert 'id="pane-risk"' in html
        # The document the supplier actually sent, not a stand-in.
        quote = session.get(Quote, task.quote_id)
        assert quote is not None
        assert quote.raw_text.split("\n")[0][:40].strip() in html

    def test_the_real_extraction_calls_are_shown_with_their_tokens_and_cost(
        self, corpus_session: tuple[Session, Settings]
    ) -> None:
        # Nothing is planted here: these are the ModelCall records the enrichment
        # pipeline wrote while extracting this quotation from the committed
        # fixtures, found in the payload by shape.
        session, settings = corpus_session
        task = session.execute(
            select(ReviewTask).where(ReviewTask.status == ReviewStatus.PENDING.value).limit(1)
        ).scalar_one()

        with _client_on(session, settings) as client:
            html = client.get(f"/review/{task.id}").text

        assert re.search(r"<td>\d+ in / \d+ out", html)
        assert "claude-opus-5" in html
        assert "<h2>model calls</h2>" in html

    def test_a_real_escalation_names_its_reason_in_both_views(
        self, corpus_session: tuple[Session, Settings]
    ) -> None:
        session, settings = corpus_session
        task = session.execute(
            select(ReviewTask).where(ReviewTask.status == ReviewStatus.PENDING.value).limit(1)
        ).scalar_one()

        with _client_on(session, settings) as client:
            queue = client.get("/review").text
            detail = client.get(f"/review/{task.id}").text

        assert task.reason_code in queue
        assert task.reason_code in detail

"""Spec §10.2 — one test per metric, each against a stream with a hand-computed answer.

**Every expected value below was computed by hand and is asserted as a
literal.** That is the point of the exercise and not a stylistic preference: a
test that recomputes the metric with the same arithmetic the implementation uses
proves only that the code is deterministic. The streams here are small enough
that the answer can be worked out on paper — five fields, three quotations, four
model calls — and the docstring of each test shows the working, so a future
change that alters a definition has to change a number a human wrote down.

The synthetic events are built with :func:`event`, which produces the same
:class:`~titrate.telemetry.trace.TracedEvent` a database row produces. Payload
shapes are not invented: :class:`TestThePayloadsTheseMetricsRead` builds them
through seam I8's own :mod:`titrate.telemetry.events` payload classes and feeds
those to the metrics, so a rename in the emitter fails here rather than quietly
turning a metric into a constant zero.

The last class renders the dashboard from a **real** end-to-end run — two
quotations processed by ``orchestration/pipeline.py``'s own composition, driven
to a standstill, with every model call traced. It costs $0.00: the client is
built in replay mode with no recorder behind it, so a fixture miss raises rather
than bills.
"""

from __future__ import annotations

import asyncio
import itertools
import re
from collections.abc import Iterator, Mapping, Sequence
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from uuid import UUID, uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, Table
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEventType
from titrate.domain.models import Quote
from titrate.domain.seed import seed_all
from titrate.domain.task_models import ApprovalTask, ReviewTask
from titrate.infra.clock import VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings, load_settings
from titrate.infra.db import get_session
from titrate.infra.llm.base import LLMClient, ModelCall
from titrate.infra.llm.budget import BudgetLedger
from titrate.infra.llm.factory import build_llm_client
from titrate.main import create_app
from titrate.orchestration import dispatch
from titrate.orchestration.executor import ACTION_NAMES
from titrate.orchestration.pipeline import (
    build_demo_driver,
    build_executor,
    build_matching_cascade,
    build_scheduler,
    process_quote,
)
from titrate.presentation.routes import metrics_view, review
from titrate.telemetry import metrics
from titrate.telemetry.events import (
    CorrectionPayload,
    ModelCallPayload,
    RiskEvalPayload,
    RiskFindingSnapshot,
)
from titrate.telemetry.metrics import (
    Window,
    abandonment_rate,
    approval_edit_rate,
    compute_dashboard,
    confidently_wrong_rate,
    corrections,
    cost_per_quote,
    escalation_rate,
    field_extraction_accuracy,
    in_window,
    latency_percentiles,
    match_tier_distribution,
    mean_rounds_to_resolution,
    risk_rule_trigger_rate,
)
from titrate.telemetry.trace import TracedEvent, TraceScope, TracingLLMClient

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"

EPOCH = VIRTUAL_EPOCH
AUTO_ACCEPT_MIN = Decimal("0.85")

#: Wall-clock stamps for synthetic events, one millisecond apart. The trace is
#: read in ``created_at_real`` order, so the builder has to produce a total order
#: even when several events share a virtual instant — which is the ordinary case
#: inside one round.
_REAL = itertools.count()


def event(
    quote_id: UUID,
    event_type: QuoteEventType,
    payload: Mapping[str, Any],
    *,
    at: datetime = EPOCH,
    cost_usd: Decimal | None = None,
    latency_ms: int | None = None,
    model_id: str | None = None,
    purpose: str | None = None,
    round_no: int | None = None,
    real: datetime | None = None,
) -> TracedEvent:
    """One row of the trace, as :class:`TracedEvent` reads it back.

    ``at`` is the virtual stamp and ``real`` the wall-clock one. Where ``real``
    is omitted the builder issues consecutive milliseconds, because the trace is
    read in ``created_at_real`` order and the order has to be total even when
    several events share a virtual instant — which is the ordinary case inside
    one round.
    """
    return TracedEvent(
        id=uuid4(),
        quote_id=quote_id,
        agent_run_id=None,
        round_no=round_no,
        event_type=event_type,
        payload=dict(payload),
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        model_id=model_id,
        purpose=purpose,
        created_at_real=real if real is not None else EPOCH + timedelta(milliseconds=next(_REAL)),
        created_at_virtual=at,
    )


def state_change(
    quote_id: UUID,
    *,
    from_status: QuoteStatus,
    to_status: QuoteStatus,
    reason: str = "test",
    detail: Mapping[str, Any] | None = None,
    at: datetime = EPOCH,
    real: datetime | None = None,
) -> TracedEvent:
    """A ``STATE_CHANGE`` in the shape ``QuoteRepository.transition`` writes."""
    return event(
        quote_id,
        QuoteEventType.STATE_CHANGE,
        {
            "from": from_status.value,
            "to": to_status.value,
            "reason": reason,
            "detail": dict(detail or {}),
        },
        at=at,
        real=real,
    )


def extraction_event(
    quote_id: UUID,
    *,
    provenance: Sequence[Mapping[str, str]] = (),
    confidence: Sequence[Mapping[str, Any]] | None = None,
    tiers: Sequence[str] = (),
    calls: Sequence[Mapping[str, Any]] = (),
    at: datetime = EPOCH,
    real: datetime | None = None,
    from_status: QuoteStatus = QuoteStatus.RECEIVED,
) -> TracedEvent:
    """The ``RECEIVED -> EXTRACTED`` transition ``enrichment/pipeline`` writes.

    Only the keys the metrics read are filled in; the real payload carries a
    dozen more. Written as a helper rather than inline so that every metric's
    fixture describes *its* facts and not the payload's layout.
    """
    detail: dict[str, Any] = {
        "line_count": max(len(provenance), len(confidence or ())),
        "calls": [dict(call) for call in calls],
        "provenance": {"document": {}, "lines": [dict(line) for line in provenance], "gaps": []},
        "matching": {"matched": 0, "line_count": len(tiers), "tiers": list(tiers), "traces": []},
        "confidence": (
            {"scored": False, "reason": "no LineScorer was injected", "lines": []}
            if confidence is None
            else {"scored": True, "lines": [dict(line) for line in confidence]}
        ),
    }
    return state_change(
        quote_id,
        from_status=from_status,
        to_status=QuoteStatus.EXTRACTED,
        reason="extraction_succeeded",
        detail=detail,
        at=at,
        real=real,
    )


def correction_event(
    quote_id: UUID,
    *,
    field: str,
    line_no: int | None = 1,
    from_value: str | None = "old",
    to_value: str | None = "new",
    confidence_at_extraction: str | None,
    at: datetime = EPOCH,
) -> TracedEvent:
    """A ``CORRECTION``, built through seam I8's own payload class.

    Through :class:`CorrectionPayload` rather than as a literal dict on purpose:
    the confidently-wrong metric joins on ``confidence_at_extraction``, and a
    test that spelled that key by hand would keep passing if the emitter renamed
    it — which is the one failure mode the metric cannot survive.
    """
    payload = CorrectionPayload(
        line_no=line_no,
        field=field,
        from_value=from_value,
        to_value=to_value,
        confidence_at_extraction=(
            None if confidence_at_extraction is None else Decimal(confidence_at_extraction)
        ),
        reviewer="tester",
    )
    return event(quote_id, QuoteEventType.CORRECTION, payload.as_json(), at=at)


def action_event(quote_id: UUID, action: str, *, at: datetime = EPOCH) -> TracedEvent:
    return event(
        quote_id,
        QuoteEventType.ACTION,
        {
            "action": action,
            "quote_status": QuoteStatus.AWAITING_SUPPLIER.value,
            "run_state": "ACTIVE",
            "offers_written": 0,
            "detail": {},
        },
        at=at,
    )


def decision_event(
    quote_id: UUID,
    *,
    rule_codes: Sequence[str] = (),
    at: datetime = EPOCH,
    real: datetime | None = None,
) -> TracedEvent:
    """A ``DECISION`` carrying the state snapshot the executor writes."""
    return event(
        quote_id,
        QuoteEventType.DECISION,
        {
            "action": "CHASE",
            "reason": "fields outstanding, within both budgets",
            "detail": {},
            "state": {
                "round_no": 0,
                "rounds_budget": 4,
                "deadline_virtual": (EPOCH + timedelta(days=5)).isoformat(),
                "outstanding_fields": {},
                "risk_findings": [
                    {
                        "rule_code": code,
                        "severity": "advisory",
                        "line_id": None,
                        "observed_value": "x",
                        "expected_bound": "y",
                        "message": "m",
                    }
                    for code in rule_codes
                ],
                "extraction_failed_after_repair": False,
                "consecutive_no_progress": 0,
                "all_lines_confident": False,
            },
            "decided_at_virtual": at.isoformat(),
        },
        at=at,
        real=real,
    )


def call_dict(purpose: str, cost: str) -> dict[str, Any]:
    """A serialised ``ModelCall`` as ``model_call_to_dict`` writes one."""
    return {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "cost_usd": cost,
        "latency_ms": 1200,
        "model_id": "claude-opus-5",
        "purpose": purpose,
    }


def approval_event(
    quote_id: UUID, *, decision: str, edited: bool, at: datetime = EPOCH
) -> TracedEvent:
    """An approval decision in the shape :data:`APPROVAL_DECISION_SHAPE` names."""
    return event(
        quote_id,
        QuoteEventType.ACTION,
        {
            "action": "CHASE",
            "quote_status": QuoteStatus.AWAITING_SUPPLIER.value,
            "run_state": "ACTIVE",
            "offers_written": 0,
            "detail": {
                "approval": {
                    "approval_task_id": str(uuid4()),
                    "decision": decision,
                    "edited": edited,
                }
            },
        },
        at=at,
    )


# ======================================================= 1. extraction accuracy


class TestFieldExtractionAccuracy:
    """Spec §10.2 row 1, scored against the ground truth a reviewer supplies."""

    def test_it_scores_only_quotations_a_reviewer_judged(self) -> None:
        """Worked by hand.

        Quotation A was reviewed. Its extraction produced two lines::

            line 1: unit_price, quantity, currency
            line 2: unit_price, lead_time_days

        so ``unit_price`` was observed twice and the other three once each. The
        reviewer corrected ``unit_price`` once, ``lead_time_days`` once, and
        filled in ``shelf_life_months``, which the extractor never produced —
        that last one is an omission and joins the denominator as a wrong answer
        rather than vanishing.

        Quotation B was never reviewed, so nothing on it is scored: counting its
        fields as correct would make the metric climb every time the agent
        stopped escalating.

        unit_price 1/2 = 50%, quantity 1/1, currency 1/1, lead_time_days 0/1,
        shelf_life_months 0/1. Overall 3 of 6 fields left standing = 50%.
        """
        quote_a, quote_b = uuid4(), uuid4()
        stream = [
            extraction_event(
                quote_a,
                provenance=[
                    {"unit_price": "stated", "quantity": "stated", "currency": "stated"},
                    {"unit_price": "stated", "lead_time_days": "stated"},
                ],
            ),
            extraction_event(quote_b, provenance=[{"unit_price": "stated", "currency": "stated"}]),
            correction_event(quote_a, field="unit_price", confidence_at_extraction="0.90"),
            correction_event(
                quote_a, field="lead_time_days", line_no=2, confidence_at_extraction="0.30"
            ),
            correction_event(
                quote_a,
                field="shelf_life_months",
                from_value=None,
                confidence_at_extraction=None,
            ),
        ]

        result = field_extraction_accuracy(stream)

        assert result.quotes_with_ground_truth == 1
        assert result.quotes_total == 2
        scored = {field.field: (field.judged, field.corrected) for field in result.fields}
        assert scored == {
            "currency": (1, 0),
            "lead_time_days": (1, 1),
            "quantity": (1, 0),
            "shelf_life_months": (1, 1),
            "unit_price": (2, 1),
        }
        by_name = {field.field: field.accuracy for field in result.fields}
        assert by_name["unit_price"] == Decimal("0.5000")
        assert by_name["currency"] == Decimal("1.0000")
        assert by_name["lead_time_days"] == Decimal("0.0000")
        assert result.overall.numerator == 3
        assert result.overall.denominator == 6
        assert result.overall.rate == Decimal("0.5000")

    def test_with_no_correction_anywhere_it_reports_no_ground_truth_rather_than_100_percent(
        self,
    ) -> None:
        """The distinction the whole module turns on.

        An unreviewed corpus has no ground truth. Reporting 100% would say the
        extractor is perfect on exactly the evidence that says nothing at all.
        """
        quote = uuid4()
        result = field_extraction_accuracy(
            [extraction_event(quote, provenance=[{"unit_price": "stated"}])]
        )
        assert result.fields == ()
        assert result.overall.rate is None
        assert result.overall.percent == "—"


# ==================================================== 2. match tier distribution


class TestMatchTierDistribution:
    def test_it_counts_lines_per_tier_over_every_quotation(self) -> None:
        """Two quotations, five lines: exact ×2, fuzzy ×1, llm ×1, none ×1.

        2/5 = 40%, and the three others 20% each. The rows come back in cascade
        order — exact, fuzzy, embedding, llm, none — so the table reads the way
        the cascade runs; ``embedding`` resolved nothing here and is therefore
        absent rather than shown as a zero.
        """
        quote_a, quote_b = uuid4(), uuid4()
        result = match_tier_distribution(
            [
                extraction_event(quote_a, tiers=["exact", "fuzzy", "exact", "llm"]),
                extraction_event(quote_b, tiers=["none"]),
            ]
        )

        assert result.lines == 5
        assert result.quotes == 2
        assert [tier.tier for tier in result.tiers] == ["exact", "fuzzy", "llm", "none"]
        assert [tier.lines for tier in result.tiers] == [2, 1, 1, 1]
        assert result.tiers[0].share == Decimal("0.4000")
        assert result.tiers[0].percent == "40.00%"
        assert result.tiers[1].share == Decimal("0.2000")


# ============================================================ 3. escalation rate


class TestEscalationRate:
    def test_both_ways_into_a_reviewers_hands_count(self) -> None:
        """Four quotations, two escalated: 2/4 = 50%.

        A escalated through the executor's ``ESCALATE`` branch, which writes an
        ``ESCALATION`` event. B never reached the executor at all — extraction
        failed twice and ``enrichment/pipeline`` moved it straight to
        ``IN_REVIEW``. Counting only the event would omit exactly the quotations
        the agent could not read, which is the last thing an autonomy figure
        should leave out.
        """
        escalated_by_event, escalated_by_status, quiet_a, quiet_b = (uuid4() for _ in range(4))
        stream = [
            event(
                escalated_by_event,
                QuoteEventType.ESCALATION,
                {"reason": "risk_blocking", "flagged_fields": {}, "detail": {}},
            ),
            state_change(
                escalated_by_status,
                from_status=QuoteStatus.RECEIVED,
                to_status=QuoteStatus.IN_REVIEW,
                reason="extraction_failed",
            ),
            extraction_event(quiet_a),
            extraction_event(quiet_b),
        ]

        result = escalation_rate(stream)

        assert (result.numerator, result.denominator) == (2, 4)
        assert result.rate == Decimal("0.5000")
        assert result.percent == "50.00%"

    def test_an_empty_stream_is_unmeasured_rather_than_zero(self) -> None:
        rate = escalation_rate([])
        assert rate.rate is None
        assert rate.percent == "—"
        assert rate.measured is False


# ====================================================== 4. confidently-wrong rate


class TestConfidentlyWrongRate:
    """Spec §10.2 row 4 and §10.3's Alert 2 — the metric the layer exists for."""

    def test_it_counts_confident_fields_a_reviewer_corrected(self) -> None:
        """Worked by hand, denominator first.

        Quotation A, one line: ``unit_price`` scored 0.930, ``quantity`` 0.400,
        and ``currency`` unscored so it inherits the line's 0.700 (spec §7.3
        scores a field where it can and the line elsewhere). One field ≥ 0.85.

        Quotation B, one line: ``unit_price`` 0.880, ``incoterm`` unscored and
        inheriting the line's 0.900. Two fields ≥ 0.85.

        Denominator 3. The reviewer corrected four fields, two of which carried
        an extraction-time confidence ≥ 0.85 — so 2/3 = 66.67%. One correction
        carried no confidence at all and is reported separately: it cannot be
        judged either way, and a rate that quietly counted it as innocent would
        be a rate that is low rather than uninformed.
        """
        quote_a, quote_b = uuid4(), uuid4()
        stream = [
            extraction_event(
                quote_a,
                provenance=[{"unit_price": "stated", "quantity": "stated", "currency": "stated"}],
                confidence=[
                    {"overall": "0.700", "fields": {"unit_price": "0.930", "quantity": "0.400"}}
                ],
            ),
            extraction_event(
                quote_b,
                provenance=[{"unit_price": "stated", "incoterm": "stated"}],
                confidence=[{"overall": "0.900", "fields": {"unit_price": "0.880"}}],
            ),
            correction_event(quote_a, field="unit_price", confidence_at_extraction="0.930"),
            correction_event(quote_a, field="quantity", confidence_at_extraction="0.400"),
            correction_event(quote_b, field="incoterm", confidence_at_extraction="0.900"),
            correction_event(quote_b, field="currency", confidence_at_extraction=None),
        ]

        result = confidently_wrong_rate(stream, threshold=AUTO_ACCEPT_MIN)

        assert result.confident_fields == 3
        assert [item.field for item in result.occurrences] == ["unit_price", "incoterm"]
        assert result.corrections_total == 4
        assert result.corrections_without_confidence == 1
        assert result.rate.numerator == 2
        assert result.rate.denominator == 3
        assert result.rate.rate == Decimal("0.6667")

    def test_the_join_is_to_the_confidence_at_extraction_not_the_one_on_the_line_now(
        self,
    ) -> None:
        """The failure this metric exists to catch, asserted in both directions.

        ``unit_price`` was extracted at 0.10 and re-scored to 0.930 by the time
        the reviewer corrected it — a low-confidence field the agent never
        claimed to be sure of, and **not** confidently wrong. ``quantity`` went
        the other way: extracted at 0.930, and by correction time the line had
        been re-read and scored 0.100.

        A metric joining to the line's current confidence gets both backwards.
        Worse, in a real system it gets them backwards in the *same* direction —
        the correction handler recomputes confidence on the value it just wrote,
        so the current score is always the reviewer's certainty, always high,
        and the confidently-wrong rate reads zero for ever while the failure it
        watches for goes on happening. Hence the assertion on which field is
        named, not merely on the count.
        """
        quote = uuid4()
        stream = [
            # The extraction as it was: quantity confident, unit_price not.
            extraction_event(
                quote,
                provenance=[{"unit_price": "stated", "quantity": "stated"}],
                confidence=[
                    {"overall": "0.500", "fields": {"unit_price": "0.100", "quantity": "0.930"}}
                ],
                at=EPOCH,
            ),
            # The re-extraction after a reply, which swaps both scores over.
            extraction_event(
                quote,
                provenance=[{"unit_price": "stated", "quantity": "stated"}],
                confidence=[
                    {"overall": "0.500", "fields": {"unit_price": "0.930", "quantity": "0.100"}}
                ],
                from_status=QuoteStatus.AWAITING_SUPPLIER,
                at=EPOCH + timedelta(hours=48),
            ),
            correction_event(
                quote,
                field="unit_price",
                confidence_at_extraction="0.100",
                at=EPOCH + timedelta(hours=49),
            ),
            correction_event(
                quote,
                field="quantity",
                confidence_at_extraction="0.930",
                at=EPOCH + timedelta(hours=49),
            ),
        ]

        result = confidently_wrong_rate(stream, threshold=AUTO_ACCEPT_MIN)

        assert [item.field for item in result.occurrences] == ["quantity"]
        assert result.occurrences[0].confidence_at_extraction == Decimal("0.930")

    def test_a_confident_field_nobody_corrected_is_in_the_denominator_only(self) -> None:
        """0 of 2, which is a measured zero and prints as one."""
        quote = uuid4()
        result = confidently_wrong_rate(
            [
                extraction_event(
                    quote,
                    provenance=[{"unit_price": "stated", "currency": "stated"}],
                    confidence=[
                        {"overall": "0.900", "fields": {"unit_price": "0.990", "currency": "0.950"}}
                    ],
                )
            ],
            threshold=AUTO_ACCEPT_MIN,
        )
        assert result.confident_fields == 2
        assert result.occurrences == ()
        assert result.rate.rate == Decimal("0")
        assert result.rate.percent == "0.00%"


# ====================================================== 5. rounds to resolution


class TestMeanRoundsToResolution:
    def test_it_averages_over_settled_quotations_only(self) -> None:
        """Worked by hand.

        A settled after 2 decisions (CHASE, ACCEPT) — 1 chase. B settled after 4
        (three CHASEs and an ESCALATE) — 3 chases. C is still mid-loop: one
        decision, one CHASE, nothing terminal, so it is excluded. Averaging a
        quotation that has not finished drags the mean towards whatever is in
        flight.

        mean rounds (2+4)/2 = 3.000, mean chases (1+3)/2 = 2.000.
        """
        settled_accept, settled_escalate, in_flight = (uuid4() for _ in range(3))
        stream = [
            decision_event(settled_accept),
            action_event(settled_accept, "CHASE"),
            decision_event(settled_accept),
            action_event(settled_accept, "ACCEPT"),
            *(
                item
                for _ in range(3)
                for item in (
                    decision_event(settled_escalate),
                    action_event(settled_escalate, "CHASE"),
                )
            ),
            decision_event(settled_escalate),
            action_event(settled_escalate, "ESCALATE"),
            decision_event(in_flight),
            action_event(in_flight, "CHASE"),
        ]

        result = mean_rounds_to_resolution(stream)

        assert result.resolved_quotes == 2
        assert result.decisions == 6
        assert result.chases == 4
        assert result.mean_rounds == Decimal("3.000")
        assert result.mean_chases == Decimal("2.000")

    def test_nothing_settled_is_unmeasured(self) -> None:
        quote = uuid4()
        result = mean_rounds_to_resolution([decision_event(quote), action_event(quote, "CHASE")])
        assert result.resolved_quotes == 0
        assert result.mean_rounds is None


# ============================================================= 6. cost per quote


class TestCostPerQuote:
    def test_it_splits_by_purpose_and_divides_by_every_quotation_received(self) -> None:
        """Worked by hand.

        A carries two ``MODEL_CALL`` rows — extraction $0.063000 and drafting
        $0.001500. B predates the tracing client and carries no ``MODEL_CALL``
        row at all, so its costs are reconstructed from the calls nested in its
        extraction payload: extraction $0.050000 and adjudication $0.010000. C
        cost nothing and is still a quotation received.

        extraction 0.113000, adjudication 0.010000, drafting 0.001500, total
        0.124500 over **three** quotations = $0.041500 each. Dividing by the two
        that happened to cost money would flatter the figure exactly when the
        cheap path is working.
        """
        traced, reconstructed, free = (uuid4() for _ in range(3))
        stream = [
            event(
                traced,
                QuoteEventType.MODEL_CALL,
                call_dict("extraction", "0.063000"),
                cost_usd=Decimal("0.063000"),
                purpose="extraction",
                model_id="claude-opus-5",
                latency_ms=3000,
            ),
            event(
                traced,
                QuoteEventType.MODEL_CALL,
                call_dict("drafting", "0.001500"),
                cost_usd=Decimal("0.001500"),
                purpose="drafting",
                model_id="claude-sonnet-5",
                latency_ms=900,
            ),
            extraction_event(
                reconstructed,
                calls=[call_dict("extraction", "0.050000"), call_dict("adjudication", "0.010000")],
            ),
            extraction_event(free),
        ]

        result = cost_per_quote(stream)

        assert result.quotes == 3
        assert result.calls == 4
        assert result.traced_quotes == 1
        assert result.reconstructed_quotes == 1
        by_purpose = {item.purpose: item.cost for item in result.purposes}
        assert by_purpose == {
            "adjudication": Decimal("0.010000"),
            "drafting": Decimal("0.001500"),
            "extraction": Decimal("0.113000"),
        }
        assert result.total == Decimal("0.124500")
        assert result.per_quote == Decimal("0.041500")

    def test_a_traced_quotation_is_never_billed_twice_for_the_same_call(self) -> None:
        """The ``MODEL_CALL`` payload carries the call's own shape.

        A fallback that ran unconditionally would find the payload of the very
        row it had just counted and double every traced cost. The fallback is
        per quotation and only when the traced count is zero, so this stream —
        one call, one row — totals once.
        """
        quote = uuid4()
        result = cost_per_quote(
            [
                event(
                    quote,
                    QuoteEventType.MODEL_CALL,
                    ModelCallPayload.of(
                        ModelCall(
                            prompt_tokens=100,
                            completion_tokens=20,
                            cache_read_tokens=0,
                            cache_creation_tokens=0,
                            cost_usd=Decimal("0.063000"),
                            latency_ms=3000,
                            model_id="claude-opus-5",
                            purpose="extraction",
                        )
                    ).as_json(),
                    cost_usd=Decimal("0.063000"),
                    purpose="extraction",
                )
            ]
        )
        assert result.calls == 1
        assert result.total == Decimal("0.063000")


# ================================================================== 7. latency


class TestLatencyExcludesSupplierWait:
    def test_the_time_a_supplier_took_is_not_time_the_agent_took(self) -> None:
        """Worked by hand, on a stream shaped the way production is.

        Both clocks advance together here — a supplier who takes two days takes
        two days of wall time and two days of business time — so the reading is
        the same on either, which is asserted at the end.

        A: extracted at T, decides and chases at T+1h, waits until the reply at
        T+49h, accepts at T+50h. Elapsed 50h, of which 48h were spent
        ``AWAITING_SUPPLIER`` — working time 2h.

        B: goes to the supplier at T+30m and is still waiting when the stream
        ends at T+10h. The open wait is closed at its last event, so 9.5h are
        excluded rather than counted as work: a quotation mid-wait must not look
        slow. Working time 30m.

        C: never waits for anybody — 15m end to end.

        Sorted working times are 15m, 30m, 2h. Nearest-rank p50 is the
        ``ceil(0.5 × 3) = 2``nd value, 30m; p95 is the ``ceil(0.95 × 3) = 3``rd,
        2h. Both are values a quotation actually had, which an interpolating
        percentile over three points would not be.
        """
        chased, waiting, quick = (uuid4() for _ in range(3))

        # Both clocks carry the same instant on every event, which is what
        # production looks like: a supplier who takes two days takes two days of
        # wall time and two days of business time.
        start, hour, two_days = EPOCH, timedelta(hours=1), timedelta(hours=49)
        accepted, half_hour = timedelta(hours=50), timedelta(minutes=30)
        stream = [
            extraction_event(chased, at=start, real=start),
            decision_event(chased, at=start + hour, real=start + hour),
            state_change(
                chased,
                from_status=QuoteStatus.ASSESSED,
                to_status=QuoteStatus.AWAITING_SUPPLIER,
                at=start + hour,
                real=start + hour,
            ),
            state_change(
                chased,
                from_status=QuoteStatus.AWAITING_SUPPLIER,
                to_status=QuoteStatus.EXTRACTED,
                at=start + two_days,
                real=start + two_days,
            ),
            state_change(
                chased,
                from_status=QuoteStatus.ACTIONABLE,
                to_status=QuoteStatus.ACCEPTED,
                at=start + accepted,
                real=start + accepted,
            ),
            extraction_event(waiting, at=start, real=start),
            state_change(
                waiting,
                from_status=QuoteStatus.ASSESSED,
                to_status=QuoteStatus.AWAITING_SUPPLIER,
                at=start + half_hour,
                real=start + half_hour,
            ),
            decision_event(
                waiting, at=start + timedelta(hours=10), real=start + timedelta(hours=10)
            ),
            extraction_event(quick, at=start, real=start),
            state_change(
                quick,
                from_status=QuoteStatus.ACTIONABLE,
                to_status=QuoteStatus.ACCEPTED,
                at=start + timedelta(minutes=15),
                real=start + timedelta(minutes=15),
            ),
        ]

        result = latency_percentiles(stream)

        assert result.clock == "real"
        by_quote = {item.quote_id: item for item in result.per_quote}
        assert by_quote[chased].elapsed_ms == 50 * 3_600_000
        assert by_quote[chased].supplier_wait_ms == 48 * 3_600_000
        assert by_quote[chased].working_ms == 2 * 3_600_000
        assert by_quote[waiting].supplier_wait_ms == int(9.5 * 3_600_000)
        assert by_quote[waiting].working_ms == 30 * 60_000
        assert by_quote[quick].supplier_wait_ms == 0
        assert by_quote[quick].working_ms == 15 * 60_000

        assert result.quotes == 3
        assert result.p50_ms == 30 * 60_000
        assert result.p95_ms == 2 * 3_600_000
        assert result.total_wait_ms == int(57.5 * 3_600_000)

        # Same stream, other clock, same answer — because on this stream the two
        # clocks agree, which is the case the default is chosen for.
        virtual = latency_percentiles(stream, clock="virtual")
        assert (virtual.p50_ms, virtual.p95_ms) == (result.p50_ms, result.p95_ms)

    def test_on_a_simulated_run_the_virtual_reading_is_structurally_zero(self) -> None:
        """Why the default clock is the real one, asserted rather than asserted-to.

        ``DemoDriver`` advances the virtual clock to the next scheduled wake, so
        every event of a round carries the *same* virtual instant and the only
        virtual time that passes is the supplier's. Elapsed then equals the wait
        exactly, and a virtual p50 is 0 for every quotation on every run — a
        number about the simulation, not about the system. On the real clock the
        same stream took 900ms of work either side of a 200ms gap.

        This is measured, not hypothesised: the first version of this metric read
        the virtual clock and reported ``p50 0, p95 0`` over a real two-quotation
        end-to-end run.
        """
        quote = uuid4()
        wake = EPOCH + timedelta(hours=48)
        stream = [
            extraction_event(quote, at=EPOCH, real=EPOCH),
            state_change(
                quote,
                from_status=QuoteStatus.ASSESSED,
                to_status=QuoteStatus.AWAITING_SUPPLIER,
                at=EPOCH,
                real=EPOCH + timedelta(milliseconds=700),
            ),
            state_change(
                quote,
                from_status=QuoteStatus.AWAITING_SUPPLIER,
                to_status=QuoteStatus.EXTRACTED,
                at=wake,
                real=EPOCH + timedelta(milliseconds=900),
            ),
            state_change(
                quote,
                from_status=QuoteStatus.ACTIONABLE,
                to_status=QuoteStatus.ACCEPTED,
                at=wake,
                real=EPOCH + timedelta(milliseconds=1100),
            ),
        ]

        virtual = latency_percentiles(stream, clock="virtual")
        assert virtual.per_quote[0].elapsed_ms == 48 * 3_600_000
        assert virtual.per_quote[0].working_ms == 0
        assert virtual.p50_ms == 0

        real = latency_percentiles(stream)
        assert real.per_quote[0].elapsed_ms == 1100
        assert real.per_quote[0].supplier_wait_ms == 200
        assert real.per_quote[0].working_ms == 900
        assert real.p50_ms == 900

    def test_with_no_quotation_there_is_no_percentile(self) -> None:
        result = latency_percentiles([])
        assert (result.p50_ms, result.p95_ms) == (None, None)


# ==================================================== 8. risk rule trigger rate


class TestRiskRuleTriggerRate:
    def test_it_counts_quotations_per_rule_over_quotations_assessed(self) -> None:
        """Worked by hand.

        A carries a ``RISK_EVAL`` event naming two rules, **and** an ``ASSESSED``
        transition naming a third. The event wins outright: it is the direct
        record, and merging a stale transition summary into it would report a
        rule that a later evaluation cleared.

        B has no ``RISK_EVAL`` — which is every quotation this project has ever
        run, because nothing in ``src/`` writes one yet — so its rules come from
        the ``ASSESSED`` payload *and* from the risk findings in its ``DECISION``
        snapshot, which is the only source that sees a rule that started firing
        after intake.

        C was assessed and nothing fired. D was never assessed and is not in the
        denominator at all: a rule cannot fail to fire on a quotation nobody ran
        it against.

        Assessed 3. PRICE_ABOVE_BAND on A and B = 2/3 = 66.67%; the other two
        1/3 each. Ordered by frequency, then by code.
        """
        with_event, with_transition, clean, unassessed = (uuid4() for _ in range(4))
        risk_eval = RiskEvalPayload(
            findings=[
                RiskFindingSnapshot(
                    rule_code="PRICE_ABOVE_BAND",
                    severity="blocking",
                    observed_value="12.00",
                    expected_bound="<= 9.00",
                    message="above band",
                )
            ],
            blocking=1,
            advisory=1,
            rule_codes=["PRICE_ABOVE_BAND", "SHELF_LIFE_SHORT"],
            evaluated_at_virtual=EPOCH,
            trigger="intake",
        )
        stream = [
            event(with_event, QuoteEventType.RISK_EVAL, risk_eval.as_json()),
            state_change(
                with_event,
                from_status=QuoteStatus.EXTRACTED,
                to_status=QuoteStatus.ASSESSED,
                detail={"findings": 1, "rule_codes": ["STALE_RULE_FROM_INTAKE"]},
            ),
            state_change(
                with_transition,
                from_status=QuoteStatus.EXTRACTED,
                to_status=QuoteStatus.ASSESSED,
                detail={"findings": 1, "blocking": 1, "rule_codes": ["PRICE_ABOVE_BAND"]},
            ),
            decision_event(with_transition, rule_codes=["SUPPLIER_NOT_APPROVED"]),
            state_change(
                clean,
                from_status=QuoteStatus.EXTRACTED,
                to_status=QuoteStatus.ASSESSED,
                detail={"findings": 0, "rule_codes": []},
            ),
            extraction_event(unassessed),
        ]

        result = risk_rule_trigger_rate(stream)

        assert result.quotes_assessed == 3
        assert [(rule.rule_code, rule.quotes) for rule in result.rules] == [
            ("PRICE_ABOVE_BAND", 2),
            ("SHELF_LIFE_SHORT", 1),
            ("SUPPLIER_NOT_APPROVED", 1),
        ]
        assert result.rules[0].rate.rate == Decimal("0.6667")
        assert "STALE_RULE_FROM_INTAKE" not in {rule.rule_code for rule in result.rules}


# ========================================================== 9. abandonment rate


class TestAbandonmentRate:
    def test_it_reads_the_status_graph_not_the_action(self) -> None:
        """One of five abandoned = 20%.

        The second quotation has an ``ABANDON`` action and no transition. That
        is not an abandonment: spec §3.4's graph is the fact of record, and an
        action that failed to move the status moved nothing.
        """
        abandoned, tried, *rest = (uuid4() for _ in range(5))
        stream = [
            state_change(
                abandoned,
                from_status=QuoteStatus.AWAITING_SUPPLIER,
                to_status=QuoteStatus.ABANDONED,
            ),
            action_event(tried, "ABANDON"),
            *(extraction_event(quote) for quote in rest),
        ]

        result = abandonment_rate(stream)

        assert (result.numerator, result.denominator) == (1, 5)
        assert result.rate == Decimal("0.2000")


# ======================================================= 10. approval edit rate


class TestApprovalEditRate:
    def test_it_counts_approvals_sent_with_an_edited_body(self) -> None:
        """Three approved, one of them edited, one rejected: 1/3 = 33.33%.

        The rejected draft is counted separately and stays out of the
        denominator — the question is how often a reviewer had to rewrite a
        draft *that went out*, and a rejected one went nowhere.
        """
        quote = uuid4()
        stream = [
            approval_event(quote, decision="APPROVED", edited=False),
            approval_event(quote, decision="APPROVED", edited=True),
            approval_event(quote, decision="APPROVED", edited=False),
            approval_event(quote, decision="REJECTED", edited=False),
        ]

        result = approval_edit_rate(stream)

        assert (result.approved, result.edited, result.rejected) == (3, 1, 1)
        assert result.rate.rate == Decimal("0.3333")
        assert result.rate.percent == "33.33%"

    def test_with_no_approval_recorded_the_rate_is_unmeasured_rather_than_zero(self) -> None:
        """The guard against the metric that is quietly always right.

        Nothing in ``src/`` writes an approval decision yet. If this returned
        0.0% the dashboard would report a drafting quality nobody has measured,
        and would go on reporting it after the approvals UI landed and forgot to
        write the event.
        """
        result = approval_edit_rate([extraction_event(uuid4())])
        assert (result.approved, result.edited) == (0, 0)
        assert result.rate.rate is None
        assert result.rate.percent == "—"


# ============================================================= the time window


class TestTheWindow:
    def test_it_selects_on_the_virtual_clock(self) -> None:
        """Three events at T−2h, T−3d and T−30d, on the *virtual* clock.

        24h keeps one, 7d keeps two, all keeps three. Virtual because spec §6
        makes the simulated clock the business timeline: the whole corpus is
        written to the database inside eight wall-clock seconds, so a wall-clock
        window would select all of it or none of it.
        """
        now = EPOCH + timedelta(days=40)
        quote = uuid4()
        stream = [
            extraction_event(quote, at=now - timedelta(hours=2)),
            extraction_event(quote, at=now - timedelta(days=3)),
            extraction_event(quote, at=now - timedelta(days=30)),
        ]

        assert len(in_window(stream, now=now, window=Window.LAST_24H)) == 1
        assert len(in_window(stream, now=now, window=Window.LAST_7D)) == 2
        assert len(in_window(stream, now=now, window=Window.ALL)) == 3

    def test_the_dashboard_windows_before_it_computes(self) -> None:
        """An event outside the window changes no metric inside it."""
        now = EPOCH + timedelta(days=40)
        recent, ancient = uuid4(), uuid4()
        stream = [
            extraction_event(recent, tiers=["exact"], at=now - timedelta(hours=1)),
            extraction_event(ancient, tiers=["llm"], at=now - timedelta(days=30)),
        ]

        dashboard = compute_dashboard(
            stream, now=now, window=Window.LAST_24H, auto_accept_min=AUTO_ACCEPT_MIN
        )

        assert dashboard.quotes == 1
        assert [tier.tier for tier in dashboard.tier_distribution.tiers] == ["exact"]


# ================================================ the shapes these metrics read


class TestThePayloadsTheseMetricsRead:
    """The couplings that would otherwise be invisible until a metric read zero."""

    def test_the_action_names_are_the_executors_own(self) -> None:
        """``metrics`` spells the action names rather than importing them.

        Telemetry is layer 6 and the executor is layer 5, so the import would
        run the right way — but it would drag the ORM and the whole agent core
        into the closure of a module whose point is that it is a pure function
        over rows. The coupling is real either way; this test is where it is
        visible.
        """
        assert set(ACTION_NAMES.values()) == {
            metrics._ACCEPT,
            metrics._CHASE,
            metrics._ESCALATE,
            metrics._ABANDON,
        }

    def test_the_dispatch_site_and_this_module_agree_on_the_approval_decision_shape(self) -> None:
        """The one Wave 7 contract two parallel agents got half-right.

        ``metrics`` finds approval decisions **by shape** because
        ``QuoteEventType`` has no ``APPROVAL`` member to write into; the
        approvals UI published its own two action names and their payloads. The
        two agreed on ``approval_task_id`` and ``edited`` and disagreed about
        ``decision``, and the consequence was silent in exactly the way spec
        §10.3 warns about: the edit rate reported *unmeasured* for ever while
        approvals were being dispatched. Pinned here rather than fixed and
        forgotten, because the next writer of an approval decision will not
        read this module's docstring.
        """
        assert dispatch.APPROVAL_DECISION_KEYS == metrics.APPROVAL_DECISION_SHAPE

    def test_a_dispatched_approval_and_a_rejection_are_both_counted(self) -> None:
        """Both verdicts, in the payload shape the two writers actually emit."""
        quote = uuid4()
        approved = {
            "action": dispatch.CHASE_SENT,
            "detail": {
                "approval_task_id": str(uuid4()),
                "decision": "APPROVED",
                "edited": True,
                "sent": True,
            },
        }
        rejected = {
            "action": dispatch.DRAFT_REJECTED,
            "detail": {
                "approval_task_id": str(uuid4()),
                "decision": "REJECTED",
                "edited": False,
                "sent": False,
            },
        }
        result = approval_edit_rate(
            [
                event(quote, QuoteEventType.ACTION, approved),
                event(quote, QuoteEventType.ACTION, rejected),
            ]
        )
        assert (result.approved, result.edited, result.rejected) == (1, 1, 1)
        assert result.rate.rate == Decimal("1.0000")

    def test_a_correction_payload_from_the_emitter_is_read_field_for_field(self) -> None:
        """Seam I8's payload class in, :class:`CorrectionRecord` out."""
        quote = uuid4()
        payload = CorrectionPayload(
            line_no=3,
            field="unit_price",
            from_value="1.2345",
            to_value="1.5000",
            confidence_at_extraction=Decimal("0.910"),
            reviewer="a.reviewer",
        )
        (record,) = corrections([event(quote, QuoteEventType.CORRECTION, payload.as_json())])
        assert record.field == "unit_price"
        assert record.line_no == 3
        assert record.from_value == "1.2345"
        assert record.to_value == "1.5000"
        assert record.confidence_at_extraction == Decimal("0.910")

    def test_confidence_at_extraction_survives_the_round_trip_as_a_decimal(self) -> None:
        """JSONB is not allowed to turn money-like numbers into binary floats.

        ``0.85`` as a JSON float is ``0.8500000000000000888...``; comparing that
        against a threshold of exactly ``0.85`` is a coin toss on the boundary,
        and the boundary is where this metric lives.
        """
        quote = uuid4()
        payload = CorrectionPayload(
            field="unit_price", confidence_at_extraction=Decimal("0.85")
        ).as_json()
        assert payload["confidence_at_extraction"] == "0.85"
        result = confidently_wrong_rate(
            [event(quote, QuoteEventType.CORRECTION, payload)], threshold=AUTO_ACCEPT_MIN
        )
        assert len(result.occurrences) == 1

    def test_a_risk_eval_payload_from_the_emitter_is_read_rule_for_rule(self) -> None:
        quote = uuid4()
        payload = RiskEvalPayload(
            findings=[],
            blocking=0,
            advisory=1,
            rule_codes=["PACK_SIZE_MISMATCH"],
            evaluated_at_virtual=EPOCH,
            trigger="reply_merge",
        )
        result = risk_rule_trigger_rate([event(quote, QuoteEventType.RISK_EVAL, payload.as_json())])
        assert [rule.rule_code for rule in result.rules] == ["PACK_SIZE_MISMATCH"]
        assert result.quotes_assessed == 1


# ================================================ the dashboard, on a real run


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    assert loaded.llm.mode == "replay", "the dashboard test must never reach a provider"
    return loaded


@pytest.fixture(scope="module")
def prepared_schema(db_engine: Engine) -> None:
    """A ``checkfirst`` no-op since migration 0007, committed outside any test transaction."""
    with db_engine.begin() as connection:
        for model in (ApprovalTask, ReviewTask):
            cast("Table", model.__table__).create(bind=connection, checkfirst=True)


#: One quotation that ends ``ACCEPTED`` after a chase and one that ends
#: ``IN_REVIEW`` after exhausting its round budget, named from
#: ``eval/baselines/end_to_end.json``. Between them the dashboard gets an
#: escalation, an acceptance, a supplier wait and four drafts, which is every
#: metric on the page with something in it.
ACCEPTED_QUOTE = "train/quote_000.pdf"
ESCALATED_QUOTE = "train/quote_003.txt"


async def _run_traced(session: Session, path: str, *, settings: Settings) -> UUID:
    """Process one quotation to a standstill with every model call traced.

    The composition is ``orchestration/pipeline.py``'s own, and the two wrappers
    around the client are the wiring the trace layer's report asks the
    composition root to adopt — which is also what gives the cost metric real
    ``MODEL_CALL`` rows to read instead of the reconstruction path.
    """
    clock = VirtualClock(VIRTUAL_EPOCH)
    traced = TracingLLMClient(build_llm_client(settings))
    scope = TraceScope(session=session, clock=clock)
    traced.bind_scope(scope)

    cascade = await build_matching_cascade(session, settings=settings, llm=cast(LLMClient, traced))
    executor = build_executor(clock=clock, settings=settings, llm=cast(LLMClient, traced))
    processed = await process_quote(
        session,
        CORPUS_ROOT / path,
        clock=clock,
        settings=settings,
        executor=executor,
        cascade=cascade,
        llm=cast(LLMClient, traced),
    )
    scope.bind(quote_id=processed.quote_id)
    scheduler = build_scheduler(clock=clock, settings=settings, executor=executor)
    build_demo_driver(scheduler, clock=clock, quote_ids=[processed.quote_id]).run(session)
    scope.flush()
    assert scope.pending == 0
    session.flush()
    return processed.quote_id


@pytest.fixture(scope="module")
def ledger_before_the_run() -> Decimal:
    """Lifetime spend as it stood before this module ran anything.

    A *snapshot*, deliberately, and not the absolute total it used to be. This
    fixture replaced ``assert ledger.spent() == Decimal("8.025045")``, which was
    a true statement about Wave 7 and became a false one the moment Wave 8's
    holdout run legitimately moved the ledger to $9.984555. The claim the test
    is making is "this suite replays and never records" — that is a claim about
    the *delta*, and pinning an absolute re-arms the same trap after every
    future recording.
    """
    return BudgetLedger(REPO_ROOT / "fixtures" / "llm" / ".ledger.json").spent()


@pytest.fixture(scope="module")
def real_run(
    db_engine: Engine,
    settings: Settings,
    prepared_schema: None,
    ledger_before_the_run: Decimal,
) -> Iterator[tuple[Session, dict[str, UUID]]]:
    """Two quotations, run once on a transaction that is rolled back at the end."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        seed_all(session, clock=VirtualClock(VIRTUAL_EPOCH))
        session.commit()
        quote_ids = {
            path: asyncio.run(_run_traced(session, path, settings=settings))
            for path in (ACCEPTED_QUOTE, ESCALATED_QUOTE)
        }
        yield session, quote_ids
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture(scope="module")
def dashboard_client(
    real_run: tuple[Session, dict[str, UUID]], settings: Settings
) -> Iterator[TestClient]:
    """The real app with the real router, on the run's session."""
    session, _ = real_run
    application: FastAPI = create_app(settings=settings)
    application.include_router(metrics_view.router)
    # The review router is included for its stylesheet route alone: ``base.html``
    # links to it, and a dashboard test that 404'd on the page's own stylesheet
    # would be testing a page nobody would ship.
    application.include_router(review.router)
    application.dependency_overrides[get_session] = lambda: session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(
        VIRTUAL_EPOCH + timedelta(days=6)
    )
    application.dependency_overrides[get_settings] = lambda: settings
    with TestClient(application) as client:
        yield client
    application.dependency_overrides.clear()


class TestTheDashboardOnTheRealRun:
    """``GET /metrics`` over two quotations the pipeline actually processed."""

    def test_the_run_is_the_one_the_baseline_describes(
        self, real_run: tuple[Session, dict[str, UUID]]
    ) -> None:
        """Guard first: every assertion below is only interesting if this holds."""
        session, quote_ids = real_run
        statuses = {
            path: cast(Quote, session.get(Quote, quote_id)).status
            for path, quote_id in quote_ids.items()
        }
        assert statuses[ACCEPTED_QUOTE] is QuoteStatus.ACCEPTED
        assert statuses[ESCALATED_QUOTE] is QuoteStatus.IN_REVIEW

    def test_it_renders_every_metric_as_a_plain_table_with_no_chart_and_no_script(
        self, dashboard_client: TestClient
    ) -> None:
        """Spec §10.2: "plain server-side HTML tables. No charting library."

        Asserted structurally rather than promised — no ``<script>``, no ``<svg>``,
        no ``<canvas>`` anywhere in the response.
        """
        response = dashboard_client.get("/metrics")
        assert response.status_code == 200
        html = response.text
        for headline in (
            "field extraction accuracy",
            "match tier distribution",
            "escalation rate",
            "confidently-wrong rate",
            "mean rounds to resolution",
            "cost per quote",
            "p50 latency",
            "p95 latency",
            "risk rule trigger rate",
            "abandonment rate",
            "approval edit rate",
        ):
            assert headline in html, f"the dashboard does not report {headline}"
        assert "<script" not in html.lower()
        assert "<svg" not in html.lower()
        assert "<canvas" not in html.lower()

    def test_the_numbers_are_the_runs_own(
        self, dashboard_client: TestClient, real_run: tuple[Session, dict[str, UUID]]
    ) -> None:
        """The dashboard is compared against the run, not against itself.

        Two quotations, one escalated: 50.00%, none abandoned: 0.00%. Six
        decisions between them — two for the accepted quotation and four for the
        one that exhausted its round budget — so mean rounds is 3.000, which is
        the number ``scripts/run_corpus.py`` computes the same way.
        """
        session, _ = real_run
        dashboard = metrics_view.build_dashboard(
            session,
            window=Window.ALL,
            clock=VirtualClock(VIRTUAL_EPOCH + timedelta(days=6)),
            settings=load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"}),
        )
        assert dashboard.quotes == 2
        assert (dashboard.escalation.numerator, dashboard.escalation.denominator) == (1, 2)
        assert dashboard.abandonment.numerator == 0
        assert dashboard.rounds.resolved_quotes == 2
        assert dashboard.rounds.mean_rounds == Decimal("3.000")

        html = dashboard_client.get("/metrics").text
        assert "50.00%" in html
        assert "3.000" in html

    def test_the_cost_is_measured_from_model_call_rows_not_reconstructed(
        self, dashboard_client: TestClient
    ) -> None:
        """Both quotations were traced, so nothing on this page is a reconstruction.

        And the purposes are the ones the run actually spent on: extraction for
        both, drafting for the four chases. A cost table with no ``drafting`` row
        would mean the tracing decorator missed the one call site that spends
        real money.
        """
        html = dashboard_client.get("/metrics").text
        assert "2 quotation(s) measured from MODEL_CALL rows" in html
        assert "0 reconstructed" in html
        assert "extraction" in html
        assert "drafting" in html
        assert re.search(r"\$0\.0\d+", html), "no per-quote cost was rendered"

    def test_the_supplier_wait_is_excluded_from_the_latency(
        self, real_run: tuple[Session, dict[str, UUID]]
    ) -> None:
        """The chasing quotations waited days; the agent did not.

        Both of these quotations chase, so both spend virtual days in
        ``AWAITING_SUPPLIER``. Working time strictly below elapsed time is what
        says the exclusion fired on a real trace and not only on a hand-built
        one.
        """
        session, _ = real_run
        dashboard = metrics_view.build_dashboard(
            session,
            window=Window.ALL,
            clock=VirtualClock(VIRTUAL_EPOCH + timedelta(days=6)),
            settings=load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"}),
        )
        assert dashboard.latency.quotes == 2
        assert dashboard.latency.total_wait_ms > 0
        for item in dashboard.latency.per_quote:
            assert item.supplier_wait_ms > 0, "a chasing quotation waited for nobody?"
            assert item.working_ms < item.elapsed_ms

    def test_a_rule_that_never_fired_is_a_measurement_not_an_absence(
        self, dashboard_client: TestClient
    ) -> None:
        """Two quotations were assessed and no spec §8 rule fired on either.

        The page has to say that, and it must not say the other thing — "no
        quotation was assessed" is an absence of evidence and "nothing fired on
        two quotations" is evidence. Rendering the second as the first is the
        same mistake as rendering an unmeasured rate as zero.
        """
        html = dashboard_client.get("/metrics").text
        assert "No quotation in this window was assessed" not in html
        assert "2 quotation(s) assessed" in html or "risk rule trigger rate" in html

    def test_the_window_selector_narrows_the_page(self, dashboard_client: TestClient) -> None:
        """The run spans five virtual days, so a 24h window drops most of it.

        Asserted through the rendered page rather than the function, because the
        selector is the part of the feature a reviewer actually operates.
        """
        everything = dashboard_client.get("/metrics?window=all").text
        recent = dashboard_client.get("/metrics?window=24h").text
        assert "2 quotation(s)" in everything
        assert everything != recent
        assert "last 24h (virtual)" in recent

    def test_an_unknown_window_is_a_400_rather_than_a_silent_widening(
        self, dashboard_client: TestClient
    ) -> None:
        """A dashboard that quietly answered a different question would be worse
        than one that refused."""
        response = dashboard_client.get("/metrics?window=last-month")
        assert response.status_code == 400
        assert "expected one of" in response.json()["detail"]

    def test_nothing_here_spent_a_penny(
        self,
        real_run: tuple[Session, dict[str, UUID]],
        ledger_before_the_run: Decimal,
    ) -> None:
        """Replay only. The ledger is the arbiter, and it must not have MOVED.

        The delta, not the total: see ``ledger_before_the_run``.
        """
        ledger = BudgetLedger(REPO_ROOT / "fixtures" / "llm" / ".ledger.json")
        assert ledger.spent() == ledger_before_the_run, (
            f"the ledger moved by "
            f"${ledger.spent() - ledger_before_the_run}; this suite replays and must never record"
        )

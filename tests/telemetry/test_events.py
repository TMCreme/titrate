"""Seam I8 — the typed emitter and the reader, tested against a real table.

Three questions, and they are the three the audit test then relies on:

1. does each event type's payload validate against its schema, and refuse a
   payload that has drifted;
2. does the emitter put the model-call attribution in the *columns* rather than
   only in the payload, which is what spec §10.2 groups by;
3. is :class:`~titrate.telemetry.trace.TraceReader`'s ordering total and stable.

PostgreSQL is real here rather than mocked because two of the guarantees are the
database's: ``created_at_real`` comes from ``clock_timestamp()``, and the
``NOT NULL`` on ``created_at_virtual`` is what stops an event from being written
without a business timestamp.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from typing import Any
from uuid import UUID

import pytest
from pydantic import ValidationError
from sqlalchemy import text
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Supplier
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.infra.clock import VirtualClock
from titrate.infra.llm.base import ModelCall
from titrate.telemetry.events import (
    PAYLOAD_SCHEMAS,
    ActionPayload,
    CorrectionPayload,
    DecisionPayload,
    EscalationPayload,
    EventEmitter,
    MergePayload,
    ModelCallPayload,
    RiskEvalPayload,
    StateChangePayload,
)
from titrate.telemetry.trace import (
    TraceReader,
    TraceScope,
    TracingLLMClient,
    UntracedModelCallError,
    current_scope,
    trace_scope,
)


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(VIRTUAL_EPOCH)


@pytest.fixture
def emitter(clock: VirtualClock) -> EventEmitter:
    return EventEmitter(clock)


@pytest.fixture
def quote_id(db_session: Session, clock: VirtualClock) -> UUID:
    supplier = Supplier(
        name="Cipla Ltd",
        email="quotes@cipla.example",
        country="IN",
        is_approved=True,
        persona=PersonaName.COOPERATIVE,
        persona_seed=17,
    )
    db_session.add(supplier)
    db_session.flush()
    quote = QuoteRepository(clock).create(
        db_session,
        NewQuote(
            supplier_id=supplier.id,
            source_type="pdf",
            source_uri="fixtures/quotes/q-0007.pdf",
            raw_text="QUOTATION 0007\nAmoxicillin 500mg caps, qty 5000 @ 0.0410 USD",
        ),
    )
    return quote.id


def make_call(**overrides: Any) -> ModelCall:  # noqa: ANN401
    fields: dict[str, Any] = {
        "prompt_tokens": 4_412,
        "completion_tokens": 1_688,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "cost_usd": Decimal("0.063240"),
        "latency_ms": 8_140,
        "model_id": "claude-opus-5",
        "purpose": "extraction",
    }
    fields.update(overrides)
    return ModelCall(**fields)


STATE = {
    "round_no": 1,
    "rounds_budget": 3,
    "deadline_virtual": VIRTUAL_EPOCH + timedelta(days=5),
    "outstanding_fields": {"1": ["unit_price"]},
    "risk_findings": [],
    "extraction_failed_after_repair": False,
    "consecutive_no_progress": 0,
    "all_lines_confident": True,
}


class TestPayloadSchemas:
    """Every event type has a schema, and the schema is what the row must match."""

    def test_every_event_type_has_a_payload_schema(self) -> None:
        # Collected from the enum rather than listed, so an event type added
        # without a schema fails here instead of at the first row it writes.
        assert set(PAYLOAD_SCHEMAS) == set(QuoteEventType)

    def test_state_change_keeps_the_reserved_keys_out_of_the_callers_reach(self) -> None:
        payload = StateChangePayload(
            **{"from": "RECEIVED", "to": "EXTRACTED"},
            reason="extracted",
            detail={"lines": 4},
        )
        rendered = payload.as_json()
        assert rendered["from"] == "RECEIVED"
        assert rendered["to"] == "EXTRACTED"
        # The caller's data is nested, so no call site can shadow from/to/reason.
        assert rendered["detail"] == {"lines": 4}

    def test_a_drifted_key_is_refused_rather_than_stored(self) -> None:
        # The whole point of the typed emitter. A free-form dict would have
        # accepted "cost" happily and made every cost metric quietly wrong.
        with pytest.raises(ValidationError):
            ModelCallPayload(
                purpose="extraction",
                model_id="claude-opus-5",
                prompt_tokens=1,
                completion_tokens=1,
                cost_usd=Decimal("0.01"),
                latency_ms=1,
                cost="0.01",  # type: ignore[call-arg]
            )

    def test_money_serialises_as_a_string_and_survives_the_round_trip(self) -> None:
        payload = ModelCallPayload.of(make_call(cost_usd=Decimal("0.063240")))
        assert payload.as_json()["cost_usd"] == "0.063240"
        assert Decimal(payload.as_json()["cost_usd"]) == Decimal("0.063240")

    def test_the_model_call_payload_is_built_from_the_call_and_agrees_with_it(self) -> None:
        call = make_call(purpose="drafting", model_id="claude-sonnet-5")
        payload = ModelCallPayload.of(call, stage="discarded", accepted=False)
        assert payload.purpose == "drafting"
        assert payload.model_id == "claude-sonnet-5"
        assert payload.prompt_tokens == call.prompt_tokens
        assert payload.accepted is False
        assert payload.stage == "discarded"

    def test_a_correction_carries_the_confidence_recorded_at_extraction(self) -> None:
        # Spec §10.2's confidently-wrong rate joins on this number. Reading it
        # from quote_line at correction time would read the corrected value.
        payload = CorrectionPayload(
            line_no=2,
            field="unit_price",
            from_value="0.0410",
            to_value="0.0510",
            confidence_at_extraction=Decimal("0.910"),
            reviewer="ops@axmed.example",
        )
        assert payload.as_json()["confidence_at_extraction"] == "0.910"


class TestTheEmitter:
    """One row per call, both timestamps, attribution in the columns."""

    def test_a_decision_row_carries_the_run_the_round_and_both_timestamps(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID
    ) -> None:
        event = emitter.decision(
            db_session,
            quote_id=quote_id,
            payload=DecisionPayload(
                action="CHASE",
                reason="fields_outstanding",
                detail={"fields": {"1": ["unit_price"]}},
                state=STATE,  # type: ignore[arg-type]
                decided_at_virtual=VIRTUAL_EPOCH,
            ),
            agent_run_id=None,
            round_no=1,
        )
        assert event.round_no == 1
        assert event.created_at_real is not None
        assert event.created_at_virtual == VIRTUAL_EPOCH
        assert event.cost_usd is None
        # No run yet: round 1 is decided before the executor has anything to
        # point at, and a NULL here is the fact rather than a gap.
        assert event.agent_run_id is None

    def test_a_model_call_row_fills_the_four_attribution_columns(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID
    ) -> None:
        call = make_call()
        event = emitter.model_call(db_session, quote_id=quote_id, call=call, round_no=1)
        # The columns, not the payload: spec §10.2 is a GROUP BY over these.
        assert event.purpose == "extraction"
        assert event.model_id == "claude-opus-5"
        assert event.latency_ms == 8_140
        assert Decimal(str(event.cost_usd)) == Decimal("0.063240")
        # And the payload agrees with the columns rather than restating them wrong.
        assert event.payload["prompt_tokens"] == call.prompt_tokens

    def test_the_cost_column_is_numeric_not_a_float(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID
    ) -> None:
        emitter.model_call(
            db_session, quote_id=quote_id, call=make_call(cost_usd=Decimal("0.000005"))
        )
        stored = db_session.execute(
            text("SELECT cost_usd FROM quote_event WHERE quote_id = :id"), {"id": quote_id}
        ).scalar_one()
        assert isinstance(stored, Decimal)
        assert stored == Decimal("0.000005")

    def test_the_emitter_refuses_a_payload_of_the_wrong_type(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID
    ) -> None:
        # Would have serialised as valid JSONB and been wrong forever.
        with pytest.raises(TypeError, match="ACTION takes a ActionPayload"):
            emitter.action(
                db_session,
                quote_id=quote_id,
                payload=EscalationPayload(reason="risk_blocking"),  # type: ignore[arg-type]
            )

    def test_virtual_time_defaults_to_the_clock_and_never_to_wall_time(
        self, db_session: Session, clock: VirtualClock, quote_id: UUID
    ) -> None:
        clock.advance(timedelta(days=2))
        event = EventEmitter(clock).escalation(
            db_session,
            quote_id=quote_id,
            payload=EscalationPayload(reason="low_confidence", flagged_fields={"1": ["quantity"]}),
        )
        assert event.created_at_virtual == VIRTUAL_EPOCH + timedelta(days=2)
        # Wall time is years away from the simulated epoch; if this row had been
        # stamped from the system clock the difference would be enormous.
        assert abs(event.created_at_real - event.created_at_virtual) > timedelta(days=30)

    @pytest.mark.parametrize(
        ("event_type", "payload"),
        [
            (QuoteEventType.RISK_EVAL, "risk_eval"),
            (QuoteEventType.MERGE, "merge"),
            (QuoteEventType.CORRECTION, "correction"),
        ],
    )
    def test_every_remaining_type_round_trips_through_its_schema(
        self,
        db_session: Session,
        emitter: EventEmitter,
        quote_id: UUID,
        event_type: QuoteEventType,
        payload: str,
    ) -> None:
        payloads = {
            "risk_eval": RiskEvalPayload(
                findings=[],
                blocking=0,
                advisory=0,
                rule_codes=[],
                evaluated_at_virtual=VIRTUAL_EPOCH,
                trigger="intake",
            ),
            "merge": MergePayload(
                reply={
                    "round_no": 1,
                    "persona": "cooperative",
                    "body": "0.0510 USD per unit.",
                    "supplied": [
                        {"line_no": 1, "field": "unit_price", "kind": "decimal", "value": "0.0510"}
                    ],
                    "received_at_virtual": VIRTUAL_EPOCH,
                },  # type: ignore[arg-type]
                filled={"1": ["unit_price"]},
                made_progress=True,
                outstanding={},
            ),
            "correction": CorrectionPayload(field="unit_price", to_value="0.0510"),
        }
        emit = getattr(emitter, payload)
        event = emit(db_session, quote_id=quote_id, payload=payloads[payload])
        # Read back through the schema: what the database holds must still
        # validate, which is the property the audit test asserts over a real run.
        PAYLOAD_SCHEMAS[event_type].model_validate(event.payload)


class TestTheScopeAndTheTracingClient:
    """P4, structurally: a call that reaches a provider cannot avoid a row."""

    def test_a_call_is_traced_before_its_result_reaches_the_caller(
        self, db_session: Session, clock: VirtualClock, quote_id: UUID
    ) -> None:
        scope = TraceScope(session=db_session, clock=clock, quote_id=quote_id)

        class Counting:
            async def text(self, **_kwargs: Any) -> Any:  # noqa: ANN401
                from titrate.infra.llm.base import TextResult

                return TextResult(value="drafted", call=make_call(purpose="drafting"))

        client = TracingLLMClient(Counting(), scope=scope)  # type: ignore[arg-type]
        result = asyncio.run(client.text(system="s", user="u", purpose="drafting"))
        assert result.value == "drafted"
        rows = TraceReader().model_calls(TraceReader().events(db_session, quote_id))
        assert [row.purpose for row in rows] == ["drafting"]

    def test_a_call_with_no_scope_raises_rather_than_going_untraced(self) -> None:
        class Fake:
            async def text(self, **_kwargs: Any) -> Any:  # noqa: ANN401
                from titrate.infra.llm.base import TextResult

                return TextResult(value="x", call=make_call())

        client = TracingLLMClient(Fake())  # type: ignore[arg-type]
        with pytest.raises(UntracedModelCallError):
            asyncio.run(client.text(system="s", user="u", purpose="drafting"))

    def test_calls_made_before_the_quote_exists_are_buffered_and_then_written(
        self, db_session: Session, clock: VirtualClock, quote_id: UUID
    ) -> None:
        # ingest_and_extract's shape: the adjudication tier can fire before the
        # quote row is flushed, and quote_event.quote_id is NOT NULL.
        scope = TraceScope(session=db_session, clock=clock)
        scope.record(make_call(purpose="adjudication"))
        assert scope.pending == 1
        scope.bind(quote_id=quote_id)
        assert scope.pending == 0
        rows = TraceReader().model_calls(TraceReader().events(db_session, quote_id))
        assert [row.purpose for row in rows] == ["adjudication"]

    def test_the_scope_is_visible_through_the_context_variable(
        self, db_session: Session, clock: VirtualClock, quote_id: UUID
    ) -> None:
        assert current_scope() is None
        with trace_scope(db_session, clock, quote_id=quote_id) as scope:
            assert current_scope() is scope
        assert current_scope() is None

    def test_leaving_a_scope_with_an_unattributable_call_is_an_error(
        self, db_session: Session, clock: VirtualClock
    ) -> None:
        # The money was spent and nothing in the trace says so. Failing loudly
        # beats a cost-per-quote figure that is short by an unknown amount.
        with (
            pytest.raises(UntracedModelCallError, match="never learned"),
            trace_scope(db_session, clock) as scope,
        ):
            scope.record(make_call())

    def test_an_exception_inside_the_scope_wins_over_the_telemetry_complaint(
        self, db_session: Session, clock: VirtualClock
    ) -> None:
        with pytest.raises(ZeroDivisionError), trace_scope(db_session, clock) as scope:
            scope.record(make_call())
            raise ZeroDivisionError


class TestTheReader:
    """Ordering is total and stable, and the slices agree with the columns."""

    def _emit_three(
        self, session: Session, emitter: EventEmitter, quote_id: UUID, clock: VirtualClock
    ) -> None:
        emitter.model_call(session, quote_id=quote_id, call=make_call(), round_no=None)
        clock.advance(timedelta(hours=1))
        emitter.decision(
            session,
            quote_id=quote_id,
            payload=DecisionPayload(
                action="CHASE",
                reason="fields_outstanding",
                state=STATE,  # type: ignore[arg-type]
                decided_at_virtual=clock.now(),
            ),
            round_no=1,
        )
        emitter.action(
            session,
            quote_id=quote_id,
            payload=ActionPayload(
                action="CHASE", quote_status="AWAITING_SUPPLIER", run_state="ACTIVE"
            ),
            round_no=1,
        )

    def test_the_order_is_the_order_they_happened_in_and_repeats(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID, clock: VirtualClock
    ) -> None:
        self._emit_three(db_session, emitter, quote_id, clock)
        reader = TraceReader()
        first = tuple(event.event_type for event in reader.events(db_session, quote_id))
        second = tuple(event.event_type for event in reader.events(db_session, quote_id))
        assert first == (
            QuoteEventType.MODEL_CALL,
            QuoteEventType.DECISION,
            QuoteEventType.ACTION,
        )
        # Stable, not merely usually right: a trace pane that reorders itself
        # between two refreshes is a trace nobody trusts.
        assert first == second

    def test_cost_by_purpose_reads_the_columns(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID
    ) -> None:
        emitter.model_call(db_session, quote_id=quote_id, call=make_call())
        emitter.model_call(
            db_session,
            quote_id=quote_id,
            call=make_call(purpose="drafting", cost_usd=Decimal("0.001500")),
        )
        emitter.model_call(
            db_session,
            quote_id=quote_id,
            call=make_call(purpose="drafting", cost_usd=Decimal("0.002500")),
        )
        reader = TraceReader()
        events = reader.events(db_session, quote_id)
        assert reader.cost_by_purpose(events) == {
            "drafting": Decimal("0.004000"),
            "extraction": Decimal("0.063240"),
        }
        assert reader.total_cost(events) == Decimal("0.067240")

    def test_rounds_group_by_the_column_when_it_is_populated(
        self, db_session: Session, emitter: EventEmitter, quote_id: UUID, clock: VirtualClock
    ) -> None:
        self._emit_three(db_session, emitter, quote_id, clock)
        reader = TraceReader()
        rounds = reader.rounds(reader.events(db_session, quote_id))
        assert [item.round_no for item in rounds] == [1]
        assert len(rounds[0].of_type(QuoteEventType.DECISION)) == 1
        assert len(rounds[0].of_type(QuoteEventType.ACTION)) == 1
        # The model call was emitted with round_no=None — intake work, before the
        # first decision — so it belongs to no round rather than to round 1.
        assert len(rounds[0].of_type(QuoteEventType.MODEL_CALL)) == 0

    def test_a_decision_without_a_round_column_is_attributed_from_its_payload(
        self, db_session: Session, quote_id: UUID, clock: VirtualClock
    ) -> None:
        """The compatibility path: rows written before Prompt 35 carry no round.

        ``AgentExecutor`` wrote ``DECISION`` and ``ACTION`` rows for three waves
        with no ``round_no`` column to write to, and those rows are in every
        committed trace. The reader reconstructs their round from the
        ``AgentState`` snapshot the decision carries, so a trace that predates
        the column still groups correctly — and the reconstruction agrees with
        the column wherever both exist.
        """
        db_session.add(
            QuoteEvent(
                quote_id=quote_id,
                event_type=QuoteEventType.DECISION.value,
                payload={
                    "action": "CHASE",
                    "reason": "fields_outstanding",
                    "detail": {},
                    "state": {
                        **STATE,
                        "round_no": 2,
                        "deadline_virtual": VIRTUAL_EPOCH.isoformat(),
                    },
                    "decided_at_virtual": VIRTUAL_EPOCH.isoformat(),
                },
                created_at_virtual=clock.now(),
            )
        )
        db_session.flush()
        reader = TraceReader()
        rounds = reader.rounds(reader.events(db_session, quote_id))
        assert [item.round_no for item in rounds] == [2]

    def test_the_status_path_reconstructs_from_state_change_rows_alone(
        self, db_session: Session, clock: VirtualClock, quote_id: UUID
    ) -> None:
        quotes = QuoteRepository(clock)
        quotes.transition(db_session, quote_id, QuoteStatus.EXTRACTED, reason="extracted")
        quotes.transition(db_session, quote_id, QuoteStatus.ASSESSED, reason="risk_evaluated")
        reader = TraceReader()
        assert reader.status_path(reader.events(db_session, quote_id)) == (
            "RECEIVED",
            "EXTRACTED",
            "ASSESSED",
        )


def test_the_module_never_reads_wall_time() -> None:
    """AGENT_CONTRACT §I1: ``infra/clock.py`` is the only reader of real time.

    Asserted here as well as by ``scripts/check_time_usage.py`` because the
    trace layer is the module most tempted to break it — ``created_at_real`` is
    literally wall time, and the answer is that PostgreSQL supplies it.
    """
    import inspect

    from titrate.telemetry import events, trace

    for module in (events, trace):
        source = inspect.getsource(module)
        assert "datetime.now" not in source
        assert "utcnow" not in source


def test_created_at_real_comes_from_the_database(
    db_session: Session, emitter: EventEmitter, quote_id: UUID
) -> None:
    before = db_session.execute(text("SELECT clock_timestamp()")).scalar_one()
    event = emitter.model_call(db_session, quote_id=quote_id, call=make_call())
    after = db_session.execute(text("SELECT clock_timestamp()")).scalar_one()
    assert before <= event.created_at_real <= after
    assert event.created_at_real.tzinfo is not None
    assert event.created_at_real > datetime(2000, 1, 1, tzinfo=UTC)

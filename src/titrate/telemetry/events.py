"""Seam I8 — the typed event emitter. Spec §10.1, plan.md Prompt 35.

**One function per event type, each taking a typed payload.** That sentence is
the whole design, and the reason for it is not tidiness: a payload nobody can
validate is a payload nobody can query. Every metric in spec §10.2 is a ``GROUP
BY`` over these rows, so the moment one call site writes ``{"cost": ...}`` where
every other writes ``{"cost_usd": ...}``, the cost-per-quote figure is quietly
wrong and nothing fails. The payload classes below are Pydantic models with
``extra="forbid"``, so that call site does not compile past its first test run.

Three rules hold across every emitter here.

**Both timestamps, on every row, always.** ``created_at_virtual`` comes from the
injected :class:`~titrate.infra.clock.Clock` — the business timeline, which for
a simulated five-day chase is the only timeline that means anything — and
``created_at_real`` comes from PostgreSQL's ``clock_timestamp()``, because
``infra/clock.py`` is the only module in ``src/`` permitted to read wall time
(AGENT_CONTRACT §I1) and the database is not bound by that rule. One server-side
clock also means the ordering of the trace cannot be perturbed by skew between
two processes.

**Money is a ``Decimal``, never a float**, from :class:`ModelCall` straight into
``numeric(10,6)``. Nothing here rounds, and nothing here parses a cost back out
of prose.

**The row is written into the caller's session and flushed, not committed.** A
trace row and the thing it describes therefore live or die in the same
transaction: a rolled-back round leaves no claim that it happened. This is the
same guarantee ``QuoteRepository.transition`` gives the ``STATE_CHANGE`` row,
generalised to the other seven types.

``STATE_CHANGE`` is emitted by
:meth:`titrate.domain.repositories.QuoteRepository.transition` rather than from
here, because the status write and its event have to be one flush and the
repository owns the status write. :class:`StateChangePayload` is still declared
here — it is the schema those rows are validated against, and the audit test
validates them.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.infra.clock import Clock
from titrate.infra.llm.base import ModelCall

__all__ = [
    "ActionPayload",
    "ContradictionSnapshot",
    "CorrectionPayload",
    "DecisionPayload",
    "EscalationPayload",
    "EventEmitter",
    "EventPayload",
    "MergePayload",
    "MergedReplySnapshot",
    "ModelCallPayload",
    "PAYLOAD_SCHEMAS",
    "RiskEvalPayload",
    "RiskFindingSnapshot",
    "StateChangePayload",
    "StateSnapshot",
    "SuppliedFieldSnapshot",
]


class EventPayload(BaseModel):
    """Base for every ``quote_event.payload``.

    ``extra="forbid"`` is the load-bearing setting. The trace is read by the
    metrics module, the review UI's trace pane and the evaluation harness, and
    all three key on field names; a typo'd key that merely landed in the JSONB
    would be invisible to every one of them and would still make the row look
    complete.

    ``frozen`` because an event is a fact. Correcting one is a ``CORRECTION``
    event, never an edit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    def as_json(self) -> dict[str, Any]:
        """The JSONB form: aliases applied, ``Decimal`` and ``UUID`` as strings.

        ``mode="json"`` is what keeps a price out of binary floating point — a
        ``Decimal("2.5000")`` serialises as ``"2.5000"`` and comes back equal to
        itself, which ``float`` would not.
        """
        return self.model_dump(mode="json", by_alias=True)


# ----------------------------------------------------------------- the snapshots


class RiskFindingSnapshot(EventPayload):
    """One :class:`~titrate.decision.risk.types.RiskFinding` as it appears in a payload."""

    rule_code: str
    severity: str
    line_id: UUID | None = None
    observed_value: str
    expected_bound: str
    message: str


class StateSnapshot(EventPayload):
    """The :class:`~titrate.decision.agent_types.AgentState` fields the policy read.

    Every input :func:`~titrate.decision.policy.select_action` takes and nothing
    else, so a reviewer can replay the pure policy against this snapshot and get
    the same action back. Extra context would invite an explanation the code
    could not actually have used.
    """

    round_no: int
    rounds_budget: int
    deadline_virtual: datetime
    outstanding_fields: dict[str, list[str]]
    risk_findings: list[RiskFindingSnapshot]
    extraction_failed_after_repair: bool
    consecutive_no_progress: int
    all_lines_confident: bool


class SuppliedFieldSnapshot(EventPayload):
    """One ``(line_no, field, value)`` triple a supplier stated.

    ``kind`` travels with ``value`` because both are strings on the way out:
    ``SuppliedField.from_dict`` needs to know whether ``"30"`` was an ``int``, a
    ``Decimal`` or prose, and a JSON number would have destroyed the distinction
    before anyone could ask.
    """

    line_no: int
    field: str
    kind: str
    value: str


class ContradictionSnapshot(EventPayload):
    """A value the supplier revised — spec §4.6's ``CONTRADICTORY_VALUE``."""

    line_no: int | None = None
    field: str
    existing: str | None = None
    incoming: str | None = None


class MergedReplySnapshot(EventPayload):
    """The supplier's turn, kept whole.

    This payload is the **only** record of the supplier's words in the database,
    and ``AgentExecutor.thread_for`` reads it back to rebuild the correspondence
    the next round's drafter is shown. Dropping ``body`` to save space would cost
    the drafter its memory.
    """

    round_no: int
    persona: str
    body: str
    supplied: list[SuppliedFieldSnapshot]
    received_at_virtual: datetime


# ------------------------------------------------------------------ the payloads


class DecisionPayload(EventPayload):
    """``DECISION`` — spec §4.3's chosen action and everything that drove it."""

    action: str
    reason: str
    detail: dict[str, Any] = Field(default_factory=dict)
    state: StateSnapshot
    decided_at_virtual: datetime


class ActionPayload(EventPayload):
    """``ACTION`` — what executing the decision actually did.

    The five fields are the ones every branch can answer. Branch-specific facts
    live in ``detail``, which is where the CHASE branch puts its ``"sent":
    false`` — stated rather than implied, because this project has no outbound
    transport at all (WAVE_6_REPORT §3(f)) and a reader of the trace should
    conclude that from a value it can see rather than from an absence.
    """

    action: str
    quote_status: str
    run_state: str
    offers_written: int = 0
    detail: dict[str, Any] = Field(default_factory=dict)


class ModelCallPayload(EventPayload):
    """``MODEL_CALL`` — one provider round trip, spec §10.1's last sentence.

    The four columns (``cost_usd``, ``latency_ms``, ``model_id``, ``purpose``)
    carry what §10.2 groups by; this payload carries the token counts that
    explain the cost, so "why did extraction cost 2.4× the estimate" is
    answerable from the trace rather than from a provider dashboard.

    ``accepted=False`` marks a call whose result was thrown away — the draft
    attempt the price-invention guard rejected, most of all. It is still billed
    and it is still traced, because the stage where the agent had most trouble
    is precisely the one a cost metric must not under-report.
    """

    purpose: str
    model_id: str
    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int = 0
    cache_creation_tokens: int = 0
    cost_usd: Decimal
    latency_ms: int
    stage: str | None = None
    accepted: bool = True

    @classmethod
    def of(
        cls, call: ModelCall, *, stage: str | None = None, accepted: bool = True
    ) -> ModelCallPayload:
        """Build the payload from seam I2's :class:`ModelCall` — the only constructor used.

        Every field comes off the call. A hand-assembled payload could disagree
        with the columns beside it about what the call cost, and then the trace
        would contradict itself.
        """
        return cls(
            purpose=call.purpose,
            model_id=call.model_id,
            prompt_tokens=call.prompt_tokens,
            completion_tokens=call.completion_tokens,
            cache_read_tokens=call.cache_read_tokens,
            cache_creation_tokens=call.cache_creation_tokens,
            cost_usd=call.cost_usd,
            latency_ms=call.latency_ms,
            stage=stage,
            accepted=accepted,
        )


class StateChangePayload(EventPayload):
    """``STATE_CHANGE`` — one edge of the spec §3.4 graph, walked.

    ``from``/``to`` are spelled with aliases because ``from`` is a Python
    keyword and the column has been written under that name since Wave 2. The
    caller's own data is nested under ``detail`` so that no call site can shadow
    the three keys every reader relies on.
    """

    from_status: str = Field(alias="from")
    to_status: str = Field(alias="to")
    reason: str
    detail: dict[str, Any] = Field(default_factory=dict)


class RiskEvalPayload(EventPayload):
    """``RISK_EVAL`` — one pass of the spec §8 rules over a quotation.

    Emitted at intake and again after every merge, so "when did
    ``PRICE_ABOVE_BAND`` start firing on this quote" is a question the trace
    answers. ``findings`` is the whole report rather than a count: the count is
    ``len``, and the rule that fired is the thing a reviewer needs.
    """

    findings: list[RiskFindingSnapshot]
    blocking: int
    advisory: int
    rule_codes: list[str]
    evaluated_at_virtual: datetime
    trigger: str


class MergePayload(EventPayload):
    """``MERGE`` — spec §4.6, the reply and what merging it changed."""

    reply: MergedReplySnapshot
    filled: dict[str, list[str]]
    document_filled: list[str] = Field(default_factory=list)
    made_progress: bool
    outstanding: dict[str, list[str]]
    contradictions: list[ContradictionSnapshot] = Field(default_factory=list)
    unmatched_lines: list[int] = Field(default_factory=list)


class EscalationPayload(EventPayload):
    """``ESCALATION`` — a quotation handed to a person.

    Distinct from the ``ACTION`` row on purpose. ``ACTION`` is "what this round
    did", one per round; an escalation is something that happened to the
    *quotation*, and the review queue is built from it.
    """

    reason: str
    review_task_id: UUID | None = None
    flagged_fields: dict[str, list[str]] = Field(default_factory=dict)
    detail: dict[str, Any] = Field(default_factory=dict)


class CorrectionPayload(EventPayload):
    """``CORRECTION`` — a reviewer overriding a value the agent extracted.

    ``confidence_at_extraction`` is the confidence recorded **when the value was
    extracted**, not when it was corrected, and carrying it here is what makes
    spec §10.2's confidently-wrong rate computable from the trace alone: the
    join it needs is otherwise against a column the correction itself has just
    overwritten.
    """

    line_no: int | None = None
    field: str
    from_value: str | None = None
    to_value: str | None = None
    confidence_at_extraction: Decimal | None = None
    reviewer: str | None = None
    review_task_id: UUID | None = None


#: Every event type mapped to the payload class its rows must validate against.
#: The audit test walks a real run's trace through this table, so a new event
#: type without a schema fails at the first row it writes.
PAYLOAD_SCHEMAS: dict[QuoteEventType, type[EventPayload]] = {
    QuoteEventType.DECISION: DecisionPayload,
    QuoteEventType.ACTION: ActionPayload,
    QuoteEventType.MODEL_CALL: ModelCallPayload,
    QuoteEventType.STATE_CHANGE: StateChangePayload,
    QuoteEventType.RISK_EVAL: RiskEvalPayload,
    QuoteEventType.MERGE: MergePayload,
    QuoteEventType.ESCALATION: EscalationPayload,
    QuoteEventType.CORRECTION: CorrectionPayload,
}


# ------------------------------------------------------------------- the emitter


class EventEmitter:
    """The only writer of ``quote_event`` rows outside the transition guard.

    Constructed with a clock and nothing else: the session arrives per call,
    because the emitter is long-lived (one per executor, one per scope) and a
    session is not.
    """

    __slots__ = ("_clock",)

    def __init__(self, clock: Clock) -> None:
        self._clock = clock

    # -- one function per event type --------------------------------------

    def decision(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: DecisionPayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.DECISION,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def action(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: ActionPayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.ACTION,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def model_call(
        self,
        session: Session,
        *,
        quote_id: UUID,
        call: ModelCall,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        stage: str | None = None,
        accepted: bool = True,
        at: datetime | None = None,
    ) -> QuoteEvent:
        """Trace one provider round trip.

        Takes the :class:`ModelCall` itself rather than a payload, because the
        four attribution columns and the payload have to agree and the way to
        guarantee that is to derive both from one object. This is the emitter
        principle P4 is about: every model call in the project produces one of
        these rows before its result reaches a caller.
        """
        return self._emit(
            session,
            QuoteEventType.MODEL_CALL,
            quote_id=quote_id,
            payload=ModelCallPayload.of(call, stage=stage, accepted=accepted),
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
            cost_usd=call.cost_usd,
            latency_ms=call.latency_ms,
            model_id=call.model_id,
            purpose=call.purpose,
        )

    def state_change(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: StateChangePayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        """Trace a status transition.

        Callers should reach ``QuoteRepository.transition`` instead, which walks
        the spec §3.4 edge and emits this in the same flush. This exists for the
        one case that is not a quote-status change — a run state moving without
        the quotation moving — and for tests.
        """
        return self._emit(
            session,
            QuoteEventType.STATE_CHANGE,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def risk_eval(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: RiskEvalPayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.RISK_EVAL,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def merge(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: MergePayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.MERGE,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def escalation(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: EscalationPayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.ESCALATION,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    def correction(
        self,
        session: Session,
        *,
        quote_id: UUID,
        payload: CorrectionPayload,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
        at: datetime | None = None,
    ) -> QuoteEvent:
        return self._emit(
            session,
            QuoteEventType.CORRECTION,
            quote_id=quote_id,
            payload=payload,
            agent_run_id=agent_run_id,
            round_no=round_no,
            at=at,
        )

    # -- the one place a row is constructed --------------------------------

    def _emit(
        self,
        session: Session,
        event_type: QuoteEventType,
        *,
        quote_id: UUID,
        payload: EventPayload,
        agent_run_id: UUID | None,
        round_no: int | None,
        at: datetime | None,
        cost_usd: Decimal | None = None,
        latency_ms: int | None = None,
        model_id: str | None = None,
        purpose: str | None = None,
    ) -> QuoteEvent:
        """Write one row and flush it.

        Flushed rather than left pending because callers want ``event.id`` — the
        executor stores it on ``agent_run``, the approval task points at it —
        and because a row that never reaches the database until commit time
        would be stamped ``created_at_real`` at commit time, which is not when it
        happened.
        """
        if not isinstance(payload, PAYLOAD_SCHEMAS[event_type]):
            # A payload of the wrong class would validate as JSONB and be wrong
            # forever. Cheaper to say so here than to discover it in a metric.
            raise TypeError(
                f"{event_type.value} takes a {PAYLOAD_SCHEMAS[event_type].__name__}; "
                f"got {type(payload).__name__}"
            )
        event = QuoteEvent(
            quote_id=quote_id,
            agent_run_id=agent_run_id,
            round_no=round_no,
            event_type=event_type.value,
            payload=payload.as_json(),
            cost_usd=cost_usd,
            latency_ms=latency_ms,
            model_id=model_id,
            purpose=purpose,
            created_at_virtual=at if at is not None else self._clock.now(),
        )
        session.add(event)
        session.flush()
        return event

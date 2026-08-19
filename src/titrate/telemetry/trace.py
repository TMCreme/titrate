"""Reading the trace, and the plumbing that guarantees there is one to read.

Two halves, and they exist for the two directions principle P4 has to hold in.

**Writing — :class:`TraceScope` and :class:`TracingLLMClient`.** P4 says every
model call is traced *before it returns*. A convention cannot promise that; a
decorator can. :class:`TracingLLMClient` wraps seam I2 and emits a
``MODEL_CALL`` row for every call that passes through it — ``structured``,
``text`` and both raw-capturing variants — and raises rather than silently
dropping a call it cannot attribute. Wrap the client once at the composition
root and there is no untraced path left, because there is no other way to reach
a provider: AGENT_CONTRACT §3 forbids a provider SDK import outside
``infra/llm/anthropic_adapter.py``, so every call in the project goes through
the one interface this decorator implements.

**Reading — :class:`TraceReader`.** The ordered event stream for one quotation,
which is what the review UI's trace pane renders and what the metrics module
computes from. Ordering is by ``created_at_real`` with the primary key as a
tiebreak, so the sequence is total and stable rather than merely usually right.

Two things about the scope are worth stating because they are not obvious.

**Model calls made before the quotation exists are buffered, not dropped.**
``ingest_and_extract`` creates the quote row and only then extracts, but the
matching cascade's adjudication tier and consensus can both run inside that same
call, and ``quote_event.quote_id`` is ``NOT NULL``. So a call made while the
scope has no quotation is held and written by :meth:`TraceScope.bind`. Its
``created_at_virtual`` is the instant the call was made; its ``created_at_real``
is the instant it was written, which is the one place in the trace where the two
disagree about ordering. Binding early — right after the quote row is created —
keeps that window to a few milliseconds, and the handoff in this wave's report
asks for exactly that.

**The scope is resolved explicitly first and from a context variable second.**
``AgentExecutor._run_sync`` runs drafting on a worker thread when a loop is
already running, and a thread starts with an empty context: a contextvar-only
design would lose the scope precisely on the drafting path, which is the one
call site spending real money. So a client constructed with an explicit scope
uses it, and the contextvar exists for the case a long-lived client serves many
quotations concurrently.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar, Token
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol, cast, runtime_checkable
from uuid import UUID

from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.infra.clock import Clock
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    RawCapturingLLMClient,
    StructuredResult,
    TextResult,
)
from titrate.telemetry.events import EventEmitter

__all__ = [
    "RoundTrace",
    "TraceReader",
    "TraceScope",
    "TracedEvent",
    "TracingLLMClient",
    "UntracedModelCallError",
    "current_scope",
    "trace_scope",
]


class UntracedModelCallError(RuntimeError):
    """A model call reached a tracing client with nowhere to record it.

    Raised rather than warned. An untraced call is a hole in the cost
    attribution that spec §10.2 is built from, and a hole that fails loudly at
    the first call is cheaper than one discovered when a cost-per-quote figure
    turns out to be an underestimate of unknown size.
    """


@dataclass(slots=True)
class _PendingCall:
    """A model call made before the scope knew which quotation it belonged to."""

    call: ModelCall
    at_virtual: datetime
    stage: str | None
    accepted: bool
    agent_run_id: UUID | None
    round_no: int | None


@dataclass(slots=True)
class TraceScope:
    """What a model call is *about*, for as long as one piece of work lasts.

    Mutable on purpose, and mutated through :meth:`bind` alone. A quotation
    acquires an id, then an agent run, then a round number, in that order and at
    three different moments; a frozen scope would mean re-wrapping the client
    three times per quotation.
    """

    session: Session
    clock: Clock
    quote_id: UUID | None = None
    agent_run_id: UUID | None = None
    round_no: int | None = None
    emitter: EventEmitter = field(init=False, repr=False)
    _pending: list[_PendingCall] = field(default_factory=list, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def __post_init__(self) -> None:
        self.emitter = EventEmitter(self.clock)

    def bind(
        self,
        *,
        quote_id: UUID | None = None,
        agent_run_id: UUID | None = None,
        round_no: int | None = None,
    ) -> None:
        """Attach the scope to a quotation, a run or a round, and drain the buffer.

        Only the arguments given are changed, so binding a round does not clear
        the quotation. Binding a ``quote_id`` flushes every call made before it
        was known — which is why the caller should bind as soon as the quote row
        exists rather than when the pipeline returns.
        """
        if quote_id is not None:
            self.quote_id = quote_id
        if agent_run_id is not None:
            self.agent_run_id = agent_run_id
        if round_no is not None:
            self.round_no = round_no
        if self.quote_id is not None:
            self.flush()

    def record(
        self,
        call: ModelCall,
        *,
        stage: str | None = None,
        accepted: bool = True,
        at: datetime | None = None,
    ) -> None:
        """Trace one model call — immediately if possible, buffered if not."""
        at_virtual = at if at is not None else self.now()
        pending = _PendingCall(
            call=call,
            at_virtual=at_virtual,
            stage=stage,
            accepted=accepted,
            agent_run_id=self.agent_run_id,
            round_no=self.round_no,
        )
        with self._lock:
            self._pending.append(pending)
        if self.quote_id is not None:
            self.flush()

    def flush(self) -> None:
        """Write every buffered call. A no-op with nothing pending."""
        if self.quote_id is None:
            return
        with self._lock:
            pending, self._pending = self._pending, []
        for item in pending:
            self.emitter.model_call(
                self.session,
                quote_id=self.quote_id,
                call=item.call,
                agent_run_id=item.agent_run_id,
                round_no=item.round_no,
                stage=item.stage,
                accepted=item.accepted,
                at=item.at_virtual,
            )

    @property
    def pending(self) -> int:
        """Calls made but not yet attributable to a quotation."""
        with self._lock:
            return len(self._pending)

    def now(self) -> datetime:
        """Virtual time. Never wall time — AGENT_CONTRACT §I1 owns that."""
        return self.clock.now()


_CURRENT_SCOPE: ContextVar[TraceScope | None] = ContextVar("titrate_trace_scope", default=None)


def current_scope() -> TraceScope | None:
    """The scope in force on this task, or ``None``."""
    return _CURRENT_SCOPE.get()


@contextmanager
def trace_scope(
    session: Session,
    clock: Clock,
    *,
    quote_id: UUID | None = None,
    agent_run_id: UUID | None = None,
    round_no: int | None = None,
) -> Iterator[TraceScope]:
    """Open a scope, yield it, and refuse to leave a call untraced.

    On a clean exit, a scope still holding calls it could not attribute raises
    :class:`UntracedModelCallError`: the work finished, the money was spent, and
    nothing in the trace says so. On an exceptional exit the original exception
    wins — a failed pipeline has a better story to tell than its telemetry does.
    """
    scope = TraceScope(
        session=session,
        clock=clock,
        quote_id=quote_id,
        agent_run_id=agent_run_id,
        round_no=round_no,
    )
    token: Token[TraceScope | None] = _CURRENT_SCOPE.set(scope)
    try:
        yield scope
    finally:
        _CURRENT_SCOPE.reset(token)
    scope.flush()
    if scope.pending:
        raise UntracedModelCallError(
            f"{scope.pending} model call(s) were made in a scope that never learned "
            "which quotation they belonged to; bind the quote id as soon as the row exists"
        )


@runtime_checkable
class _OptionalEffortClient(Protocol):
    """Seam I2 with ``effort`` optional — what every client here actually is.

    ``run_corpus.OptionalEffortClient`` is the same narrowing for the same
    reason; the two are separate because ``scripts/`` is not importable from
    ``src/``.
    """

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]: ...

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult: ...


class TracingLLMClient:
    """Seam I2, wrapped so that no call can reach a provider untraced.

    Outermost of the client stack, above record/replay and above the budget
    ledger, so what it traces is what the caller actually received: a replayed
    call is traced with the ``ModelCall`` the fixture recorded, which is why a
    free replay run produces the same trace shape — and the same per-purpose
    cost attribution — as the paid run that recorded it.
    """

    __slots__ = ("_inner", "_scope", "_stage")

    def __init__(
        self,
        inner: LLMClient,
        *,
        scope: TraceScope | None = None,
        stage: str | None = None,
    ) -> None:
        # Narrowed to the optional-effort shape rather than seam I2's literal
        # one. Every client in this project already accepts ``effort=None``
        # (that is what ``resolve_model_and_effort`` is for, and what
        # ``CorpusClient`` types), but the frozen protocol says ``Effort``, so
        # forwarding an omitted effort verbatim needs this one cast. Substituting
        # a default here instead would change the request hash — see
        # :meth:`structured`.
        self._inner = cast("_OptionalEffortClient", inner)
        self._scope = scope
        self._stage = stage

    @property
    def inner(self) -> LLMClient:
        return cast("LLMClient", self._inner)

    def bind_scope(self, scope: TraceScope | None) -> None:
        """Point the client at the work now in flight.

        A composition root builds the client once — the matching cascade and the
        executor both hold it — and then processes quotations one at a time, so
        the scope has to be replaceable without rebuilding either. Single-flight
        only: where several quotations are genuinely concurrent, leave the scope
        unset and use :func:`trace_scope`, which is per-task rather than per-object.
        """
        self._scope = scope

    def _resolve(self) -> TraceScope:
        scope = self._scope if self._scope is not None else current_scope()
        if scope is None:
            raise UntracedModelCallError(
                "a model call was made with no trace scope in force; open one with "
                "telemetry.trace.trace_scope() or construct the client with scope=..."
            )
        return scope

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        """Seam I2's ``structured``, traced.

        ``effort`` defaults to ``None`` rather than seam I2's ``"low"``, and the
        difference is load-bearing rather than cosmetic: ``None`` means "whatever
        ``llm.effort.<purpose>`` says" (``resolve_model_and_effort``), and the
        resolved effort is part of the request hash. A decorator that helpfully
        substituted ``"low"`` for an omitted argument would change the hash of
        every call made through it and turn a free replay into a fixture miss.
        The same widening is already in ``CorpusClient`` for the same reason.
        """
        scope = self._resolve()
        result = await self._inner.structured(
            system=system, user=user, schema=schema, effort=effort, purpose=purpose
        )
        scope.record(result.call, stage=self._stage)
        return result

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        """Seam I2's ``text``, traced. See :meth:`structured` on ``effort``."""
        scope = self._resolve()
        result = await self._inner.text(system=system, user=user, effort=effort, purpose=purpose)
        scope.record(result.call, stage=self._stage)
        return result

    async def structured_with_raw(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[StructuredResult[Any], dict[str, Any]]:
        """Forwarded so the raw-capturing path is traced too.

        Recording clients reach for this one, and a capability that bypassed the
        decorator would be an untraced path in exactly the mode that spends
        money.
        """
        inner = self._require_raw()
        scope = self._resolve()
        result, raw = await inner.structured_with_raw(
            system=system, user=user, schema=schema, effort=effort, purpose=purpose
        )
        scope.record(result.call, stage=self._stage)
        return result, raw

    async def text_with_raw(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[TextResult, dict[str, Any]]:
        inner = self._require_raw()
        scope = self._resolve()
        result, raw = await inner.text_with_raw(
            system=system, user=user, effort=effort, purpose=purpose
        )
        scope.record(result.call, stage=self._stage)
        return result, raw

    def _require_raw(self) -> RawCapturingLLMClient:
        if not isinstance(self._inner, RawCapturingLLMClient):
            raise AttributeError(
                f"{type(self._inner).__name__} does not capture raw provider payloads"
            )
        return self._inner


# --------------------------------------------------------------------- reading


@dataclass(frozen=True, slots=True)
class TracedEvent:
    """One ``quote_event`` row, read.

    A plain frozen value rather than the ORM object: the trace pane, the metrics
    module and the audit test all read events long after the session that
    produced them is gone, and an expired ORM row would re-query or raise.
    """

    id: UUID
    quote_id: UUID
    agent_run_id: UUID | None
    round_no: int | None
    event_type: QuoteEventType
    payload: Mapping[str, Any]
    cost_usd: Decimal | None
    latency_ms: int | None
    model_id: str | None
    purpose: str | None
    created_at_real: datetime
    created_at_virtual: datetime

    @classmethod
    def of(cls, row: QuoteEvent) -> TracedEvent:
        return cls(
            id=row.id,
            quote_id=row.quote_id,
            agent_run_id=row.agent_run_id,
            round_no=row.round_no,
            event_type=QuoteEventType(row.event_type),
            payload=dict(row.payload),
            cost_usd=None if row.cost_usd is None else Decimal(str(row.cost_usd)),
            latency_ms=row.latency_ms,
            model_id=row.model_id,
            purpose=row.purpose,
            created_at_real=row.created_at_real,
            created_at_virtual=row.created_at_virtual,
        )


@dataclass(frozen=True, slots=True)
class RoundTrace:
    """Every event attributed to one round of the spec §4.4 loop."""

    round_no: int
    events: tuple[TracedEvent, ...]

    def of_type(self, event_type: QuoteEventType) -> tuple[TracedEvent, ...]:
        return tuple(event for event in self.events if event.event_type is event_type)

    @property
    def cost_usd(self) -> Decimal:
        return sum((event.cost_usd or Decimal("0") for event in self.events), Decimal("0"))


class TraceReader:
    """The ordered event stream for a quotation.

    Stateless and session-per-call, like the repositories. Every method takes an
    already-read sequence except :meth:`events`, so the trace pane reads once
    and slices many times rather than issuing a query per panel.
    """

    __slots__ = ()

    def events(self, session: Session, quote_id: UUID) -> tuple[TracedEvent, ...]:
        """The whole trace of one quotation, oldest first.

        Ordered by ``created_at_real``, then by primary key. The tiebreak is not
        decoration: ``clock_timestamp()`` advances within a transaction, but two
        rows inserted by one statement would otherwise come back in whatever
        order the plan produced, and a trace pane that reorders itself between
        two refreshes is a trace nobody trusts.
        """
        stmt = (
            select(QuoteEvent)
            .where(QuoteEvent.quote_id == quote_id)
            .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        )
        return tuple(TracedEvent.of(row) for row in session.execute(stmt).scalars())

    def of_type(
        self, events: Iterable[TracedEvent], event_type: QuoteEventType
    ) -> tuple[TracedEvent, ...]:
        return tuple(event for event in events if event.event_type is event_type)

    def model_calls(self, events: Iterable[TracedEvent]) -> tuple[TracedEvent, ...]:
        return self.of_type(events, QuoteEventType.MODEL_CALL)

    def cost_by_purpose(self, events: Iterable[TracedEvent]) -> dict[str, Decimal]:
        """Spec §10.2's cost-per-quote-by-purpose, for one quotation.

        Reads the columns, never the payload: the purpose tag on the row is what
        makes this a ``GROUP BY`` instead of a scan, and it is the reason spec
        §10.1 asks for the tag at all.
        """
        totals: dict[str, Decimal] = {}
        for event in self.model_calls(events):
            if event.purpose is None or event.cost_usd is None:
                continue
            totals[event.purpose] = totals.get(event.purpose, Decimal("0")) + event.cost_usd
        return dict(sorted(totals.items()))

    def total_cost(self, events: Iterable[TracedEvent]) -> Decimal:
        return sum(
            (event.cost_usd for event in self.model_calls(events) if event.cost_usd is not None),
            Decimal("0"),
        )

    def status_path(self, events: Iterable[TracedEvent]) -> tuple[str, ...]:
        """The quotation's status history, reconstructed from ``STATE_CHANGE`` rows.

        ``(RECEIVED, EXTRACTED, ASSESSED, ...)`` — the ``from`` of the first
        transition followed by every ``to``. If this does not end at the
        quotation's current status, either a status moved without an event or
        the trace is being read out of order; spec §3.4 forbids the first and
        the ordering above rules out the second.
        """
        path: list[str] = []
        for event in self.of_type(events, QuoteEventType.STATE_CHANGE):
            source = str(event.payload.get("from", ""))
            target = str(event.payload.get("to", ""))
            if not path:
                path.append(source)
            path.append(target)
        return tuple(path)

    def rounds(self, events: Sequence[TracedEvent]) -> tuple[RoundTrace, ...]:
        """Group the stream into rounds, oldest round first.

        ``round_no`` on the row is authoritative. Where it is NULL the round is
        *reconstructed* from the stream, because two payloads already carry the
        number: a ``DECISION`` carries the ``AgentState`` the policy read, and a
        ``MERGE`` carries the round of the reply it merged. Either one **opens**
        a round, and every event up to the next opener belongs to it — which
        puts a supplier's reply in the round it starts rather than in the one
        that chased for it.

        Rounds are numbered as ``agent_run.round_no`` numbers them, which is
        from zero: ``round_no`` counts *chases*, so the first look at a
        quotation happens in round 0 and the reply to its chase opens round 1.
        Events before the first decision — ingestion, extraction, the intake
        risk pass — belong to no round at all and are left out rather than
        assigned to round 0, which would be an invention.

        The reconstruction is a compatibility path, not the design. Rows written
        by the emitter in this module carry the column, and when every writer
        does the branches below become unreachable.
        """
        grouped: dict[int, list[TracedEvent]] = {}
        current: int | None = None
        for event in events:
            opened = _opens_round(event)
            if opened is not None:
                current = opened
            attributed = event.round_no if event.round_no is not None else current
            if attributed is None:
                continue
            grouped.setdefault(attributed, []).append(event)
        return tuple(
            RoundTrace(round_no=number, events=tuple(items))
            for number, items in sorted(grouped.items())
        )


def _opens_round(event: TracedEvent) -> int | None:
    """The round this event begins, or ``None`` if it begins none."""
    if event.round_no is not None and event.event_type in _ROUND_OPENERS:
        return event.round_no
    if event.event_type is QuoteEventType.DECISION:
        return _nested_round(event.payload.get("state"))
    if event.event_type is QuoteEventType.MERGE:
        return _nested_round(event.payload.get("reply"))
    return None


_ROUND_OPENERS = frozenset({QuoteEventType.DECISION, QuoteEventType.MERGE})


def _nested_round(value: Any) -> int | None:  # noqa: ANN401 - a JSONB subtree
    if isinstance(value, Mapping) and isinstance(value.get("round_no"), int):
        return int(value["round_no"])
    return None

"""The wake mechanism — spec §4.7, plan.md Prompt 30.

Without this module the agent loop has no heartbeat. `AgentExecutor.run_round`
runs *a* round; nothing decides that a round is owed. Two spec behaviours are
dead code until something does:

* **Silence is invisible.** A supplier who never answers produces no event, so
  nothing re-enters the loop and the quotation sits in ``AWAITING_SUPPLIER`` for
  ever.
* **The time budget can never expire.** Spec §4.3 rule 5 is evaluated inside
  ``select_action``, which only runs when a round runs. A deadline that passes
  while nobody is looking is not a deadline.

So: ``agent_run.next_wake_virtual`` is the alarm clock and :class:`Scheduler` is
the thing that answers it.

Three decisions in here are load-bearing and are stated before the code.

**Claim, then work.** ``tick`` locks the due rows with ``FOR UPDATE SKIP
LOCKED``, moves each one's ``next_wake_virtual`` forward, and **commits that
before any round runs or any message is enqueued**. The lock alone is not enough,
because :meth:`~titrate.orchestration.executor.AgentExecutor.run_round` commits
twice on its own (spec §4.4 step 3) and a commit drops the lock — a second worker
arriving mid-round would find the row unlocked and still due. The lock stops two
workers *claiming* the same wake; the committed claim stops a later worker
re-taking a wake that is already being served. ``SKIP LOCKED`` rather than plain
``FOR UPDATE`` because a worker that blocks on a peer's row is a worker doing
nothing while other runs are due.

**The claim is a lease, not a cancellation.** The new ``next_wake_virtual`` is
``now + agent.chase_interval_hours``, capped at the run's own deadline
(:func:`next_wake_after`). Clearing it instead would mean a round that crashed
mid-dispatch never woke again — the quotation would go silent because *we* did,
which is the failure this module exists to prevent. Capping at the deadline is
what makes spec §4.3 rule 5 fire *at* the deadline rather than up to one chase
interval late, or never, if the run would otherwise resolve first.

**Silence is the absence of a delivery, not a kind of delivery.** When a run
wakes on a quotation in ``AWAITING_SUPPLIER`` the scheduler asks the supplier
gateway for this round's reply. A :class:`~titrate.simulation.messages.Silence`
is *not* ingested, *not* counted against ``consecutive_no_progress`` and *not*
recorded as an answer: nothing arrived, the wake simply re-enters ``run_round``,
and the deadline is what eventually ends it. Conflating silence with a reply
that said nothing new would make the ``silent`` persona escalate as
``SUPPLIER_UNRESPONSIVE`` and hide the time budget entirely — two different
failures, and spec §5.2 gives them two different personas.

**What this module does not do.** ``CHASE``, ``ESCALATE`` and ``ABANDON`` are
still ``NotImplementedError`` inside the executor (plan.md Prompts 27-28), and
merging a reply into ``quote_line`` is Prompt 28-29's ``merge_reply`` /
``ingest_reply``. Both are named here as protocols — :class:`RoundRunner`,
:class:`ReplyIngestor` — and neither is implemented here. A scheduler that
quietly grew its own chase would be a second, competing implementation of the
half of spec §4.4 someone else is writing this week.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, Final, Protocol, TypeVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.enums import QuoteStatus
from titrate.domain.models import Quote
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS, QuoteRepository
from titrate.domain.schemas import ExtractedLine, QuoteDocument
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.executor import AgentExecutor, RoundOutcome
from titrate.simulation.messages import Message, ReplyOutcome, SupplierReply
from titrate.simulation.recording import ConversationSource

if TYPE_CHECKING:  # pragma: no cover - import only for the annotation
    from celery import Celery

__all__ = [
    "BEAT_ENTRY_NAME",
    "DEFAULT_TICK_SECONDS",
    "RUN_ROUND_TASK_NAME",
    "TICK_TASK_NAME",
    "ChaseSource",
    "ReplyIngestor",
    "RoundRunner",
    "Scheduler",
    "SchedulerNotConfiguredError",
    "SchedulerRuntime",
    "SimulatedSupplier",
    "SupplierGateway",
    "TickResult",
    "WakeOutcome",
    "build_celery_app",
    "current_runtime",
    "document_for",
    "install_runtime",
    "next_wake_after",
]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: How often beat asks for a sweep, in **real** seconds. Business time is virtual
#: (spec §6) and the two are unrelated: a demo fast-forwards five days without
#: this number changing, and a production deployment sweeps every minute however
#: long a chase interval is.
DEFAULT_TICK_SECONDS: Final = 60.0

TICK_TASK_NAME: Final = "titrate.scheduler.tick"
RUN_ROUND_TASK_NAME: Final = "titrate.scheduler.run_round"
BEAT_ENTRY_NAME: Final = "agent-run-sweep"


# --------------------------------------------------------------------- the seams


class RoundRunner(Protocol):
    """One round of spec §4.4. :class:`AgentExecutor` satisfies this today.

    Named as a protocol rather than typed as the executor so that the scheduler
    can be driven against a runner standing in for the branches Prompts 27-28
    still owe, without this module knowing that is happening.
    """

    def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome: ...


class ChaseSource(Protocol):
    """The text of the chase a given round sent, as the supplier received it.

    Seam I7 forbids handing the simulator the outstanding-field list, so the
    *prose* is the only channel by which the supplier learns what was asked
    (:func:`titrate.simulation.simulator.parse_request`). The scheduler therefore
    needs the chase back in order to ask for its answer. ``None`` means no chase
    was sent for that round, and nothing can be answered.

    plan.md Prompt 27's drafter is the production implementation.
    """

    def chase_for(self, session: Session, quote_id: UUID, round_no: int) -> str | None: ...


class ReplyIngestor(Protocol):
    """Merges a supplier reply into ``quote_line`` — plan.md Prompts 28-29.

    Deliberately not implemented here. Merge precedence, the ``MERGE`` event,
    ``consecutive_no_progress`` and re-evaluating risk after a reply are one
    decision each and they belong together in ``merge_reply`` /
    ``AgentExecutor.ingest_reply``.
    """

    def ingest_reply(
        self, session: Session, quote_id: UUID, reply: SupplierReply, *, received_at: datetime
    ) -> None: ...


class SupplierGateway(Protocol):
    """The inbox: what, if anything, the supplier said in answer to round ``round_no``.

    Returns the reply, a :class:`~titrate.simulation.messages.Silence`, or
    ``None`` when there is nothing to ask about. Only a real reply is ingested,
    and the gateway is the thing that ingests it — the scheduler owns the
    transaction boundary, not the merge.
    """

    def collect(
        self, session: Session, quote_id: UUID, *, round_no: int, now: datetime
    ) -> ReplyOutcome | None: ...


# ------------------------------------------------------------------- the results


@dataclass(frozen=True, slots=True)
class WakeOutcome:
    """One run, woken: what arrived (if anything) and what the round decided."""

    quote_id: UUID
    reply: ReplyOutcome | None
    round: RoundOutcome

    @property
    def replied(self) -> bool:
        """Whether an actual reply landed. A silence is not a reply."""
        return isinstance(self.reply, SupplierReply)


@dataclass(frozen=True, slots=True)
class TickResult:
    """One sweep. ``outcomes`` is empty when the rounds were enqueued elsewhere."""

    at_virtual: datetime
    claimed: tuple[UUID, ...]
    outcomes: tuple[WakeOutcome, ...]

    @property
    def woken(self) -> int:
        return len(self.claimed)

    @property
    def replies(self) -> int:
        return sum(1 for outcome in self.outcomes if outcome.replied)


# ------------------------------------------------------------------- the sweep


def next_wake_after(*, now: datetime, deadline: datetime, chase_interval_hours: int) -> datetime:
    """When a run that is still live should next be looked at.

    ``now + chase_interval``, **capped at the deadline when the deadline falls
    inside that interval**. The cap is what makes spec §4.3 rule 5 reachable at
    the moment it becomes true rather than at the next chase: without it a run
    whose budget expires two hours after a chase is not noticed for another
    forty-six, and a run that would resolve first is never noticed at all.

    Strictly greater than ``now`` in every case — a deadline already in the past
    is ignored rather than scheduled, because a wake at or before ``now`` is a
    run that is due the instant it is claimed, which is an infinite sweep.

    Public because plan.md Prompt 27's ``CHASE`` branch sets the same column and
    must not compute a different answer; see this wave's HANDOFF.
    """
    when = now + timedelta(hours=chase_interval_hours)
    if now < deadline < when:
        return deadline
    return when


class Scheduler:
    """Spec §4.7's sweep, plus the delivery of whatever the supplier said.

    Holds a :class:`~titrate.infra.clock.Clock` and reads it on every tick:
    ``next_wake_virtual`` is virtual time, so a demo fast-forwards five days by
    advancing the clock and calling :meth:`tick` again (see
    :mod:`titrate.orchestration.demo_driver`). Nothing here reads wall time.

    ``gateway`` is optional and ``None`` is the production shape: in a real
    deployment replies arrive as email and something else writes them down. With
    a gateway the wake also asks the simulator, which is how a persona scenario
    runs end to end for $0.00 against recorded conversations.
    """

    __slots__ = ("_batch_limit", "_clock", "_gateway", "_quotes", "_rounds", "_runs", "_settings")

    def __init__(
        self,
        *,
        clock: Clock,
        settings: Settings,
        rounds: RoundRunner | None = None,
        gateway: SupplierGateway | None = None,
        quotes: QuoteRepository | None = None,
        runs: AgentRunRepository | None = None,
        batch_limit: int | None = None,
    ) -> None:
        self._clock = clock
        self._settings = settings
        # Constructed from the same clock for the same reason the executor does
        # it: a repository on a different clock would stamp this round's status
        # events with a different virtual instant than its decision.
        self._rounds: RoundRunner = (
            rounds if rounds is not None else AgentExecutor(clock=clock, settings=settings)
        )
        self._gateway = gateway
        self._quotes = quotes if quotes is not None else QuoteRepository(clock)
        self._runs = runs if runs is not None else AgentRunRepository()
        self._batch_limit = batch_limit

    # -- claiming ---------------------------------------------------------

    def claim(
        self, session: Session, *, now: datetime | None = None, limit: int | None = None
    ) -> list[AgentRun]:
        """Lock the due runs, lease them forward, and return them. **No commit.**

        Two statements rather than one, and deliberately so.
        :meth:`~titrate.orchestration.agent_run_repository.AgentRunRepository.due`
        is the *definition* of due-ness (spec §4.7) and there must be exactly one
        of those, so it is called rather than re-expressed here with a
        ``with_for_update`` bolted on. The second statement acquires the row
        locks by id and nothing else.

        Which makes the re-check below mandatory rather than defensive.
        ``SKIP LOCKED`` skips rows a peer holds *right now*; a peer that has
        already committed leaves its row unlocked, so this worker takes the lock
        and reads the row's new state. ``populate_existing`` forces that reread
        into the identity map, and :func:`_is_due` then drops anything the peer
        has resolved or re-leased. Without it two workers a millisecond apart
        would both serve the same wake.
        """
        at = now if now is not None else self._clock.now()
        candidates = self._runs.due(
            session, now=at, limit=limit if limit is not None else self._batch_limit
        )
        if not candidates:
            return []

        order = {run.id: index for index, run in enumerate(candidates)}
        locked = session.execute(
            select(AgentRun)
            .where(AgentRun.id.in_(list(order)))
            .with_for_update(skip_locked=True)
            .execution_options(populate_existing=True)
        ).scalars()

        claimed = sorted((run for run in locked if _is_due(run, at)), key=lambda r: order[r.id])
        for run in claimed:
            self._runs.set_next_wake(
                session,
                run.quote_id,
                next_wake_after(
                    now=at,
                    deadline=run.deadline_virtual,
                    chase_interval_hours=self._settings.agent.chase_interval_hours,
                ),
            )
        return claimed

    def tick(
        self,
        session: Session,
        *,
        now: datetime | None = None,
        limit: int | None = None,
        dispatch: Callable[[UUID], None] | None = None,
    ) -> TickResult:
        """Sweep once: claim what is due, commit the claim, then run each round.

        ``dispatch`` is how a round leaves this process — the Celery task passes
        one that enqueues :data:`RUN_ROUND_TASK_NAME`. Omitted, the rounds run
        inline on this session, which is what the demo driver and the tests do
        and is why a five-day scenario finishes in milliseconds.
        """
        at = now if now is not None else self._clock.now()
        claimed = tuple(run.quote_id for run in self.claim(session, now=at, limit=limit))
        # The claim is durable before a single round runs or a single message is
        # published. Enqueueing first would let a worker start a round whose
        # claim a crash could still roll back, and then the wake is served twice.
        session.commit()

        if dispatch is not None:
            for quote_id in claimed:
                dispatch(quote_id)
            return TickResult(at_virtual=at, claimed=claimed, outcomes=())

        return TickResult(
            at_virtual=at,
            claimed=claimed,
            outcomes=tuple(self.wake(session, quote_id) for quote_id in claimed),
        )

    # -- one wake ---------------------------------------------------------

    def wake(self, session: Session, quote_id: UUID) -> WakeOutcome:
        """Deliver whatever the supplier said, then run the round.

        In that order, because the round's decision must be made against the
        state the reply produced. A reply that arrived and was not merged before
        ``select_action`` ran would make the agent chase for a field it already
        has, which is the one behaviour a supplier notices.
        """
        reply = self._collect(session, quote_id)
        return WakeOutcome(
            quote_id=quote_id, reply=reply, round=self._rounds.run_round(session, quote_id)
        )

    def _collect(self, session: Session, quote_id: UUID) -> ReplyOutcome | None:
        """Ask the gateway for this round's answer. ``None`` when there is none.

        Guarded on ``AWAITING_SUPPLIER`` rather than on "has a run": a quotation
        we have not written to has nothing to answer, and asking anyway would
        invent a reply to a chase that was never sent.
        """
        if self._gateway is None:
            return None
        quote = self._quotes.get(session, quote_id)
        if quote is None or quote.status is not QuoteStatus.AWAITING_SUPPLIER:
            return None
        run = self._runs.get(session, quote_id)
        if run is None or run.round_no < 1:
            return None

        outcome = self._gateway.collect(
            session, quote_id, round_no=run.round_no, now=self._clock.now()
        )
        if isinstance(outcome, SupplierReply):
            # A received reply is a fact independent of what we decide about it.
            # Committing here means a round that then crashes still leaves the
            # supplier's answer on the record rather than making them send it
            # again.
            session.commit()
        return outcome


def _is_due(run: AgentRun, at: datetime) -> bool:
    """Spec §4.7's predicate, re-asserted against the row this worker locked."""
    return (
        run.state == AgentRunState.ACTIVE.value
        and run.next_wake_virtual is not None
        and run.next_wake_virtual <= at
    )


# ------------------------------------------------------- the simulated supplier


def document_for(session: Session, quote_id: UUID) -> QuoteDocument:
    """Rebuild the supplier's document from the persisted lines.

    The simulator is handed the quote *the supplier sent*, because it restates
    values that document already carries and invents only the ones it does not
    (:func:`titrate.simulation.simulator._invent`). Rebuilt from
    ``EXTRACTED_LINE_COLUMNS`` rather than a hand-written field list, so a field
    added to seam I3 reaches the simulator without an edit here.
    """
    row = session.execute(select(Quote).where(Quote.id == quote_id).limit(1)).scalar_one_or_none()
    if row is None:
        return QuoteDocument()
    lines = sorted(row.lines, key=lambda line: line.line_no)
    return QuoteDocument(
        currency=next((line.currency for line in lines if line.currency), None),
        lines=[
            ExtractedLine(
                line_no=line.line_no,
                **{name: getattr(line, name) for name in sorted(EXTRACTED_LINE_COLUMNS)},
            )
            for line in lines
        ],
    )


class SimulatedSupplier:
    """A :class:`SupplierGateway` backed by seam I7 — spec §5.1.

    Reads ``persona`` and ``persona_seed`` off the ``supplier`` row, so a whole
    scenario is reproducible from the seeded database alone. The ``source`` is
    whichever of the live simulator, the recorder or the replayer
    :func:`~titrate.simulation.recording.build_conversation_source` chose; in
    ``replay`` mode it dispatches nothing and the scenario costs $0.00.

    ``history`` defaults to empty. Reconstructing the thread needs the merge
    layer's record of what was said (plan.md Prompt 29) and the replayer ignores
    it outright, so the parameter is here — explicit and unpassed — rather than
    silently absent. See this wave's HANDOFF.
    """

    __slots__ = ("_chases", "_documents", "_history", "_ingest", "_source")

    def __init__(
        self,
        source: ConversationSource,
        *,
        chases: ChaseSource,
        ingest: ReplyIngestor,
        documents: Callable[[Session, UUID], QuoteDocument] = document_for,
        history: Callable[[Session, UUID, int], Sequence[Message]] | None = None,
    ) -> None:
        self._source = source
        self._chases = chases
        self._ingest = ingest
        self._documents = documents
        self._history = history

    def collect(
        self, session: Session, quote_id: UUID, *, round_no: int, now: datetime
    ) -> ReplyOutcome | None:
        chase = self._chases.chase_for(session, quote_id, round_no)
        if chase is None:
            return None

        quote = session.get(Quote, quote_id)
        if quote is None:  # pragma: no cover - the caller already read it
            return None

        outcome = _run_sync(
            self._source.reply(
                persona=quote.supplier.persona,
                seed=quote.supplier.persona_seed,
                original_quote=self._documents(session, quote_id),
                chase_message=chase,
                round_no=round_no,
                history=() if self._history is None else self._history(session, quote_id, round_no),
            )
        )
        if isinstance(outcome, SupplierReply):
            self._ingest.ingest_reply(session, quote_id, outcome, received_at=now)
        return outcome


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Await ``coro`` from synchronous code, loop or no loop.

    The scheduler is synchronous because Celery tasks are, but seam I7 is
    ``async``. ``asyncio.run`` alone would explode when a caller already has a
    loop running — an async test, or a future FastAPI-hosted demo — so a running
    loop gets its own thread instead. The coroutine touches no session; only the
    reply comes back across.
    """
    import asyncio  # noqa: PLC0415 - only this helper needs it

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()


# ------------------------------------------------------------------ celery


class SchedulerNotConfiguredError(RuntimeError):
    """A task ran in a process where nobody installed a runtime."""

    def __init__(self) -> None:
        super().__init__(
            "no scheduler runtime is installed in this process: call "
            "titrate.orchestration.scheduler.install_runtime(...) from the worker's "
            "startup hook before the first task runs"
        )


@dataclass(frozen=True, slots=True)
class SchedulerRuntime:
    """What a worker process needs in order to serve a wake.

    A Celery task body gets no arguments but its own, so the session factory and
    the scheduler have to be reachable from module scope. This is the one place
    in the project with process-global wiring, it is installed explicitly by a
    composition root rather than assembled on first use, and nothing outside a
    task body reads it — :class:`Scheduler` itself is constructed with everything
    it needs.
    """

    scheduler: Scheduler
    session_factory: Callable[[], Session]


_runtime: SchedulerRuntime | None = None


def install_runtime(runtime: SchedulerRuntime | None) -> None:
    """Install (or, with ``None``, clear) this process's scheduler wiring."""
    global _runtime
    _runtime = runtime


def current_runtime() -> SchedulerRuntime:
    if _runtime is None:
        raise SchedulerNotConfiguredError
    return _runtime


def build_celery_app(settings: Settings, *, tick_seconds: float = DEFAULT_TICK_SECONDS) -> Celery:
    """The Celery app and its beat schedule, configured from settings.

    Broker and result backend are both ``redis.url``: there is one Redis in
    ``docker-compose.yml`` and pointing them at two config keys would invite a
    deployment where results go somewhere nobody reads.

    ``task_acks_late`` with ``prefetch_multiplier=1`` is the pairing that matters
    for this workload. A round is not idempotent — it writes offers and moves a
    status — so a message must be acknowledged only after the round finishes, and
    a worker must not sit on a queue of wakes it has claimed nothing for.
    """
    from celery import Celery  # noqa: PLC0415 - keeps the import off the replay path

    app = Celery("titrate", broker=settings.redis.url, backend=settings.redis.url)
    app.conf.update(
        task_serializer="json",
        result_serializer="json",
        accept_content=["json"],
        timezone="UTC",
        enable_utc=True,
        task_acks_late=True,
        worker_prefetch_multiplier=1,
        beat_schedule={
            BEAT_ENTRY_NAME: {"task": TICK_TASK_NAME, "schedule": tick_seconds},
        },
    )

    @app.task(name=TICK_TASK_NAME)
    def tick_task() -> list[str]:
        """Spec §4.7's sweep. Claims, commits, then enqueues one round each.

        The messages are published **after** the session closes, so a claim that
        the database has not accepted can never have a worker already acting on
        it. Losing a message is a wake served one interval late; publishing one
        against an uncommitted claim is a wake served twice.
        """
        runtime = current_runtime()
        pending: list[UUID] = []
        with runtime.session_factory() as session:
            runtime.scheduler.tick(session, dispatch=pending.append)
        for quote_id in pending:
            app.send_task(RUN_ROUND_TASK_NAME, args=[str(quote_id)])
        return [str(quote_id) for quote_id in pending]

    @app.task(name=RUN_ROUND_TASK_NAME)
    def run_round_task(quote_id: str) -> str:
        runtime = current_runtime()
        with runtime.session_factory() as session:
            outcome = runtime.scheduler.wake(session, UUID(quote_id))
        return outcome.round.action_name

    return app


def __getattr__(name: str) -> Any:  # noqa: ANN401 - PEP 562 module attribute hook
    """Build ``celery_app`` on first access, so ``import`` alone needs no config.

    ``celery -A titrate.orchestration.scheduler:celery_app`` works, and importing
    this module in a test — or in a process with no ``DATABASE__URL`` — does not
    read settings, open a broker connection or require Redis to exist.
    """
    if name == "celery_app":
        from titrate.infra.config import get_settings  # noqa: PLC0415

        return build_celery_app(get_settings())
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

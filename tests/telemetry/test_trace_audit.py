"""The audit — plan.md Prompt 35 item 5, principle P4.

**This is the test that makes "no untraced state change" verifiable rather than
claimed**, and the difference between the two is where its assertions get their
ground truth. Every one of them is checked against something *outside* the
trace:

* model calls are counted at the client boundary by a counter wrapped **inside**
  the tracing decorator, so "every model call has a MODEL_CALL event" compares
  two independent observations of the same provider round trips rather than
  comparing the trace to itself;
* status transitions are checked by walking the ``STATE_CHANGE`` chain and
  requiring it to be *connected* and to end at the status the ``quote`` row
  actually holds — a transition that skipped its event breaks the chain or
  leaves the endpoint short, and nothing else can produce either symptom;
* rounds are checked against ``agent_run.round_no``, which the executor
  maintains and the trace does not.

Two quotations are audited, chosen from ``eval/baselines/end_to_end.json``
because between them they walk every path a trace can take:

* ``train/quote_000.pdf`` — 2 rounds, one chase, ends ``ACCEPTED``. Extraction,
  a draft, a supplier reply, a merge, an accept.
* ``train/quote_003.txt`` — 4 rounds, three chases, the ``silent`` persona, ends
  ``IN_REVIEW`` with ``round_budget_exhausted``. Three drafts, no replies at
  all, an escalation.

**It costs $0.00.** The client is built ``mode="replay"`` with no recorder
behind it, so a fixture miss raises rather than bills, and the supplier is the
free seeded-RNG simulator.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, cast
from uuid import UUID

import pytest
from pydantic import ValidationError
from sqlalchemy import Engine, Table
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain.agent_run_model import AgentRun
from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEventType
from titrate.domain.models import Quote
from titrate.domain.seed import seed_all
from titrate.domain.task_models import ApprovalTask, ReviewTask
from titrate.infra.clock import VirtualClock
from titrate.infra.config import Settings, load_settings
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.factory import build_llm_client
from titrate.orchestration.pipeline import (
    build_demo_driver,
    build_executor,
    build_matching_cascade,
    build_scheduler,
    process_quote,
)
from titrate.telemetry.events import PAYLOAD_SCHEMAS
from titrate.telemetry.trace import TracedEvent, TraceReader, TraceScope, TracingLLMClient

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"

#: The two quotations audited, and what ``eval/baselines/end_to_end.json`` says
#: each of them does. Named rather than discovered so a change in either one's
#: behaviour fails here loudly instead of quietly auditing something easier.
ACCEPTED_QUOTE = "train/quote_000.pdf"
ESCALATED_QUOTE = "train/quote_003.txt"

#: Decisions taken, which is what ``eval/baselines/end_to_end.json`` calls
#: ``rounds``. **Not** ``agent_run.round_no``: that column counts *chases* and is
#: therefore one less, because the first look at a quotation is a round nobody
#: was chased for. The trace numbers rounds the way the run does — from zero —
#: so a two-decision quotation has rounds 0 and 1.
EXPECTED_DECISIONS = {ACCEPTED_QUOTE: 2, ESCALATED_QUOTE: 4}


class CountingLLMClient:
    """Ground truth for "how many model calls actually happened".

    Wrapped *inside* the tracing decorator, so it sees exactly the calls the
    tracer saw and records them independently. Asserting the trace against this
    is the whole audit: a tracer that dropped a call would still produce a
    self-consistent trace, and only a second observer can tell the difference.
    """

    def __init__(self, inner: Any) -> None:  # noqa: ANN401 - any seam I2 client
        self._inner = inner
        self.calls: list[ModelCall] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        result: StructuredResult[Any] = await self._inner.structured(
            system=system, user=user, schema=schema, effort=effort, purpose=purpose
        )
        self.calls.append(result.call)
        return result

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult:
        result: TextResult = await self._inner.text(
            system=system, user=user, effort=effort, purpose=purpose
        )
        self.calls.append(result.call)
        return result


@dataclass(frozen=True)
class AuditedQuote:
    """One quotation, run to a standstill, with its trace and its ground truth."""

    path: str
    quote_id: UUID
    status: str
    #: ``agent_run.round_no`` — chases, not decisions. The independent ground
    #: truth the trace's round numbering is checked against.
    chases: int
    events: tuple[TracedEvent, ...]
    calls_made: tuple[ModelCall, ...]

    def of_type(self, event_type: QuoteEventType) -> tuple[TracedEvent, ...]:
        return tuple(event for event in self.events if event.event_type is event_type)


@pytest.fixture(scope="module")
def settings() -> Settings:
    loaded = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    assert loaded.llm.mode == "replay", "the audit must never reach a provider"
    return loaded


@pytest.fixture(scope="module")
def prepared_schema(db_engine: Engine) -> None:
    """A ``checkfirst`` no-op against a migrated database, kept for an older one.

    ``approval_task`` and ``review_task`` are migration 0007's and
    ``quote_event``'s six trace columns are 0008's, so nothing here creates
    anything on a database at head. It stays because the ``checkfirst`` is what
    lets this module run against a checkout that predates either. Committed
    before any test transaction opens: DDL issued *inside* one is what hung
    Wave 6's suite for 2h20m (``tests/fixtures_db`` module docstring).
    """
    with db_engine.begin() as connection:
        for model in (ApprovalTask, ReviewTask):
            cast("Table", model.__table__).create(bind=connection, checkfirst=True)


async def _run_traced(session: Session, path: str, *, settings: Settings) -> AuditedQuote:
    """Process one quotation and drive it to a standstill, tracing every call.

    The composition is ``orchestration/pipeline.py``'s own — ``process_quote``,
    ``build_executor``, ``build_scheduler``, ``build_demo_driver`` — so what is
    audited is the pipeline the project ships. The only thing this function adds
    is the two wrappers around the client and the trace scope they write into,
    which is precisely the wiring the ``HANDOFF`` asks the composition root to
    adopt.

    One quotation at a time, driven to a standstill before the next begins, so
    the scheduler's sweep can never claim another quotation's run while this
    scope is bound — the attribution has to be unambiguous for the audit to mean
    anything.
    """
    clock = VirtualClock(VIRTUAL_EPOCH)
    counting = CountingLLMClient(build_llm_client(settings))
    traced = TracingLLMClient(cast(LLMClient, counting))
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
    # As early as the quote id is available to this caller. Everything extraction
    # spent before this line was buffered, not lost; the handoff asks for the
    # bind to move inside ``ingest_and_extract``, next to the row's creation.
    scope.bind(quote_id=processed.quote_id)

    scheduler = build_scheduler(clock=clock, settings=settings, executor=executor)
    build_demo_driver(scheduler, clock=clock, quote_ids=[processed.quote_id]).run(session)
    scope.flush()
    assert scope.pending == 0

    session.flush()
    quote = session.get(Quote, processed.quote_id)
    assert quote is not None
    run = session.query(AgentRun).filter(AgentRun.quote_id == processed.quote_id).one_or_none()
    assert run is not None
    return AuditedQuote(
        path=path,
        quote_id=processed.quote_id,
        status=quote.status.value,
        chases=run.round_no,
        events=TraceReader().events(session, processed.quote_id),
        calls_made=tuple(counting.calls),
    )


@pytest.fixture(scope="module")
def audited(
    db_engine: Engine, settings: Settings, prepared_schema: None
) -> Iterator[dict[str, AuditedQuote]]:
    """Both quotations, run once, on one transaction that is rolled back.

    Module-scoped because the run is the expensive part — seeding the catalogue,
    warming the embedding index, replaying two extractions and four drafts — and
    every assertion below reads the same two traces.
    """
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
        results = {
            path: asyncio.run(_run_traced(session, path, settings=settings))
            for path in (ACCEPTED_QUOTE, ESCALATED_QUOTE)
        }
        yield results
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture(params=[ACCEPTED_QUOTE, ESCALATED_QUOTE])
def quote(request: pytest.FixtureRequest, audited: dict[str, AuditedQuote]) -> AuditedQuote:
    return audited[cast(str, request.param)]


# --------------------------------------------------------------- the audit


def test_the_run_is_the_multi_round_one_the_audit_needs(quote: AuditedQuote) -> None:
    """A single-round quotation would satisfy most of the assertions vacuously.

    The two numberings are asserted against each other here, once, so that every
    later assertion can use one of them without re-explaining the difference:
    decisions are what the baseline calls rounds, and ``agent_run.round_no``
    counts the chases, which is exactly one fewer.
    """
    decisions = quote.of_type(QuoteEventType.DECISION)
    assert len(decisions) == EXPECTED_DECISIONS[quote.path] >= 2
    assert quote.chases == len(decisions) - 1


def test_every_status_transition_has_a_state_change_event(
    quote: AuditedQuote, audited: dict[str, AuditedQuote]
) -> None:
    """The chain, not the count.

    ``quote._status`` has exactly one writer in the codebase —
    ``QuoteRepository.transition`` — and it writes the event in the same flush.
    So a missing ``STATE_CHANGE`` cannot hide: the surviving rows would either
    stop short of the status the row actually holds, or their ``from``/``to``
    would fail to join up. Both are asserted.
    """
    path = TraceReader().status_path(quote.events)
    assert path[0] == QuoteStatus.RECEIVED.value, "the trace must start where every quote does"
    assert path[-1] == quote.status, (
        f"{quote.path}: the trace ends at {path[-1]} but the quote row holds {quote.status}; "
        "a status moved without an event"
    )
    changes = quote.of_type(QuoteEventType.STATE_CHANGE)
    for earlier, later in zip(changes, changes[1:], strict=False):
        assert earlier.payload["to"] == later.payload["from"], (
            "the status chain is broken between "
            f"{earlier.payload['to']} and {later.payload['from']}"
        )
    assert len(changes) == len(path) - 1


def test_every_model_call_has_an_event_with_a_non_null_cost_and_purpose(
    quote: AuditedQuote,
) -> None:
    """Counted at the client boundary, matched against the trace one for one."""
    traced = quote.of_type(QuoteEventType.MODEL_CALL)
    assert len(traced) == len(quote.calls_made) > 0, (
        f"{quote.path}: {len(quote.calls_made)} model call(s) were made and "
        f"{len(traced)} were traced"
    )
    for event, call in zip(traced, quote.calls_made, strict=True):
        assert event.purpose == call.purpose
        assert event.model_id == call.model_id
        assert event.cost_usd is not None
        assert event.cost_usd == call.cost_usd
        assert event.latency_ms is not None


def test_the_purpose_tag_makes_per_stage_cost_attribution_possible(
    quote: AuditedQuote,
) -> None:
    """Spec §10.1's last sentence, and §10.2's cost-per-quote-by-purpose."""
    reader = TraceReader()
    by_purpose = reader.cost_by_purpose(quote.events)
    assert "extraction" in by_purpose
    assert set(by_purpose) <= {
        "extraction",
        "extraction_repair",
        "adjudication",
        "consensus",
        "drafting",
        "simulation",
        "generation",
    }
    assert sum(by_purpose.values()) == reader.total_cost(quote.events)
    assert reader.total_cost(quote.events) == sum(
        (call.cost_usd for call in quote.calls_made), Decimal("0")
    )


def test_every_round_has_exactly_one_decision_and_one_action(quote: AuditedQuote) -> None:
    """One decision, one execution of it. Spec §4.4."""
    rounds = TraceReader().rounds(quote.events)
    # From zero, and contiguous: a gap would mean a round decided nothing, and a
    # round beyond the last chase would mean the trace invented one.
    assert [item.round_no for item in rounds] == list(range(EXPECTED_DECISIONS[quote.path]))
    for item in rounds:
        assert len(item.of_type(QuoteEventType.DECISION)) == 1, (
            f"round {item.round_no} has "
            f"{len(item.of_type(QuoteEventType.DECISION))} DECISION events"
        )
        assert len(item.of_type(QuoteEventType.ACTION)) == 1, (
            f"round {item.round_no} has {len(item.of_type(QuoteEventType.ACTION))} ACTION events"
        )


def test_the_stream_ordered_by_real_time_reconstructs_the_history(
    quote: AuditedQuote,
) -> None:
    """Reading the rows in ``created_at_real`` order replays what happened.

    Four properties, and together they are what "reconstructs the full history"
    means for a loop like this one: time never runs backwards, each round is
    decided before it acts, the rounds arrive in order, and the virtual timeline
    is monotonic within the simulated window rather than merely present.
    """
    reader = TraceReader()
    reals = [event.created_at_real for event in quote.events]
    assert reals == sorted(reals)

    for item in reader.rounds(quote.events):
        decision = item.of_type(QuoteEventType.DECISION)[0]
        action = item.of_type(QuoteEventType.ACTION)[0]
        assert decision.created_at_real < action.created_at_real
        assert decision.created_at_virtual <= action.created_at_virtual

    decisions = quote.of_type(QuoteEventType.DECISION)
    virtuals = [event.created_at_virtual for event in decisions]
    assert virtuals == sorted(virtuals)
    assert virtuals[0] == VIRTUAL_EPOCH


def test_both_timestamps_are_populated_on_every_event(quote: AuditedQuote) -> None:
    """Seam I8's one unconditional rule."""
    for event in quote.events:
        assert event.created_at_real is not None
        assert event.created_at_virtual is not None
        assert event.created_at_real.tzinfo is not None
        assert event.created_at_virtual.tzinfo is not None
        # Real time debugs the system, virtual time reconstructs the business
        # timeline (spec §10.1). They are different clocks, and an event stamped
        # with wall time in the virtual column would land years from the epoch.
        assert VIRTUAL_EPOCH <= event.created_at_virtual <= VIRTUAL_EPOCH + timedelta(days=30)
        assert event.created_at_real > datetime(2026, 1, 1, tzinfo=event.created_at_real.tzinfo)


def test_every_payload_validates_against_its_schema(quote: AuditedQuote) -> None:
    """Every row a real run wrote, read back through the declared schema.

    This is the assertion that keeps the emitter honest about the writers it has
    not absorbed yet: ``DECISION``, ``ACTION``, ``ESCALATION`` and ``MERGE`` are
    still written by ``AgentExecutor``'s private ``_persist_*`` methods, and if
    those payloads had drifted from the schemas in ``telemetry/events.py`` the
    metrics layer would be reading a shape nobody declared.
    """
    for event in quote.events:
        schema = PAYLOAD_SCHEMAS[event.event_type]
        try:
            schema.model_validate(event.payload)
        except ValidationError as error:  # pragma: no cover - the failure message is the point
            pytest.fail(
                f"{quote.path}: {event.event_type.value} payload does not validate\n{error}"
            )


def test_the_trace_covers_the_whole_loop_not_just_its_ends(
    audited: dict[str, AuditedQuote],
) -> None:
    """Between them the two quotations exercise every event type that has a writer.

    ``RISK_EVAL`` and ``CORRECTION`` are deliberately absent and named here
    rather than passed over: the risk pass writes its findings into the
    ``ASSESSED`` transition's payload and the reviewer's correction is Prompt 33's
    UI, so neither has a caller for the emitter yet. Both are in this wave's
    ``HANDOFF``, and this assertion is what will fail the day one of them lands
    without its event.
    """
    seen = {event.event_type for quote in audited.values() for event in quote.events}
    assert {
        QuoteEventType.STATE_CHANGE,
        QuoteEventType.DECISION,
        QuoteEventType.ACTION,
        QuoteEventType.MODEL_CALL,
        QuoteEventType.MERGE,
        QuoteEventType.ESCALATION,
    } <= seen
    assert QuoteEventType.RISK_EVAL not in seen, "RISK_EVAL now has a writer; drop this line"
    assert QuoteEventType.CORRECTION not in seen, "CORRECTION now has a writer; drop this line"


def test_the_accepted_quote_and_the_escalated_one_end_where_the_baseline_says(
    audited: dict[str, AuditedQuote],
) -> None:
    """The audit is only meaningful over a run that did the expected work."""
    assert audited[ACCEPTED_QUOTE].status == QuoteStatus.ACCEPTED.value
    assert audited[ESCALATED_QUOTE].status == QuoteStatus.IN_REVIEW.value
    escalations = audited[ESCALATED_QUOTE].of_type(QuoteEventType.ESCALATION)
    assert [event.payload["reason"] for event in escalations] == ["round_budget_exhausted"]


def test_the_audit_run_spent_nothing(audited: dict[str, AuditedQuote]) -> None:
    """Replay only. The costs in the trace are the recorded ones, not new ones.

    Asserted from the client's own mode rather than from the ledger: the ledger
    is a file shared with every other process on this machine, and a test that
    read it would be asserting about them too.
    """
    client = build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"}))
    assert "Replay" in type(client).__name__ or "Replay" in repr(client)
    assert all(quote.calls_made for quote in audited.values())


def _cost_table(quotes: Sequence[AuditedQuote]) -> dict[str, dict[str, Decimal]]:
    reader = TraceReader()
    return {quote.path: reader.cost_by_purpose(quote.events) for quote in quotes}


def test_cost_per_quote_by_purpose_is_computable_from_the_trace_alone(
    audited: dict[str, AuditedQuote],
) -> None:
    """Spec §10.2's row, built from ``quote_event`` and nothing else.

    The metrics module in this same wave computes it exactly this way, so the
    assertion is that the trace is sufficient — no join against the ledger, the
    approval task or the extraction fixtures.
    """
    table = _cost_table(list(audited.values()))
    assert set(table) == {ACCEPTED_QUOTE, ESCALATED_QUOTE}
    for path, by_purpose in table.items():
        assert by_purpose, f"{path} has no attributed cost at all"
        assert all(cost >= 0 for cost in by_purpose.values())
    # The silent persona is chased three times and never answers, so it buys
    # three drafts against the accepted quotation's one. Cost attribution that
    # could not tell those apart would be useless for spec §10.2.
    assert table[ESCALATED_QUOTE].get("drafting", Decimal("0")) > table[ACCEPTED_QUOTE].get(
        "drafting", Decimal("0")
    )


def test_the_history_reads_as_the_story_it_was(audited: dict[str, AuditedQuote]) -> None:
    """The accepted quotation's trace, read in order, is its narrative.

    Stated as the shape of the story rather than as a golden sequence: intake
    happens before any round is decided, the supplier's reply opens the round it
    is answered in, and the last thing that happened is the acceptance. A golden
    list would fail on the first extra event anyone adds; these four properties
    fail only if the order stops making sense.
    """
    quote = audited[ACCEPTED_QUOTE]
    reader = TraceReader()
    types = [event.event_type for event in quote.events]
    first_decision = types.index(QuoteEventType.DECISION)

    # Intake: the quotation was read and assessed before anything was decided.
    assert types[:first_decision] == [QuoteEventType.STATE_CHANGE, QuoteEventType.STATE_CHANGE]
    assert reader.status_path(quote.events)[:3] == ("RECEIVED", "EXTRACTED", "ASSESSED")

    # The reply opens round 1 and is merged before round 1 is decided.
    merge = quote.of_type(QuoteEventType.MERGE)[0]
    decision_one = quote.of_type(QuoteEventType.DECISION)[1]
    assert merge.created_at_real < decision_one.created_at_real
    assert merge.created_at_virtual > quote.of_type(QuoteEventType.DECISION)[0].created_at_virtual

    # The chase in between said, in the trace, that it sent nothing.
    chase = quote.of_type(QuoteEventType.ACTION)[0]
    assert chase.payload["action"] == "CHASE"
    assert chase.payload["detail"]["sent"] is False

    # And the end of the story is the acceptance itself.
    last_action = quote.of_type(QuoteEventType.ACTION)[-1]
    assert last_action.payload["action"] == "ACCEPT"
    assert last_action.payload["quote_status"] == QuoteStatus.ACCEPTED.value


def test_intake_extraction_is_attributed_to_round_zero(
    audited: dict[str, AuditedQuote],
) -> None:
    """A known limit of the reconstruction, asserted so it cannot go unnoticed.

    Extraction runs before the quotation has an id, so its ``MODEL_CALL`` is
    buffered and written when :meth:`TraceScope.bind` fires — which, with the
    scope bound by the caller rather than inside ``ingest_and_extract``, is
    after round 0 has already been decided. The row therefore carries a NULL
    ``round_no`` and the reader attributes it by position, to round 0.

    Round 0 is the round the extraction was *for*, so the answer is right; it is
    right by position rather than by construction, and the fix is the
    ``HANDOFF`` that binds the scope next to the quote row's creation and has
    the executor stamp ``round_no`` on the rows it writes. Asserted rather than
    left as a footnote, so it fails loudly when that lands.
    """
    quote = audited[ACCEPTED_QUOTE]
    extraction = [
        event for event in quote.of_type(QuoteEventType.MODEL_CALL) if event.purpose == "extraction"
    ]
    assert len(extraction) == 1
    assert extraction[0].round_no is None
    rounds = {
        item.round_no: {event.id for event in item.events}
        for item in TraceReader().rounds(quote.events)
    }
    assert extraction[0].id in rounds[0]

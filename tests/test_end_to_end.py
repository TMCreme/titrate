"""plan.md Prompt 31 — the whole system, run as one thing, twice.

The four assertions the prompt asks for, plus one test per contract mismatch the
integration surfaced. It drives ``scripts/run_corpus.py``'s own entry points
rather than reimplementing them: a test that assembled its own pipeline would
prove that *a* pipeline settles, not that the one we ship does.

**Everything here is free and offline.** Extraction and adjudication replay
committed fixtures; drafting replays ``fixtures/llm/drafting/``, which holds all
61 chases the whole 90-quote train split produces; the supplier is
``SupplierSimulator(llm=None)``, whose structural decisions are seeded RNG and
whose wording needs no model. The client is built ``replay_only=True``, so a
fixture miss raises and the suite cannot bill.

Two scopes are exercised, deliberately. The ``corpus`` fixture runs the
20-quote sample plan.md Prompt 31 names, twice, for the settling and
reproducibility assertions. The ``whole_split`` fixture runs all 90, because
that is what ``eval/baselines/end_to_end.json`` now describes — the paid run
covered the corpus rather than a prefix of it.

**The third assertion is answered, not weakened.** The prompt asks for at least
one quotation in each of ``ACCEPTED``, ``IN_REVIEW`` and ``ABANDONED``, and says
to say so rather than weaken the assertion if one is unreachable. One is:
``ABANDONED`` cannot be produced by an autonomous run, on this corpus or any
other. Spec §4.3's seven rules return ``Accept``, ``Chase`` or ``Escalate`` and
nothing else, so no wake can abandon a quotation however long it runs. The path
exists and it belongs to a person: ``AgentExecutor.abandon()``. There are
therefore two tests — one asserting the two outcomes the loop *can* reach and
that ``ABANDONED`` is not among them, one driving abandonment end to end through
the entry point that owns it — and neither pretends the corpus produced it.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from sqlalchemy import Engine, Table, select
from sqlalchemy.orm import Session

from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.enums import TERMINAL_STATUSES, QuoteStatus
from titrate.domain.models import Quote
from titrate.domain.task_models import ApprovalTask, ReviewTask
from titrate.infra.clock import VirtualClock
from titrate.infra.config import Settings, load_settings
from titrate.infra.llm.base import LLMClient
from titrate.orchestration.pipeline import build_executor

REPO_ROOT = Path(__file__).resolve().parent.parent
BASELINE_PATH = REPO_ROOT / "eval" / "baselines" / "end_to_end.json"

#: The sample size plan.md Prompt 31 names. Also the size of the committed
#: drafting fixture set: these 20 quotations produce 18 chases and every one of
#: them is on disk.
SAMPLE = 20

#: The whole train split — what ``eval/baselines/end_to_end.json`` describes.
#: All 61 of its drafts are committed under ``fixtures/llm/drafting/``, so
#: running it in the suite replays and costs nothing.
WHOLE_SPLIT = 90


def _load_run_corpus() -> ModuleType:
    """Import ``scripts/run_corpus.py``. ``scripts/`` is deliberately not a package.

    ``eval/`` has an ``__init__.py`` and ``scripts/`` does not — the scripts are
    entry points, not a library — so the module is loaded by path. The
    alternative is duplicating the corpus runner here, and then the test would
    be proving something about a second implementation.
    """
    spec = importlib.util.spec_from_file_location(
        "titrate_run_corpus", REPO_ROOT / "scripts" / "run_corpus.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: ``@dataclass(slots=True)`` re-creates the class and
    # looks its module up in ``sys.modules`` while doing so.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runner = _load_run_corpus()


class Sink:
    """Swallows the runner's per-quote progress lines so ``pytest -s`` stays readable."""

    def write(self, _text: str) -> int:
        return 0

    def flush(self) -> None:
        return None


@dataclass(frozen=True, slots=True)
class Pass:
    """One execution of the corpus, reduced to what the assertions read."""

    outcomes: dict[str, int]
    statuses: tuple[str, ...]
    run_states: tuple[str, ...]
    next_wakes: tuple[datetime | None, ...]
    reasons: dict[str, int]
    mean_rounds: Decimal
    drafts: int
    active: int
    cap_hit: bool
    recorded: int


def _replay_client(settings: Settings) -> Any:
    """A client that cannot dispatch: no recorder, and a $0 run ceiling behind it."""
    return runner.build_client(settings, replay_only=True, max_spend=Decimal("0"))


def _run(
    session: Session, settings: Settings, *, drafter: str, limit: int, drive: bool = True
) -> Any:
    client = _replay_client(settings)
    result = asyncio.run(
        runner.run_corpus(
            session,
            split="train",
            drive=drive,
            limit=limit,
            offset=0,
            client=client,
            settings=settings,
            drafter=drafter,
            out=Sink(),
        )
    )
    return result, client


def _one_pass(session: Session, settings: Settings) -> Pass:
    result, client = _run(session, settings, drafter="llm", limit=SAMPLE)
    return _as_pass((result, client))


def _as_pass(run: tuple[Any, Any]) -> Pass:
    result, client = run
    return Pass(
        outcomes=result.outcomes(),
        statuses=tuple(item.status for item in result.results),
        run_states=tuple(item.run_state for item in result.results),
        next_wakes=tuple(item.next_wake_virtual for item in result.results),
        reasons=result.escalation_reasons(),
        mean_rounds=result.mean_rounds(),
        drafts=result.drafts(),
        active=len(result.still_active),
        cap_hit=result.cap_hit,
        recorded=client.recorded,
    )


@pytest.fixture(scope="module")
def task_tables(db_engine: Engine) -> None:
    """Create ``approval_task``/``review_task`` **once, committed**, before any test opens one.

    This is the fix for a self-deadlock, and the mechanism is worth stating
    because the obvious version of this file hangs forever rather than failing.

    ``domain/task_models.py`` declares both tables and Alembic migration 0007 is
    still owed (AGENT_CONTRACT §6 forbids a build agent authoring it), so
    between the two waves something has to create them. Doing that with
    ``runner.ensure_task_tables(session)`` *inside a test's transaction* — which
    is what this module used to do in three places — issues
    ``CREATE TABLE approval_task`` on a connection that then stays open. The
    module-scoped ``corpus`` fixture holds exactly such a transaction for the
    life of the module, so when a later test's ``db_session`` (a **different**
    connection) reaches its own ``CREATE TABLE``, PostgreSQL blocks it on the
    first transaction's ``transactionid`` lock. pytest is single-threaded, so
    the holder cannot reach its rollback until the blocked test returns, and the
    blocked test cannot return until the holder rolls back. No timeout is set,
    so it waits forever: the suite hangs with no output and no failing test.

    Committing the DDL up front removes the lock before any test transaction
    exists, and every ``ensure_task_tables`` call downstream becomes the
    ``has_table`` no-op it was always meant to be. The tables outlive the module
    — ``_reset_schema`` drops them at the next session — while the *rows* every
    test writes are still rolled back by the ordinary fixtures.
    """
    with db_engine.begin() as connection:
        for model in (ApprovalTask, ReviewTask):
            cast("Table", model.__table__).create(bind=connection, checkfirst=True)


@pytest.fixture(scope="module")
def module_settings() -> Settings:
    loaded = load_settings(config_file=REPO_ROOT / "config" / "default.yaml")
    assert loaded.llm.mode == "replay", (
        f"the end-to-end run must never reach a provider; llm.mode resolved to {loaded.llm.mode!r}"
    )
    return loaded


@pytest.fixture(scope="module")
def corpus(
    db_engine: Engine, module_settings: Settings, task_tables: None
) -> Iterator[tuple[Pass, Pass]]:
    """Two independent executions of the 20-quote sample, on one rolled-back transaction.

    Module-scoped because the pass is the expensive thing — seeding, warming the
    embedding index, twenty extractions read off disk — and every assertion in
    this file reads the same two results. The second pass creates its own
    quotations rather than re-reading the first's rows, so "reproducible" means
    two executions agreeing and not one execution read twice.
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
        yield _one_pass(session, module_settings), _one_pass(session, module_settings)
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture(scope="module")
def baseline() -> dict[str, Any]:
    return cast("dict[str, Any]", json.loads(BASELINE_PATH.read_text(encoding="utf-8")))


@pytest.fixture(scope="module")
def whole_split(
    db_engine: Engine, module_settings: Settings, task_tables: None
) -> Iterator[tuple[Pass, Pass]]:
    """The whole 90-quote train split, real drafter and stand-in, both replayed free.

    ``eval/baselines/end_to_end.json`` describes **all 90** training quotations,
    not the 20-quote sample plan.md names for the settling assertions, so the
    tests that check the committed baseline have to run what the baseline
    describes. Both passes replay committed fixtures — all 61 drafts are on disk
    — so this costs nothing and takes a few seconds.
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
        real = _run(session, module_settings, drafter="llm", limit=WHOLE_SPLIT)
        stand_in = _run(session, module_settings, drafter="stand-in", limit=WHOLE_SPLIT)
        yield _as_pass(real), _as_pass(stand_in)
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


class TestTheSampleSettles:
    """Termination is a property of the agent run, not of the quotation's status.

    plan.md Prompt 31 asks for two things that cannot both be true of
    ``QuoteStatus``: *every* quotation reaches a terminal state, and *at least
    one* reaches ``IN_REVIEW``. ``TERMINAL_STATUSES`` is derived from spec §3.4's
    graph as the statuses with **no outgoing edges**, and ``IN_REVIEW`` has
    three of them (``ASSESSED`` for a reviewer's correction, ``ACCEPTED``,
    ``REJECTED``) — so it is deliberately not in that set and the two
    requirements contradict each other.

    The domain had already resolved this and the first draft of these tests
    asserted the wrong half of it. ``AgentRunState``'s own docstring says it:
    *"a quote can be IN_REVIEW while its run is ESCALATED, and the two answer
    different questions — what a human sees in the queue, versus whether the
    loop will wake up again."* plan.md means the second. A quotation parked with
    a reviewer is finished as far as the autonomous loop is concerned; it is not
    finished as far as the business is concerned, and conflating those is how a
    review queue silently stops being worked.

    So the assertions below are on what termination actually is, in increasing
    strength: the quotation settled, the run left ``ACTIVE``, and — the only one
    that truly guarantees no further wake — ``next_wake_virtual`` is NULL.
    """

    #: Terminal for the loop: nothing here will ever be woken again on its own.
    #: ``IN_REVIEW`` is the addition to ``TERMINAL_STATUSES`` and the whole
    #: subject of this class's docstring.
    SETTLED = TERMINAL_STATUSES | {QuoteStatus.IN_REVIEW}

    def test_every_quote_settles_where_the_loop_will_not_wake_it_again(
        self, corpus: tuple[Pass, Pass]
    ) -> None:
        first, _ = corpus
        assert len(first.statuses) == SAMPLE
        unsettled = [s for s in first.statuses if QuoteStatus(s) not in self.SETTLED]
        assert unsettled == [], (
            f"{len(unsettled)} of {SAMPLE} quotations settled nowhere: "
            f"{sorted(set(unsettled))}. Settled means "
            f"{sorted(s.value for s in self.SETTLED)} — the terminal statuses of "
            "spec §3.4 plus IN_REVIEW, which is terminal for the agent and not "
            "for the quotation."
        )

    def test_no_run_can_ever_be_woken_again(self, corpus: tuple[Pass, Pass]) -> None:
        """The strongest form, and the one spec §4.7 actually selects on.

        A run whose state is ``ESCALATED`` but whose ``next_wake_virtual`` is
        still set is picked up by the next sweep and re-decided behind the
        reviewer's back. Status and run state are both derived claims; this is
        the mechanism.
        """
        first, _ = corpus
        pending = [wake for wake in first.next_wakes if wake is not None]
        assert pending == [], (
            f"{len(pending)} of {SAMPLE} settled runs still carry a next_wake_virtual, "
            "so the spec §4.7 sweep would wake them again: "
            f"{sorted(str(wake) for wake in pending)}"
        )

    def test_no_run_is_left_active(self, corpus: tuple[Pass, Pass]) -> None:
        first, _ = corpus
        assert first.active == 0
        assert AgentRunState.ACTIVE.value not in first.run_states

    def test_the_driver_never_hits_its_iteration_cap(self, corpus: tuple[Pass, Pass]) -> None:
        # A cap hit means some run's next_wake_virtual is not moving forward, and
        # the distribution above it would then be a snapshot of an unfinished
        # scenario rather than a result.
        first, _ = corpus
        assert first.cap_hit is False

    def test_two_complete_passes_dispatch_no_model_call_at_all(
        self, corpus: tuple[Pass, Pass]
    ) -> None:
        first, second = corpus
        assert (first.recorded, second.recorded) == (0, 0)


class TestTheOutcomeDistribution:
    def test_accepted_and_in_review_are_both_reached(self, corpus: tuple[Pass, Pass]) -> None:
        first, _ = corpus
        assert first.outcomes.get("ACCEPTED", 0) >= 1
        assert first.outcomes.get("IN_REVIEW", 0) >= 1

    def test_nothing_stops_outside_the_three_named_outcomes(
        self, corpus: tuple[Pass, Pass]
    ) -> None:
        first, _ = corpus
        assert set(first.outcomes) <= {"ACCEPTED", "IN_REVIEW", "ABANDONED"}, (
            f"an outcome outside the three plan.md names appeared: {first.outcomes}. "
            "'UNSETTLED:<status>' means a quotation stopped somewhere non-terminal."
        )

    def test_abandoned_is_not_reachable_from_an_autonomous_run(
        self, corpus: tuple[Pass, Pass]
    ) -> None:
        """A finding about the policy, asserted rather than described.

        This test fails the day spec §4.3 grows a rule that returns ``Abandon``,
        which is exactly when the baseline's ``abandoned_note`` needs rewriting.
        """
        first, _ = corpus
        assert first.outcomes.get("ABANDONED", 0) == 0


class TestReproducibility:
    def test_two_executions_produce_identical_outcome_distributions(
        self, corpus: tuple[Pass, Pass]
    ) -> None:
        first, second = corpus
        assert first.outcomes == second.outcomes

    def test_two_executions_agree_quotation_by_quotation(self, corpus: tuple[Pass, Pass]) -> None:
        # Stronger than the distribution, and the stronger claim is the one worth
        # making: a distribution still matches when two quotations swap outcomes,
        # and that swap is what a hash-ordering or a shared-state bug looks like.
        first, second = corpus
        assert first.statuses == second.statuses
        assert first.run_states == second.run_states
        assert first.reasons == second.reasons
        assert first.mean_rounds == second.mean_rounds
        assert first.drafts == second.drafts


class TestTheCommittedBaseline:
    """``eval/baselines/end_to_end.json`` describes this run and says which run it is."""

    def test_it_states_its_scope_in_its_first_key_and_states_it_truthfully(
        self, baseline: dict[str, Any]
    ) -> None:
        """The honesty key, and it has to survive the run growing to the whole split.

        This began life asserting the baseline *was* a subset, which was true of
        the 20-quote run it first described and became false the moment the
        whole split was affordable. The invariant that actually matters is not
        "this is a subset" but "the first key says which of the two it is", so
        that is what is asserted — in both directions, so neither a subset
        quietly claiming the corpus nor a whole split still labelled SUBSET can
        pass.
        """
        assert next(iter(baseline)) == "subset"
        scope = baseline["subset"]
        processed, in_split = scope["quotes_processed"], scope["quotes_in_split"]
        coverage = str(scope["coverage"])
        if processed < in_split:
            assert "SUBSET" in coverage
        else:
            assert processed == in_split
            assert "WHOLE split" in coverage
            # A run that covered everything has nothing left to project, and a
            # projection restating its own actuals reads as an estimate of
            # something else.
            assert "projected_full_split_drafts" not in scope

    def test_it_matches_what_the_runner_produces_now(
        self, whole_split: tuple[Pass, Pass], baseline: dict[str, Any]
    ) -> None:
        real, _ = whole_split
        assert baseline["subset"]["quotes_processed"] == len(real.statuses)
        assert baseline["outcomes"] == real.outcomes
        assert baseline["escalation_reasons"] == real.reasons
        assert baseline["mean_rounds_to_resolution"] == str(real.mean_rounds)
        assert baseline["loop"]["drafts_written"] == real.drafts

    def test_it_records_that_abandoned_was_unreachable(self, baseline: dict[str, Any]) -> None:
        note = str(baseline["abandoned_note"])
        assert "ABANDONED" in note
        assert "select_action" in note

    def test_it_accounts_for_every_quotation_in_the_split(self, baseline: dict[str, Any]) -> None:
        """No quotation may be silently missing from the distribution.

        The subset baseline this replaced carried a free stand-in pass over the
        whole split so a partial result could not be read as the corpus. The
        real run now covers the corpus, so the equivalent guard is that the
        outcomes add up: 90 processed, 90 bucketed, nothing skipped.
        """
        scope = baseline["subset"]
        assert scope["quotes_processed"] == scope["quotes_in_split"] == WHOLE_SPLIT
        assert sum(int(count) for count in baseline["outcomes"].values()) == WHOLE_SPLIT
        assert len(baseline["quotes"]) == WHOLE_SPLIT
        assert baseline["skipped"] == []

    def test_it_reports_the_guard_rejection_rate_the_paid_run_bought(
        self, baseline: dict[str, Any]
    ) -> None:
        """The one result the free stand-in drafter cannot produce.

        ``StandInDrafter`` never invents a number, so it can never trip spec
        §4.5's price-invention guard. The rejection count is therefore the whole
        return on paying claude-sonnet-5 to write the chases, and it has to be
        in the baseline or the money bought nothing that was written down.
        """
        drafting = baseline["drafting"]
        assert drafting["drafts_written"] == 61
        assert (
            drafting["drafts_replayed_from_fixtures"] + (drafting["drafts_recorded_this_run"])
            == drafting["drafts_written"]
        )
        assert drafting["guard_rejections"] == 0
        assert "DRAFT_GUARD_FAILED" in str(drafting["guard_note"])

    def test_it_reports_what_was_actually_spent_and_what_was_only_attributed(
        self, baseline: dict[str, Any]
    ) -> None:
        # A replayed fixture reports the price it was recorded at, so the model
        # cost of a free run is not zero. Conflating the two is how a baseline
        # comes to claim a run cost $1.52 that in fact cost nothing.
        cost = baseline["cost"]
        assert Decimal(cost["total_model_usd"]) > Decimal(cost["actually_spent_this_run_usd"])


class TestWhatTheIntegrationSurfaced:
    """One test per contract mismatch, so a regression names itself."""

    def test_confidence_reaches_the_policy_at_all(self, corpus: tuple[Pass, Pass]) -> None:
        # Seam 1 of WAVE_5_REPORT §7.1. Nothing passed the pipeline a LineScorer
        # before this wave, so quote_line.confidence was NULL on every row in the
        # project — and a NULL is not confident, so every quotation escalated
        # LOW_CONFIDENCE and ACCEPTED was unreachable. Its presence is the proof.
        first, _ = corpus
        assert first.outcomes.get("ACCEPTED", 0) > 0

    def test_the_run_uses_the_four_tier_cascade(self, corpus: tuple[Pass, Pass]) -> None:
        # With enrichment's two-tier default, PRODUCT_NOT_IN_CATALOGUE blocks 59
        # of the 90 training quotations and risk_blocking swamps every other
        # reason. A mixed histogram is what tiers 3 and 4 being wired looks like.
        first, _ = corpus
        assert len(first.reasons) >= 3, (
            f"only {len(first.reasons)} distinct escalation reasons: {first.reasons}. "
            "One dominant reason usually means the matching cascade lost its paid "
            "tiers and every quotation is failing PRODUCT_NOT_IN_CATALOGUE."
        )

    def test_chases_were_drafted_and_parked_for_a_human(self, corpus: tuple[Pass, Pass]) -> None:
        first, _ = corpus
        assert first.drafts > 0

    def test_the_stand_in_drafter_and_claude_sonnet_5_agree(
        self, whole_split: tuple[Pass, Pass]
    ) -> None:
        """Seam 3 of WAVE_5_REPORT §7.1, measured over the whole split rather than assumed.

        The simulator has to read the requested fields out of the chase *prose*
        (seam I7 forbids being told them). If Sonnet's wording cued a different
        set than ``CHASE_FIELD_ASKS``, the two drafters would draw different
        replies and therefore different outcomes.

        This was previously asserted over the 20-quote sample, because 20 quotes
        was all the real drafter had been paid to write. It now runs over all
        90, and agreement holds quotation by quotation — not merely in the
        distribution, which would still match if two quotations swapped. That is
        what licenses ``--drafter stand-in`` as a free dry count for any future
        wave: the loop's path does not depend on which of the two wrote the
        chase, and a wave with no budget can still measure the corpus.
        """
        real, stand_in = whole_split
        assert stand_in.statuses == real.statuses
        assert stand_in.run_states == real.run_states
        assert stand_in.outcomes == real.outcomes
        assert stand_in.reasons == real.reasons
        assert stand_in.mean_rounds == real.mean_rounds
        assert stand_in.drafts == real.drafts

    def test_abandonment_is_reachable_through_the_operator_entry_point(
        self, db_session: Session, module_settings: Settings, task_tables: None
    ) -> None:
        """The other half of the ``ABANDONED`` finding: the path exists, and it is a person's.

        Driven on a real corpus quotation rather than a hand-built one, because
        the load-bearing part is that spec §3.4 only reaches ``ABANDONED`` from
        ``AWAITING_SUPPLIER`` — a quotation has to have been chased before it can
        be given up on, which is what makes abandonment a decision about a thread
        rather than about a document.
        """
        # drive=False: stop after round 1. Once the driver has settled the
        # sample there is no AWAITING_SUPPLIER quotation left, and spec §3.4
        # reaches ABANDONED from nowhere else — so a test run against the
        # settled corpus can only skip itself, which proves nothing.
        result, client = _run(
            db_session, module_settings, drafter="stand-in", limit=SAMPLE, drive=False
        )
        awaiting = [
            item
            for item in result.results
            if item.approval_tasks > 0 and item.status == QuoteStatus.AWAITING_SUPPLIER.value
        ]
        assert awaiting, (
            "round 1 over the sample chased nothing, so there is no AWAITING_SUPPLIER "
            "quotation to abandon. Spec §3.4 draws ABANDONED only from AWAITING_SUPPLIER."
        )

        quote_id = awaiting[0].quote_id
        assert (
            db_session.execute(select(ApprovalTask).where(ApprovalTask.quote_id == quote_id))
            .scalars()
            .first()
            is not None
        ), "a chase writes exactly one approval_task per round"

        executor = build_executor(
            clock=VirtualClock(runner.VIRTUAL_EPOCH),
            settings=module_settings,
            # Replay-only, and CHASE is not reached from abandon().
            llm=cast(LLMClient, client),
        )
        outcome = executor.abandon(db_session, quote_id, reason="operator: buyer withdrew")

        assert outcome.quote_status is QuoteStatus.ABANDONED
        quote = db_session.get(Quote, quote_id)
        assert quote is not None and quote.status is QuoteStatus.ABANDONED
        run = db_session.execute(select(AgentRun).where(AgentRun.quote_id == quote_id)).scalar_one()
        assert run.state == AgentRunState.ABANDONED.value
        # NULL, so the spec §4.7 sweep can never pick it up again however far a
        # demo fast-forwards.
        assert run.next_wake_virtual is None


def test_no_test_transaction_issues_ddl_for_the_task_tables(
    db_session: Session, task_tables: None
) -> None:
    """The deadlock guard. It fails fast where the bug it replaces hung forever.

    ``ensure_task_tables`` must find both tables already there and issue no
    ``CREATE TABLE``. If it ever returns ``True`` inside a test transaction,
    that transaction is holding DDL locks that the next connection's identical
    ``CREATE TABLE`` will block on, with no ``lock_timeout`` to end the wait —
    the failure mode is a silent hang, so it is asserted here rather than
    discovered by a suite that never finishes.
    """
    assert runner.ensure_task_tables(db_session) is False


def test_the_corpus_client_cannot_reach_a_provider(module_settings: Settings) -> None:
    """A guard, not a comment: the assertion is on the object, not on the config."""
    assert module_settings.llm.mode == "replay"
    assert _replay_client(module_settings).will_dispatch is False

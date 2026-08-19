"""The demo — plan.md Prompt 40's four tests, plus the two this wave's rules add.

plan.md asks for three: the demo is deterministic, it finishes in under sixty
seconds of wall clock, and every stage of the narrated timeline is reached. This
task's brief adds a fourth — it makes zero model calls — and the wave adds a
fifth by rule: **nothing may touch the holdout**.

Two decisions about *how* these are asserted are the point of the file.

**The stages are asserted as beats, not as substrings of the log.**
``scripts/demo.py`` emits a closed :class:`Beat` vocabulary and records one
:class:`BeatRecord` per narrated line, so a test can ask "was ``ESCALATED``
reached on the contradiction thread" without asking anything about wording. A
test that grepped the transcript would pass or fail on prose, and would go green
again the moment somebody rephrased a sentence around a stage that had stopped
happening.

**Zero model calls is asserted structurally, not by counting.** The two client
classes that can dispatch — ``AnthropicLLMClient`` and ``RecordingLLMClient`` —
have their constructors replaced for the whole module by ones that record the
attempt and raise. A demo that tried to build either would fail every test in
this file rather than quietly spending $0.06. The budget ledger is then read
before and after as the second, independent check: replay never touches it, so a
non-zero delta means something was billed whatever the constructors saw.

The whole run costs $0.00 and takes about two seconds; the module-scoped fixture
runs it once and the determinism test runs it a second time.
"""

from __future__ import annotations

import importlib.util
import re
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from decimal import Decimal
from io import StringIO
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from titrate.infra.config import Settings

REPO_ROOT = Path(__file__).resolve().parent.parent

#: plan.md Prompt 40 item 1's arc, as beat names. The union of the three threads
#: must cover it; no single thread can, and ``scripts/demo.py``'s header says
#: why in detail. Kept here as well so this file states the requirement it is
#: testing rather than deferring to the module it is testing.
PLAN_MD_ARC = (
    "QUOTE_ARRIVED",
    "EXTRACTED",
    "MATCHED",
    "RISK_EVALUATED",
    "CHASE_DECIDED",
    "DRAFT_QUEUED",
    "DRAFT_APPROVED",
    "CHASE_DISPATCHED",
    "CLOCK_ADVANCED",
    "SUPPLIER_REPLIED",
    "MERGE_PARTIAL_PROGRESS",
    "CHASED_AGAIN",
    "CONTRADICTION_RECORDED",
    "ESCALATED",
    "REVIEWER_CORRECTED",
    "LOOP_REENTERED",
    "ACCEPTED",
)

#: plan.md's arc ends "the loop re-enters to ACCEPT". Two of the three threads
#: cannot get there and say so in place; this is the escalation reason the arc
#: names, and it has to appear somewhere.
REQUIRED_ESCALATION_REASON = "contradictory_value"

_UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}", re.IGNORECASE)


def _load_demo() -> ModuleType:
    """Import ``scripts/demo.py``. ``scripts/`` is deliberately not a package.

    Loaded by path, the idiom ``tests/test_end_to_end.py`` already uses for
    ``run_corpus``: the scripts are entry points rather than a library, and the
    alternative is a second copy of the demo living in the test.
    """
    spec = importlib.util.spec_from_file_location("titrate_demo", REPO_ROOT / "scripts" / "demo.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    # Registered before exec: ``@dataclass(slots=True)`` re-creates the class and
    # looks its module up in ``sys.modules`` while doing so.
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


demo = _load_demo()


# --------------------------------------------------------------------- scaffolding


@contextmanager
def rolled_back(engine: Engine) -> Iterator[Session]:
    """A session whose every write is undone, like the suite's ``db_session``.

    Its own rather than the fixture's, because the determinism test runs the
    demo **twice** and the second run must not see the first one's rows: two
    runs against one transaction would ingest ``quote_051.txt`` twice and the
    "identical output" assertion would be measuring the wrong thing.
    """
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@dataclass(frozen=True, slots=True)
class Ran:
    """One demo run: what it printed, what it recorded, and how long it took."""

    transcript: Any
    stdout: str
    aside: str
    wall_seconds: float


async def _run(
    engine: Engine, settings: Settings, scenarios: tuple[str, ...] = demo.DEFAULT_ORDER
) -> Ran:
    out, aside = StringIO(), StringIO()
    started = time.perf_counter()
    with rolled_back(engine) as session:
        transcript = await demo.run_demo(
            session, settings=settings, scenarios=scenarios, out=out, aside=aside
        )
    return Ran(transcript, out.getvalue(), aside.getvalue(), time.perf_counter() - started)


@pytest.fixture(scope="module")
def dispatch_attempts() -> Iterator[list[str]]:
    """Arm both dispatching clients to explode, for the whole module.

    Not a per-test guard: the demo builds its client inside ``run_demo``, so the
    only way to prove it never builds a dispatching one is to make building one
    impossible while it runs. A demo that tried would fail the module-scoped
    fixture and therefore every test here, which is the loud failure this
    deserves — an accidental live extraction is $0.06 and the holdout reserve is
    what it comes out of.
    """
    from titrate.infra.llm.anthropic_adapter import AnthropicLLMClient
    from titrate.infra.llm.recording import RecordingLLMClient

    attempts: list[str] = []

    def refuse(name: str) -> Any:
        def guarded(self: Any, *args: Any, **kwargs: Any) -> None:
            attempts.append(name)
            raise AssertionError(
                f"the demo tried to construct {name}, which dispatches to the provider. "
                "The demo must replay committed fixtures only."
            )

        return guarded

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(AnthropicLLMClient, "__init__", refuse("AnthropicLLMClient"))
        patch.setattr(RecordingLLMClient, "__init__", refuse("RecordingLLMClient"))
        yield attempts


@pytest.fixture(scope="module")
def settings_for_demo() -> Settings:
    from titrate.infra.config import load_settings

    return load_settings(config_file=demo.CONFIG_FILE)


@pytest.fixture(scope="module")
def ran(db_engine: Engine, settings_for_demo: Settings, dispatch_attempts: list[str]) -> Ran:
    """The whole demo, run once. All three threads, every beat, $0.00."""
    import asyncio

    return asyncio.run(_run(db_engine, settings_for_demo))


# ------------------------------------------------------------------ the four tests


class TestDeterminism:
    """plan.md Prompt 40: 'two runs produce identical output'."""

    async def test_two_runs_produce_byte_identical_output(
        self, db_engine: Engine, settings_for_demo: Settings, ran: Ran
    ) -> None:
        second = await _run(db_engine, settings_for_demo)
        assert second.stdout == ran.stdout

    async def test_the_two_runs_also_reach_the_same_beats_in_the_same_order(
        self, db_engine: Engine, settings_for_demo: Settings, ran: Ran
    ) -> None:
        """Identical text could hide a beat sequence that differs off the page."""
        second = await _run(db_engine, settings_for_demo)
        first_beats = [(b.scenario, b.beat, b.at_virtual) for b in ran.transcript.beats]
        second_beats = [(b.scenario, b.beat, b.at_virtual) for b in second.transcript.beats]
        assert second_beats == first_beats

    def test_the_timeline_contains_no_row_id(self, ran: Ran) -> None:
        """The property that *makes* stdout reproducible, asserted rather than hoped.

        Row ids are random per run. If one ever reaches the timeline the
        determinism test above starts failing for a reason nobody can read, so
        the invariant is stated here where the failure names itself.
        """
        leaked = _UUID.findall(ran.stdout)
        assert not leaked, f"row id(s) leaked into the reproducible timeline: {leaked[:3]}"

    def test_the_ids_a_reviewer_needs_are_on_the_other_stream(self, ran: Ran) -> None:
        """They are not lost — docs/DEMO.md tells a reviewer to read stderr for them."""
        assert _UUID.search(ran.aside) is not None
        assert "/review/" in ran.aside
        assert "/approvals/" in ran.aside


class TestItFinishes:
    """plan.md Prompt 40: 'it completes in under 60 seconds of wall clock'."""

    def test_the_whole_demo_is_well_inside_sixty_seconds(self, ran: Ran) -> None:
        assert ran.wall_seconds < 60.0
        # The measured figure is ~2s. The margin is stated so that a regression
        # to, say, 40s fails here rather than passing until it does not.
        assert ran.transcript.wall_seconds < 30.0

    def test_no_thread_hit_the_wake_cap(self, ran: Ran) -> None:
        """A cap that is hit means a thread did not settle, however fast it ran."""
        assert ran.transcript.cap_hit == ()


class TestEveryStageIsReached:
    """plan.md Prompt 40: 'every stage of the narrated timeline is reached'."""

    @pytest.mark.parametrize("key", demo.DEFAULT_ORDER)
    def test_each_thread_reaches_every_beat_it_declares(self, ran: Ran, key: str) -> None:
        scenario = demo.SCENARIOS[key]
        missing = scenario.expected_beats - ran.transcript.reached(key)
        assert not missing, f"{key} never reached {sorted(b.name for b in missing)}"

    def test_the_contradiction_thread_is_still_held_by_the_open_seam(self, ran: Ran) -> None:
        """**INVERT THIS TEST when WAVE_7_REPORT §9's state-builder fix lands.**

        Thread 2's correction clears the last risk finding; an empty evaluation
        writes no ``risk_finding`` rows, so ``_latest_risk_report`` still reads
        the superseded one and the loop is not handed back. That is the reason
        plan.md's beat 9 lives on thread 3 instead of here.

        The day the seam closes, this thread re-enters and very likely escalates
        ``LOW_CONFIDENCE`` (every line is capped at 0.600 by an inferred
        ``incoterm``), so ``LOOP_HELD`` must come out of the scenario's
        ``expected_beats`` and this assertion must become its opposite. Written
        as a test rather than a comment for
        ``tests/presentation/test_corrections.py``'s reason: a limitation that
        is only documented is a limitation nobody notices has gone.
        """
        held = [
            record
            for record in ran.transcript.beats
            if record.scenario == "contradiction" and record.beat is demo.Beat.LOOP_HELD
        ]
        assert len(held) == 1
        assert demo.Beat.LOOP_REENTERED not in ran.transcript.reached("contradiction")

    def test_the_three_threads_together_cover_plan_mds_whole_arc(self, ran: Ran) -> None:
        reached = {beat.name for beat in ran.transcript.reached()}
        missing = [name for name in PLAN_MD_ARC if name not in reached]
        assert not missing, f"plan.md's arc is not covered: {missing}"

    def test_the_arc_ends_where_plan_md_says_it_does(self, ran: Ran) -> None:
        """A correction that re-enters the loop and reaches ACCEPT, with offers."""
        resolution = ran.transcript.reached("resolution")
        assert demo.Beat.LOOP_REENTERED in resolution
        assert demo.Beat.ACCEPTED in resolution
        assert demo.Beat.OFFERS_WRITTEN in resolution
        assert ran.transcript.outcomes["resolution"] == "ACCEPTED"

    def test_the_contradiction_thread_escalates_with_the_reason_plan_md_names(
        self, ran: Ran
    ) -> None:
        escalations = [
            record.detail
            for record in ran.transcript.beats
            if record.scenario == "contradiction" and record.beat is demo.Beat.ESCALATED
        ]
        assert any(REQUIRED_ESCALATION_REASON in detail for detail in escalations), escalations

    def test_the_virtual_clock_advances_in_forty_eight_hour_steps(self, ran: Ran) -> None:
        """plan.md's last beat. The final step of a thread is capped at the deadline."""
        steps = [
            record.detail
            for record in ran.transcript.beats
            if record.beat is demo.Beat.CLOCK_ADVANCED
        ]
        assert steps, "the clock never advanced"
        assert sum(1 for step in steps if step.startswith("+48h")) >= 4
        assert all(step.startswith(("+48h", "+24h")) for step in steps), steps

    def test_every_thread_narrates_where_it_diverges_from_plan_md(self, ran: Ran) -> None:
        """The instruction was: state precisely which beat differs, and why.

        A thread that silently produced a shorter arc would be the thing this
        task's brief calls worse than an honestly shorter demo.
        """
        for key in demo.DEFAULT_ORDER:
            notes = [
                record
                for record in ran.transcript.beats
                if record.scenario == key and record.beat is demo.Beat.DIVERGENCE
            ]
            assert len(notes) == len(demo.SCENARIOS[key].divergences)
            assert all("plan.md beat" in note.detail for note in notes)

    def test_the_beats_of_a_thread_never_go_backwards_in_virtual_time(self, ran: Ran) -> None:
        for key in demo.DEFAULT_ORDER:
            stamps = [
                record.at_virtual for record in ran.transcript.beats if record.scenario == key
            ]
            assert stamps == sorted(stamps), key


class TestItSpendsNothing:
    """This task's brief: 'it makes zero model calls'."""

    def test_no_dispatching_client_was_ever_constructed(
        self, ran: Ran, dispatch_attempts: list[str]
    ) -> None:
        assert dispatch_attempts == []

    def test_the_lifetime_ledger_did_not_move(self, ran: Ran) -> None:
        assert ran.transcript.spent == Decimal("0")
        assert ran.transcript.ledger_before == ran.transcript.ledger_after

    def test_the_run_says_so_on_the_page(self, ran: Ran) -> None:
        """A reviewer watching the recording has to be able to see it, not infer it."""
        assert "this run $0.000000" in ran.stdout

    def test_the_guard_this_module_installs_actually_bites(
        self, settings_for_demo: Settings
    ) -> None:
        """The zero-dispatch test above is only worth anything if the patch works."""
        from titrate.infra.llm.anthropic_adapter import AnthropicLLMClient

        with pytest.raises(AssertionError, match="dispatches to the provider"):
            AnthropicLLMClient(settings=settings_for_demo.llm)


class TestTheHoldoutIsUntouched:
    """The wave's standing rule, asserted rather than remembered.

    The holdout has never been extracted and there is no budget to extract it.
    A demo that named a holdout path would be a fixture miss at best and a
    $1.89 mistake at worst, so the scenario table is checked directly.
    """

    def test_every_scenario_reads_from_the_train_split(self) -> None:
        for scenario in demo.SCENARIOS.values():
            assert scenario.path.startswith("train/"), scenario.key

    def test_no_scenario_file_lives_under_the_holdout_directory(self) -> None:
        holdout = (REPO_ROOT / "fixtures" / "quotes" / "holdout").resolve()
        for scenario in demo.SCENARIOS.values():
            resolved = (demo.CORPUS_ROOT / scenario.path).resolve()
            assert holdout not in resolved.parents
            assert resolved.exists(), scenario.path

    def test_the_source_of_the_demo_names_no_holdout_path(self) -> None:
        source = (REPO_ROOT / "scripts" / "demo.py").read_text(encoding="utf-8")
        assert "holdout" not in source


class TestASingleThreadRunsAlone:
    """``--scenario`` is what a reviewer recording one arc actually uses."""

    async def test_the_closest_single_arc_runs_on_its_own(
        self, db_engine: Engine, settings_for_demo: Settings, dispatch_attempts: list[str]
    ) -> None:
        alone = await _run(db_engine, settings_for_demo, ("partial",))
        assert alone.transcript.scenarios == ("partial",)
        missing = demo.SCENARIOS["partial"].expected_beats - alone.transcript.reached()
        assert not missing, sorted(beat.name for beat in missing)
        assert alone.transcript.spent == Decimal("0")

    def test_the_default_is_the_whole_arc(self) -> None:
        args = demo.build_parser().parse_args([])
        assert args.scenario == "all"

    def test_nothing_is_committed_unless_asked(self) -> None:
        """A demo that left ninety rows behind would not be repeatable."""
        assert demo.build_parser().parse_args([]).commit is False
        assert demo.build_parser().parse_args(["--commit"]).commit is True

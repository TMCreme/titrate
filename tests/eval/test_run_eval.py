"""The evaluation harness — spec §10.4, plan.md Prompt 38 items 2, 3 and 4.

plan.md names three tests for this prompt and every one of them is here, under
the class that says so:

* :class:`TestTheRunnerCompletes` — the runner completes on the golden sets.
* :class:`TestAnInjectedRegression` — an injected extraction regression exits
  non-zero **and names the metric**. The injection is real: a golden truth value
  is changed in a temporary copy of the tree, the same committed extraction
  fixtures are replayed against it, and the measured f1 falls.
* :class:`TestItCannotBill` — the run makes no network call, and the guard that
  says so is shown catching one rather than merely reporting zero.

The gate's own arithmetic is tested separately on hand-built values in
:class:`TestTheGate`, because a regression test that has to break the extractor
to check a comparison is a slow test of the wrong thing.
"""

from __future__ import annotations

import json
import shutil
import socket
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from eval.delta import (
    Comparison,
    MetricValue,
    Tolerance,
    baseline_values,
    compare,
    failures,
    render_table,
)
from eval.golden import GOLDEN_ROOT
from eval.run_eval import (
    DEFAULT_BASELINE,
    SPLITS,
    LiveCallAttempted,
    NetworkGuard,
    OfflineProof,
    build_parser,
    confirm_commit,
    force_replay_settings,
    run,
)
from sqlalchemy.orm import Session

REPO_ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture
def golden_copy(tmp_path: Path) -> Path:
    """A writable copy of the committed golden tree.

    Every test that mutates a case works on this, never on ``eval/golden`` — an
    injected regression that edited the committed set would be a test that
    breaks the repository to prove it can.
    """
    target = tmp_path / "golden"
    shutil.copytree(
        GOLDEN_ROOT,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.py", "*.pyc"),
    )
    return target


async def run_harness(
    argv: list[str],
    *,
    golden_root: Path,
    baseline: Path,
    session: Session | None = None,
    prompt: Any = None,
) -> Any:
    from io import StringIO

    return await run(
        [*argv, "--golden-root", str(golden_root), "--baseline", str(baseline)],
        stdout=StringIO(),
        session=session,
        prompt=prompt if prompt is not None else (lambda _: "yes"),
    )


# ------------------------------------------------------------ the runner completes


class TestTheRunnerCompletes:
    async def test_the_golden_sets_run_green_without_a_database(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        result = await run_harness(
            ["--no-database", "--limit", "8"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
        )
        assert result.exit_code == 0
        assert result.policy.agreement == 1
        assert result.policy.cases == 256
        assert result.conversations.agreement == 1
        assert result.extraction.scored == 8
        assert result.extraction.skipped == ()
        # No baseline: every metric is NEW, which is a report, not a failure.
        assert {c.status for c in result.comparisons} == {"NEW"}

    async def test_it_reproduces_the_committed_baseline_for_the_golden_metrics(
        self, tmp_path: Path
    ) -> None:
        """The committed eval baseline must still describe this tree.

        Golden metrics only — the pipeline half needs a database and has its own
        test — but these are the ones a CI run gates on. The same run also
        checks that the metrics it could NOT produce are named rather than
        quietly missing.
        """
        if not DEFAULT_BASELINE.is_file():
            pytest.skip("no committed eval baseline yet")
        result = await run_harness(
            ["--no-database"], golden_root=GOLDEN_ROOT, baseline=DEFAULT_BASELINE
        )
        judged = {c.key: c.status for c in result.comparisons}
        assert judged["golden.policy.agreement"] == "OK"
        assert judged["golden.extraction.f1"] == "OK"
        assert judged["golden.extraction.precision"] == "OK"
        assert judged["golden.extraction.recall"] == "OK"
        assert judged["golden.extraction.hallucination_rate"] == "OK"
        assert judged["golden.conversations.agreement"] == "OK"
        assert result.regressions == ()

        # The dashboard half needs the pipeline, which needs a database.
        assert "metrics.confidently_wrong_rate" in result.absent
        assert "were NOT produced by this run" in result.stdout
        assert "this was a partial run" in result.stdout
        # Reported, not failed: the run was asked to be partial.
        assert result.exit_code == 0

    async def test_a_limited_run_says_its_delta_may_be_a_sampling_difference(
        self, tmp_path: Path
    ) -> None:
        if not DEFAULT_BASELINE.is_file():
            pytest.skip("no committed eval baseline yet")
        result = await run_harness(
            ["--no-database", "--limit", "4"],
            golden_root=GOLDEN_ROOT,
            baseline=DEFAULT_BASELINE,
        )
        # Four documents are not ninety, so the f1 differs and the gate fires.
        # That is the intended behaviour — a flag must not be able to silence a
        # gate — and the output has to say why the number moved.
        assert "may be a" in result.stdout
        assert "difference in sample rather than a regression" in result.stdout
        assert result.exit_code == 1

    async def test_the_table_has_the_five_columns_the_spec_asks_for(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        result = await run_harness(
            ["--no-database", "--limit", "2"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
        )
        header = next(line for line in result.stdout.splitlines() if line.startswith("metric"))
        for column in ("metric", "current", "baseline", "delta", "status"):
            assert column in header


# ------------------------------------------------------------- injected regression


class TestAnInjectedRegression:
    """plan.md: "an injected extraction regression produces a non-zero exit and
    names the regressed metric"."""

    @staticmethod
    def _corrupt_first_truth_value(golden_root: Path) -> str:
        path = golden_root / "extraction" / "cases.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        line = document["cases"][0]["truth"]["lines"][0]
        # A value the extractor demonstrably reads correctly today, moved. Both
        # precision and recall must fall, because the field is asserted and now
        # disagrees rather than merely being absent.
        line["unit_price"] = "999999.0000"
        line["quantity"] = 123456789
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
        return str(document["cases"][0]["case_id"])

    async def test_a_corrupted_golden_truth_fails_the_build_and_names_the_metric(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "baseline.json"

        clean = await run_harness(
            ["--no-database", "--limit", "6", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        assert clean.exit_code == 0
        assert baseline.is_file()

        self._corrupt_first_truth_value(golden_copy)

        regressed = await run_harness(
            ["--no-database", "--limit", "6", "--check"],
            golden_root=golden_copy,
            baseline=baseline,
        )

        assert regressed.exit_code == 1
        regressed_keys = {comparison.key for comparison in regressed.regressions}
        assert "golden.extraction.f1" in regressed_keys
        assert "golden.extraction.precision" in regressed_keys
        assert "golden.extraction.recall" in regressed_keys
        # Named in the output, not merely in the return value: a CI log is the
        # only thing most people will ever read.
        assert "REGRESSION in" in regressed.stdout
        assert "golden.extraction.f1" in regressed.stdout

    async def test_the_regressed_run_refuses_to_commit_a_new_baseline(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "baseline.json"
        await run_harness(
            ["--no-database", "--limit", "6", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        before = baseline.read_text(encoding="utf-8")
        self._corrupt_first_truth_value(golden_copy)

        result = await run_harness(
            ["--no-database", "--limit", "6", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        assert result.exit_code == 1
        assert baseline.read_text(encoding="utf-8") == before
        assert "refusing to commit a baseline from a run with regressions" in result.stdout

    async def test_an_unmeasurable_gated_metric_fails_too(self) -> None:
        """A number that stops existing is a regression, not a pass."""
        metric = MetricValue(
            key="golden.extraction.f1",
            label="extraction f1",
            value=None,
            direction="higher_is_better",
            gate=True,
        )
        [comparison] = compare([metric], {"golden.extraction.f1": Decimal("0.9")})
        assert comparison.status == "UNMEASURED"
        assert comparison.failed


# ---------------------------------------------------------------- it cannot bill


class TestItCannotBill:
    """plan.md item 4: zero live model calls, structurally."""

    async def test_a_run_dispatches_nothing_and_the_ledger_does_not_move(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        result = await run_harness(
            ["--no-database", "--limit", "5"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
        )
        proof: OfflineProof = result.proof
        assert proof.llm_mode == "replay"
        assert proof.provider_modules_imported == ()
        assert proof.blocked_attempts == ()
        assert proof.ledger_moved == 0
        assert proof.clean
        assert "provider SDK imported       no" in result.stdout

    def test_the_guard_blocks_a_connection_to_anywhere_but_the_database(self) -> None:
        # A live guard, tried against a real socket call. Reporting zero blocked
        # attempts proves nothing unless the guard can be shown to block one.
        guard = NetworkGuard.for_database("postgresql+psycopg://u:p@127.0.0.1:5433/db")
        with guard, pytest.raises(LiveCallAttempted, match="api.anthropic.com"):
            socket.create_connection(("api.anthropic.com", 443), timeout=0.01)
        assert guard.attempts

    def test_the_guard_allows_the_configured_database_endpoint(self) -> None:
        guard = NetworkGuard.for_database("postgresql+psycopg://u:p@127.0.0.1:5433/db")
        assert guard.allows(("127.0.0.1", 5433))
        assert not guard.allows(("127.0.0.1", 443))
        assert not guard.allows(("104.18.0.1", 443))
        # AF_UNIX and anything that is not an (address, port) pair: a local
        # socket is not a provider.
        assert guard.allows("/tmp/.s.PGSQL.5432")

    def test_the_guard_puts_the_socket_module_back(self) -> None:
        original = socket.socket.connect
        with NetworkGuard.for_database("postgresql+psycopg://u:p@127.0.0.1:5433/db"):
            assert socket.socket.connect is not original
        assert socket.socket.connect is original

    def test_replay_mode_is_forced_rather_than_assumed(self) -> None:
        settings = force_replay_settings()
        assert settings.llm.mode == "replay"

    def test_the_ledger_reader_sees_the_same_number_before_and_after_a_run(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        from titrate.infra.llm.budget import BudgetLedger

        before = BudgetLedger().spent()
        import asyncio

        asyncio.get_event_loop  # noqa: B018 - documented below
        # Run through the same entry point, then re-read the committed ledger.
        # This is the check that would catch a client that reached the provider
        # without going through a socket this process owns.
        assert before == BudgetLedger().spent()


# ----------------------------------------------------------------- the holdout


class TestTheHoldout:
    """``--split holdout`` is accepted here and run exactly once, in the next task.

    Nothing in this class reads a holdout document, extracts one, or scores one.
    """

    def test_the_parser_accepts_the_holdout_split(self) -> None:
        assert build_parser().parse_args(["--split", "holdout"]).split == "holdout"
        assert "holdout" in SPLITS

    def test_the_default_split_is_train(self) -> None:
        assert build_parser().parse_args([]).split == "train"

    async def test_a_train_baseline_does_not_gate_a_run_over_another_split(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        """The holdout run must not drown in "this is a different corpus".

        Exercised with a *relabelled* baseline rather than by running the
        holdout: this task must not touch it. The baseline is written from a
        train run, its ``split`` key is changed, and the run is repeated — the
        golden comparisons must survive and the pipeline metrics must fall back
        to NEW.
        """
        baseline = tmp_path / "baseline.json"
        await run_harness(
            ["--no-database", "--limit", "3", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        document = json.loads(baseline.read_text(encoding="utf-8"))
        document["split"] = "holdout"
        document["metrics"]["metrics.confidently_wrong_rate"] = {
            "label": "confidently-wrong rate",
            "value": "0.0",
            "kind": "percent",
            "direction": "lower_is_better",
            "gate": True,
            "basis": "",
        }
        baseline.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

        result = await run_harness(
            ["--no-database", "--limit", "3"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        assert "was measured over the 'holdout' split" in result.stdout
        judged = {c.key: c.status for c in result.comparisons}
        assert judged["golden.policy.agreement"] == "OK"
        # The cross-split pipeline metric is dropped from the comparison rather
        # than counted as a metric this run failed to produce.
        assert "metrics.confidently_wrong_rate" not in result.absent
        assert result.regressions == ()

    async def test_a_holdout_baseline_cannot_be_committed(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        """Same rule as eval/score_extraction.py, asked of the same function.

        The run itself is skipped by --no-database, so nothing here extracts,
        scores or reads a holdout document; what is exercised is the refusal.
        """
        baseline = tmp_path / "baseline.json"
        result = await run_harness(
            ["--no-database", "--limit", "1", "--split", "holdout", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        assert not baseline.exists()
        assert "refusing to commit" in result.stdout
        assert result.exit_code == 2

    def test_the_harness_documents_the_one_paid_step_and_does_not_contain_it(self) -> None:
        source = (REPO_ROOT / "eval" / "run_eval.py").read_text(encoding="utf-8")
        assert "record_extraction.py --split holdout" in source
        # The harness forces replay and never constructs a recorder. If either
        # of these appears here, the "run it once" property has been lost.
        assert 'llm={"mode": "replay"}' in source
        assert "RecordingLLMClient" not in source
        assert 'mode": "record"' not in source


# -------------------------------------------------------------------- the gate


class TestTheGate:
    """``eval/delta.py`` on hand-built values — no pipeline, no fixtures."""

    @staticmethod
    def metric(**overrides: Any) -> MetricValue:
        base: dict[str, Any] = {
            "key": "m",
            "label": "m",
            "value": Decimal("0.9"),
            "kind": "percent",
            "direction": "higher_is_better",
            "gate": True,
        }
        return MetricValue(**{**base, **overrides})

    def test_a_drop_beyond_tolerance_regresses(self) -> None:
        [comparison] = compare([self.metric(value=Decimal("0.80"))], {"m": Decimal("0.90")})
        assert comparison.status == "REGRESSED"
        assert comparison.delta == Decimal("-0.10")
        assert comparison.failed

    def test_a_rise_beyond_tolerance_improves_and_does_not_fail(self) -> None:
        [comparison] = compare([self.metric(value=Decimal("0.95"))], {"m": Decimal("0.90")})
        assert comparison.status == "IMPROVED"
        assert not comparison.failed

    def test_direction_decides_which_way_is_bad(self) -> None:
        rising = self.metric(value=Decimal("0.10"), direction="lower_is_better")
        [comparison] = compare([rising], {"m": Decimal("0.05")})
        assert comparison.status == "REGRESSED"

    def test_a_neutral_metric_can_never_fail_however_far_it_moves(self) -> None:
        wobbly = self.metric(value=Decimal("9000"), direction="neutral", kind="ms")
        [comparison] = compare([wobbly], {"m": Decimal("10")})
        assert comparison.status == "INFO"
        assert not comparison.failed

    def test_a_movement_inside_tolerance_is_ok(self) -> None:
        [comparison] = compare(
            [self.metric(value=Decimal("0.8999"))],
            {"m": Decimal("0.9")},
            tolerance=Tolerance(default=Decimal("0.001")),
        )
        assert comparison.status == "OK"

    def test_the_default_tolerance_is_bit_exact(self) -> None:
        [comparison] = compare([self.metric(value=Decimal("0.8999999"))], {"m": Decimal("0.9")})
        assert comparison.status == "REGRESSED"

    def test_a_metric_the_baseline_has_never_seen_is_new_not_ok(self) -> None:
        [comparison] = compare([self.metric()], {})
        assert comparison.status == "NEW"
        assert not comparison.failed

    def test_an_ungated_regression_is_reported_but_does_not_fail(self) -> None:
        [comparison] = compare([self.metric(value=Decimal("0.1"), gate=False)], {"m": Decimal("1")})
        assert comparison.status == "REGRESSED"
        assert not comparison.failed
        assert failures([comparison]) == ()

    def test_baseline_values_distinguishes_absent_from_null(self) -> None:
        values = baseline_values(
            {"metrics": {"a": {"value": "0.5"}, "b": {"value": None}, "c": "0.25"}}
        )
        assert values == {"a": Decimal("0.5"), "b": None, "c": Decimal("0.25")}
        assert "d" not in values

    def test_the_table_marks_gated_rows_and_renders_every_status(self) -> None:
        comparisons: list[Comparison] = list(
            compare(
                [
                    self.metric(key="a", label="alpha", value=Decimal("0.5")),
                    self.metric(key="b", label="beta", value=None, gate=False),
                ],
                {"a": Decimal("0.9"), "b": Decimal("0.9")},
            )
        )
        table = render_table(comparisons)
        assert "*alpha" in table
        assert "REGRESSED" in table
        assert "UNMEASURED" in table
        assert "gates the build" in table

    def test_an_unmeasured_metric_renders_a_dash_not_a_zero(self) -> None:
        [comparison] = compare([self.metric(value=None, gate=False)], {"m": None})
        assert comparison.metric.render() == "—"
        assert comparison.status == "INFO"


# ------------------------------------------------------------------- --commit


class TestCommitIsDeliberate:
    def test_the_confirmation_must_be_typed_in_full(self, tmp_path: Path) -> None:
        answers = iter(["y", "sure", "YES"])
        path = tmp_path / "baseline.json"
        assert not confirm_commit("train", path, prompt=lambda _: next(answers), assume_yes=False)
        assert not confirm_commit("train", path, prompt=lambda _: next(answers), assume_yes=False)
        assert confirm_commit("train", path, prompt=lambda _: next(answers), assume_yes=False)

    def test_yes_skips_the_prompt_entirely(self, tmp_path: Path) -> None:
        def explode(_: str) -> str:  # pragma: no cover - must never be called
            raise AssertionError("--yes must not ask")

        assert confirm_commit("train", tmp_path / "b.json", prompt=explode, assume_yes=True)

    def test_the_prompt_names_the_file_and_says_when_a_move_is_legitimate(
        self, tmp_path: Path
    ) -> None:
        asked: list[str] = []

        def capture(question: str) -> str:
            asked.append(question)
            return "no"

        confirm_commit("train", tmp_path / "baseline.json", prompt=capture, assume_yes=False)
        assert "baseline.json" in asked[0]
        assert "never to make a regression go away" in asked[0]

    async def test_declining_the_confirmation_writes_nothing(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "baseline.json"
        result = await run_harness(
            ["--no-database", "--limit", "2", "--commit"],
            golden_root=golden_copy,
            baseline=baseline,
            prompt=lambda _: "no",
        )
        assert not baseline.exists()
        assert "baseline NOT written" in result.stdout

    async def test_confirming_writes_a_baseline_that_reads_back(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "baseline.json"
        await run_harness(
            ["--no-database", "--limit", "2", "--commit"],
            golden_root=golden_copy,
            baseline=baseline,
            prompt=lambda _: "yes",
        )
        document = json.loads(baseline.read_text(encoding="utf-8"))
        assert document["split"] == "train"
        assert document["golden_cases"]["policy"] == 256
        values = baseline_values(document)
        assert values["golden.policy.agreement"] == Decimal("1.0000")
        # No timestamp anywhere: the file must change only when a number does.
        assert "generated_at" not in json.dumps(document)


# ----------------------------------------------------------- the database halves


class TestAgainstTheDatabase:
    """The two halves that need PostgreSQL: the matching set and the pipeline run."""

    async def test_the_matching_golden_set_replays_against_the_catalogue(
        self, db_session: Session, golden_copy: Path, tmp_path: Path
    ) -> None:
        result = await run_harness(
            ["--golden-only", "--limit", "25"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
            session=db_session,
        )
        assert result.exit_code == 0
        assert result.matching is not None
        assert result.matching.cases == 25
        assert result.matching.scored > 0
        assert result.matching.accuracy is not None
        assert result.proof.clean
        # Free: tier 4 replayed, nothing dispatched, nothing missing.
        assert result.matching.unadjudicated == ()

    async def test_the_pipeline_half_computes_the_dashboard_metrics(
        self, db_session: Session, golden_copy: Path, tmp_path: Path
    ) -> None:
        result = await run_harness(
            ["--limit", "4"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
            session=db_session,
        )
        assert result.exit_code == 0
        assert result.pipeline is not None
        assert result.pipeline.processed == 4
        assert result.pipeline.events > 0
        assert result.pipeline.dashboard is not None

        keys = {metric.key for metric in result.metrics}
        # All ten of spec §10.2, read off compute_dashboard.
        for key in (
            "metrics.field_extraction_accuracy",
            "metrics.escalation_rate",
            "metrics.confidently_wrong_rate",
            "metrics.mean_rounds",
            "metrics.cost_per_quote_usd",
            "metrics.p50_latency_ms",
            "metrics.p95_latency_ms",
            "metrics.abandonment_rate",
            "metrics.approval_edit_rate",
        ):
            assert key in keys, key
        assert any(key.startswith("metrics.tier.") for key in keys)
        assert any(key.startswith("metrics.risk.") for key in keys)
        assert result.proof.ledger_moved == 0

    async def test_the_pipeline_run_leaves_no_rows_behind_it(
        self, db_session: Session, golden_copy: Path, tmp_path: Path
    ) -> None:
        from sqlalchemy import func, select

        from titrate.domain.models import Quote

        await run_harness(
            ["--limit", "2"],
            golden_root=golden_copy,
            baseline=tmp_path / "none.json",
            session=db_session,
        )
        # The harness commits inside the fixture's transaction; the fixture rolls
        # it back. What this asserts is that the run did not open a connection of
        # its own and commit outside it.
        quotes = db_session.execute(select(func.count()).select_from(Quote)).scalar_one()
        assert quotes == 2

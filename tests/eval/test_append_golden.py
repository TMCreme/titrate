"""The correction-to-golden loop and the CI gate — plan.md Prompt 39.

plan.md names four tests for this prompt and each has a class that says so:

* :class:`TestACorrectionBecomesAGoldenCaseExactlyOnce`
* :class:`TestADuplicateCorrectionDoesNotCreateASecondCase`
* :class:`TestTheCIGateFailsOnAnInjectedRegressionAndNamesTheMetric`
* :class:`TestACaseIsNotAppendedWhileItsReviewTaskIsOpen`

**Every correction these tests append was made by posting the real form to the
real endpoint, against a review task a real ``AgentExecutor`` opened by executing
a real ``ESCALATE``.** Nothing here inserts a ``Correction`` row by hand. That
matters more for this file than for most: the whole claim of Prompt 39 is that
production evidence becomes a regression case, and a test that manufactured the
evidence would be checking a serialiser rather than a loop. The arrangement
helpers are imported from ``tests/presentation/test_corrections.py`` rather than
restated, for the reason ``eval/golden/build.py`` imports the policy matrix from
its test module: a second copy of "how this project escalates a quotation" is a
second thing that can be wrong.

Two tests assert a **refusal** rather than a behaviour. The holdout one is the
more important of the two and is not hypothetical: a reviewer correcting a
holdout quotation would write holdout material into a committed file, and there
is no way to un-look at a holdout.

No model call is made and none can be. The corrections path reaches only
``ACCEPT`` or ``ESCALATE``, the executor is built with no drafter, and
``conftest`` forces ``LLM__MODE=replay``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml
from eval.append_golden import (
    CORRECTIONS_VERSION,
    HALLUCINATED,
    MISSED,
    WRONG,
    AppendReport,
    CorrectionCase,
    append,
    classify,
    collapse,
    content_hash,
    corrections_path,
    drain,
    field_key,
    inherit_provenance,
    load_correction_cases,
    order_chain,
    pending_corrections,
    score_correction_cases,
    source_ref,
    write_document,
)
from eval.golden import CORPUS_ROOT, GOLDEN_ROOT, load_extraction_cases
from eval.golden.build import HoldoutTouchedError
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.orm import Session

from tests.eval.test_run_eval import run_harness
from tests.presentation.test_corrections import (
    COMPLETE_LINE,
    NOW,
    _escalate_on_round_budget,
    _form,
    _quote,
)
from titrate.domain.correction_model import Correction
from titrate.domain.models import Quote
from titrate.domain.task_models import ReviewStatus, ReviewTask
from titrate.infra.clock import VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.infra.llm.factory import build_llm_client
from titrate.main import create_app
from titrate.presentation.routes import corrections, review

REPO_ROOT = Path(__file__).resolve().parents[2]
WORKFLOW = REPO_ROOT / ".github" / "workflows" / "eval.yml"

#: A line with the price missing. Correcting it completes the quotation, which
#: re-enters the loop and RESOLVES the task — which is the state the whole queue
#: is defined in terms of.
PRICELESS_LINE: dict[str, Any] = {**COMPLETE_LINE, "unit_price": None}

#: The same, plus a missing shelf life, so a correction to the price leaves the
#: quotation incomplete and the task PENDING.
STILL_INCOMPLETE_LINE: dict[str, Any] = {**PRICELESS_LINE, "shelf_life_months": None}

#: Everything read except the shelf life. Correcting a field the agent *did*
#: produce needs an arrangement like this one: a quotation the agent read
#: completely and confidently is accepted outright and never opens a task, so
#: there is no task under which to correct it.
SHELFLESS_LINE: dict[str, Any] = {**COMPLETE_LINE, "shelf_life_months": None}


# --------------------------------------------------------------------- scaffolding


@pytest.fixture
def app(db_session: Session, settings: Settings) -> Iterator[FastAPI]:
    """The real app with both routers, on the test's rolled-back session."""
    application = create_app(settings=settings)
    application.include_router(review.router)
    application.include_router(corrections.router)
    application.dependency_overrides[get_session] = lambda: db_session
    application.dependency_overrides[get_clock] = lambda: VirtualClock(NOW)
    application.dependency_overrides[get_settings] = lambda: settings
    yield application
    application.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture
def golden_copy(tmp_path: Path) -> Path:
    """A writable copy of the committed golden tree, for the injected regression.

    Declared here rather than imported from ``tests/eval/test_run_eval.py``: a
    fixture imported into another module's namespace is a redefinition, and the
    eight lines are cheaper than the indirection.
    """
    import shutil

    target = tmp_path / "golden"
    shutil.copytree(
        GOLDEN_ROOT, target, ignore=shutil.ignore_patterns("__pycache__", "*.py", "*.pyc")
    )
    return target


@pytest.fixture
def golden_file(tmp_path: Path) -> Path:
    """Where a drain writes. Never the committed tree.

    A test that appended to ``eval/golden/extraction/corrections.json`` would
    grow the repository's regression set every time somebody ran pytest, which is
    the one way a golden set can be worse than absent.
    """
    return tmp_path / "corrections.json"


def _correct(client: TestClient, task: ReviewTask, quote: Quote, **overrides: str) -> None:
    """Post the middle pane's form exactly as a browser would."""
    response = client.post(f"/review/{task.id}/correct", data=_form(quote.lines[0], **overrides))
    assert response.status_code == 200, response.text


def _rows(session: Session) -> list[Correction]:
    return list(session.execute(select(Correction).order_by(Correction.created_at)).scalars())


def _cases_in(path: Path) -> list[dict[str, Any]]:
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    cases: list[dict[str, Any]] = document["cases"]
    return cases


def _a_case(**overrides: Any) -> CorrectionCase:
    """A hand-built case, for the pure tests that need no database."""
    base: dict[str, Any] = {
        "source_sha256": "a" * 64,
        "line_no": 1,
        "field": "unit_price",
        "corrected_value": "1.2345",
    }
    base.update({key: value for key, value in overrides.items() if key in base})
    digest = content_hash(**base)
    payload: dict[str, Any] = {
        "content_hash": digest,
        "case_id": f"correction_{digest[:12]}",
        "field_key": field_key(
            source_sha256=base["source_sha256"], line_no=base["line_no"], field=base["field"]
        ),
        "source_path": "train/quote_001.txt",
        "source_sha256": base["source_sha256"],
        "source_digest_of": "file",
        "source_text": None,
        "source_type": "txt",
        "quote_ref": "quote_001.txt",
        "supplier": "Acme",
        "line_no": base["line_no"],
        "field": base["field"],
        "corrected_value": base["corrected_value"],
        "agent_value": "0.9900",
        "agent_confidence": "0.950",
        "match_tier": "exact",
        "failure": WRONG,
        "confidently_wrong": True,
        "reviewer": "ada",
        "review_task_id": "task-1",
        "review_task_reason": "risk_blocking",
        "correction_id": "correction-1",
        "corrected_at": "2026-01-05T09:00:00+00:00",
        "supersedes": (),
    }
    payload.update(
        {key: value for key, value in overrides.items() if key not in base and key in payload}
    )
    return CorrectionCase(**payload)


# ============================================================ exactly once


class TestACorrectionBecomesAGoldenCaseExactlyOnce:
    """plan.md Prompt 39: "a correction becomes a golden case exactly once"."""

    def test_a_corrected_field_becomes_one_case_and_a_second_drain_adds_nothing(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task, quote, unit_price="1.2345", reviewer="ada")
        db_session.expire_all()
        assert task.status == ReviewStatus.RESOLVED.value

        first = drain(db_session, path=golden_file, write=True)
        assert len(first.added) == 1
        assert first.total_cases == 1
        assert first.written
        written = golden_file.read_bytes()

        # The same database, the same correction, drained again. This is what
        # every CI run and every cron would do, and it must be a no-op.
        second = drain(db_session, path=golden_file, write=True)
        assert second.added == ()
        assert len(second.duplicates) == 1
        assert second.total_cases == 1
        assert not second.written
        assert golden_file.read_bytes() == written

    def test_the_case_carries_the_document_the_cell_and_the_corrected_value(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task, quote, unit_price="1.2345", reviewer="ada")

        [case] = drain(db_session, path=golden_file, write=True).added
        assert case.line_no == 1
        assert case.field == "unit_price"
        assert case.corrected_value == "1.2345"
        assert case.reviewer == "ada"
        assert case.review_task_id == str(task.id)
        # The arrangement's quotation is not a corpus document, so the case
        # embeds the ingested text rather than pointing at a file that is not
        # in this checkout. Either way it can be read back and scored.
        assert case.source_digest_of == "raw_text"
        assert case.document_text() == quote.raw_text

    def test_the_case_records_where_the_agent_went_wrong(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        """plan.md item 1: "provenance metadata about where the agent went wrong".

        Read out of the ``correction`` row, which captured all three *before* the
        write overwrote them. None of it is recoverable afterwards: the line now
        holds the reviewer's value at the reviewer's confidence.

        The arrangement corrects a field the agent *did* produce, which needs a
        second, missing field in the same post — a quotation the agent read
        completely and confidently is accepted and never produces a task at all.
        """
        quote, task = _escalate_on_round_budget(db_session, settings, line=SHELFLESS_LINE)
        _correct(client, task, quote, unit_price="0.7500", shelf_life_months="36", reviewer="ada")

        cases = drain(db_session, path=golden_file, write=True).added
        [case] = [item for item in cases if item.field == "unit_price"]
        assert case.agent_value == "1.2345"
        assert case.agent_confidence == "0.950"
        assert case.match_tier == "exact"
        assert case.failure == WRONG
        # 0.950 is at or above config's auto_accept_min of 0.85, so this is
        # spec §10.3's alert 2 restated as a property of the case.
        assert case.confidently_wrong is True
        # And the line itself no longer holds any of it.
        db_session.expire_all()
        assert quote.lines[0].unit_price == Decimal("0.7500")

    def test_a_field_the_agent_never_produced_is_recorded_as_missed_not_wrong(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        # The two are different failures. An extractor that produces nothing and
        # one that produces the wrong thing need different fixes, and a set that
        # conflated them could not tell anybody which.
        quote, task = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task, quote, unit_price="1.2345")

        [case] = drain(db_session, path=golden_file, write=True).added
        assert case.agent_value is None
        assert case.failure == MISSED
        # No score, so no confidently-wrong claim: the agent never scored a
        # field it never produced.
        assert case.agent_confidence is None
        assert case.confidently_wrong is False

    def test_the_written_file_reloads_into_the_cases_it_holds(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task, quote, unit_price="1.2345")
        drain(db_session, path=golden_file, write=True)

        document = json.loads(golden_file.read_text(encoding="utf-8"))
        assert document["version"] == CORRECTIONS_VERSION
        assert document["count"] == len(document["cases"]) == 1
        assert document["seeded_from"]
        [reloaded] = [CorrectionCase.from_dict(case) for case in document["cases"]]
        assert reloaded.field == "unit_price"

    def test_a_dry_run_reports_the_case_and_writes_no_file(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task, quote, unit_price="1.2345")

        report = drain(db_session, path=golden_file, write=False)
        assert len(report.added) == 1
        assert not report.written
        assert not golden_file.exists()
        assert "nothing was written" in "\n".join(report.render())


# ==================================================== duplicates and supersession


class TestADuplicateCorrectionDoesNotCreateASecondCase:
    """plan.md Prompt 39: "a duplicate correction does not create a second case"."""

    def test_the_same_correction_under_a_different_reviewer_is_still_one_case(
        self, golden_file: Path
    ) -> None:
        # The content hash is over the correction's *meaning* — document, line,
        # field, value — and not over who typed it or when. Two reviewers making
        # the same fix have made one correction.
        first = _a_case(reviewer="ada", correction_id="c1", corrected_at="2026-01-05T09:00:00")
        second = _a_case(reviewer="grace", correction_id="c2", corrected_at="2026-02-01T09:00:00")
        assert first.content_hash == second.content_hash

        append([first], path=golden_file, write=True)
        report = append([second], path=golden_file, write=True)

        assert report.added == ()
        assert len(report.duplicates) == 1
        assert len(_cases_in(golden_file)) == 1

    def test_a_different_value_in_the_same_cell_supersedes_rather_than_duplicating(
        self, golden_file: Path
    ) -> None:
        """The poison case. Two truths for one cell is worse than no case at all."""
        first = _a_case(corrected_value="1.2345", corrected_at="2026-01-05T09:00:00")
        second = _a_case(corrected_value="0.7500", corrected_at="2026-02-01T09:00:00")
        assert first.content_hash != second.content_hash
        assert first.field_key == second.field_key

        append([first], path=golden_file, write=True)
        report = append([second], path=golden_file, write=True)

        assert len(report.added) == 1
        assert len(report.superseded) == 1
        [case] = _cases_in(golden_file)
        assert case["corrected_value"] == "0.7500"
        assert case["supersedes"] == [first.content_hash]

    def test_two_corrections_to_one_cell_in_one_batch_collapse_to_the_later(self) -> None:
        first = _a_case(corrected_value="1.2345", corrected_at="2026-01-05T09:00:00")
        second = _a_case(corrected_value="0.7500", corrected_at="2026-01-05T09:05:00")

        collapsed = collapse([first, second])

        assert [case.corrected_value for case in collapsed.kept] == ["0.7500"]
        assert collapsed.replaced == ((first, second),)
        assert collapsed.duplicates == ()

    def test_the_chain_is_ordered_by_its_values_and_not_by_its_timestamps(self) -> None:
        """``correction.created_at`` is the transaction timestamp, so two rows
        written in one transaction share it exactly and the tie breaks on a
        random UUID. The values carry the order instead: each link records the
        previous link's answer as the value it replaced."""
        head = _a_case(agent_value=None, corrected_value="9.9900")
        tail = _a_case(agent_value="9.9900", corrected_value="1.2345")

        assert order_chain([tail, head]) == [head, tail]
        # And the surviving case is the tail's answer with the head's provenance.
        [surviving] = collapse([tail, head]).kept
        assert surviving.corrected_value == "1.2345"
        assert surviving.agent_value is None

    def test_an_ambiguous_chain_is_left_in_the_order_it_arrived(self) -> None:
        # Two corrections that do not link. Guessing which is later would decide
        # which of two contradictory values becomes ground truth.
        left = _a_case(agent_value="0.9900", corrected_value="1.2345")
        right = _a_case(agent_value="0.9900", corrected_value="0.7500")
        assert order_chain([left, right]) == [left, right]
        assert order_chain([right, left]) == [right, left]

    def test_provenance_inheritance_recomputes_the_failure_across_the_chain(self) -> None:
        head = _a_case(agent_value=None, corrected_value="9.9900")
        tail = _a_case(agent_value="9.9900", corrected_value="1.2345")

        surviving = inherit_provenance(head, tail)

        assert surviving.corrected_value == "1.2345"
        assert surviving.failure == classify(head.agent_value, tail.corrected_value)
        assert surviving.agent_confidence == head.agent_confidence
        assert surviving.match_tier == head.match_tier
        assert surviving.content_hash == tail.content_hash

    def test_a_different_field_of_the_same_line_is_a_separate_case(self, golden_file: Path) -> None:
        price = _a_case(field="unit_price")
        currency = _a_case(field="currency", corrected_value="USD")

        report = append([price, currency], path=golden_file, write=True)

        assert len(report.added) == 2
        assert len(_cases_in(golden_file)) == 2

    def test_the_same_correction_reached_twice_through_the_endpoint_is_one_case(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        """Two quotations, the same document, the same fix. One case.

        The realistic shape of a duplicate is not a double-click: it is the same
        supplier document arriving twice, or a corpus replayed into a fresh
        database, and both produce two ``correction`` rows with different ids
        that mean one thing.
        """
        quote_a, task_a = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task_a, quote_a, unit_price="1.2345", reviewer="ada")
        quote_b, task_b = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task_b, quote_b, unit_price="1.2345", reviewer="grace")

        db_session.expire_all()
        assert len(_rows(db_session)) == 2

        report = drain(db_session, path=golden_file, write=True)
        assert len(report.added) == 1
        assert len(report.duplicates) == 1
        assert len(_cases_in(golden_file)) == 1


# ============================================ the guard: only once RESOLVED


class TestACaseIsNotAppendedWhileItsReviewTaskIsOpen:
    """plan.md Prompt 39: "a case is not appended while its review task is still open"."""

    def test_a_correction_that_leaves_the_task_pending_is_held_back(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        quote, task = _escalate_on_round_budget(db_session, settings, line=STILL_INCOMPLETE_LINE)
        _correct(client, task, quote, unit_price="1.2345", reviewer="ada")

        db_session.expire_all()
        assert task.status == ReviewStatus.PENDING.value
        assert len(_rows(db_session)) == 1, "the correction row exists; only the case is withheld"

        report = drain(db_session, path=golden_file, write=True)

        assert report.added == ()
        assert report.total_cases == 0
        assert not golden_file.exists()
        assert report.not_ready == ((str(task.id), ReviewStatus.PENDING.value),)
        assert "not RESOLVED" in "\n".join(report.render())

    def test_resolving_the_task_releases_every_correction_made_under_it(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        """And this is why the guard is not merely a filter on the newest row.

        The reviewer fixes the price, the quotation is still incomplete, the task
        stays open. They come back and fix the shelf life, and *that* is what
        closes it. Both corrections are true and both become cases — but neither
        of them was true until the task resolved.
        """
        quote, task = _escalate_on_round_budget(db_session, settings, line=STILL_INCOMPLETE_LINE)
        _correct(client, task, quote, unit_price="1.2345", reviewer="ada")
        assert drain(db_session, path=golden_file, write=True).added == ()

        db_session.expire_all()
        _correct(client, task, quote, unit_price="1.2345", shelf_life_months="36", reviewer="ada")
        db_session.expire_all()
        assert task.status == ReviewStatus.RESOLVED.value

        report = drain(db_session, path=golden_file, write=True)

        assert {case.field for case in report.added} == {"unit_price", "shelf_life_months"}
        assert len(_cases_in(golden_file)) == 2

    def test_a_correction_that_is_itself_later_corrected_never_reaches_the_set(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        """plan.md's stated worry, run end to end.

        The reviewer types the wrong price first. The task stays open, so nothing
        is appended. They type the right one, the quotation completes, the task
        resolves — and the set gains **one** case, carrying the value that was
        actually right. The wrong one is recorded as superseded rather than
        silently dropped, because a set that quietly discards evidence is a set
        nobody can audit.
        """
        quote, task = _escalate_on_round_budget(db_session, settings, line=STILL_INCOMPLETE_LINE)
        _correct(client, task, quote, unit_price="9.9900", reviewer="ada")
        assert drain(db_session, path=golden_file, write=True).added == ()

        db_session.expire_all()
        _correct(client, task, quote, unit_price="1.2345", shelf_life_months="36", reviewer="ada")

        report = drain(db_session, path=golden_file, write=True)

        [price] = [case for case in report.added if case.field == "unit_price"]
        assert price.corrected_value == "1.2345"
        assert len(report.superseded) == 1
        assert "9.9900" not in golden_file.read_text(encoding="utf-8")

        # And the surviving case describes the AGENT's failure, not the
        # reviewer's typo. The second correction row says the previous value was
        # '9.9900' at confidence 1.000 — the reviewer's own — and a case built
        # from it at face value would report the agent as confidently wrong
        # about a value it never produced. See ``inherit_provenance``.
        assert price.agent_value is None
        assert price.agent_confidence is None
        assert price.failure == MISSED
        assert price.confidently_wrong is False

    def test_a_dismissed_task_stays_invisible(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        # A dismissal is a reviewer declining to stand behind the task. Freezing
        # what was typed under it as ground truth would be this project
        # asserting something no human ever asserted.
        quote, task = _escalate_on_round_budget(db_session, settings, line=STILL_INCOMPLETE_LINE)
        _correct(client, task, quote, unit_price="1.2345", reviewer="ada")
        db_session.expire_all()
        task.status = ReviewStatus.DISMISSED.value
        db_session.flush()

        report = drain(db_session, path=golden_file, write=True)

        assert report.added == ()
        assert report.not_ready == ((str(task.id), ReviewStatus.DISMISSED.value),)

    def test_the_queue_query_returns_only_resolved_tasks(
        self, client: TestClient, db_session: Session, settings: Settings
    ) -> None:
        quote_open, task_open = _escalate_on_round_budget(
            db_session, settings, line=STILL_INCOMPLETE_LINE
        )
        _correct(client, task_open, quote_open, unit_price="1.2345")
        quote_done, task_done = _escalate_on_round_budget(db_session, settings, line=PRICELESS_LINE)
        _correct(client, task_done, quote_done, unit_price="1.2345")
        db_session.expire_all()

        ready = pending_corrections(db_session, include_open=False)
        everything = pending_corrections(db_session, include_open=True)

        assert {queued.task.id for queued in ready} == {task_done.id}
        assert {queued.task.id for queued in everything} == {task_open.id, task_done.id}
        assert all(queued.ready for queued in ready)


# ================================================================== the CI gate


class TestTheCIGateFailsOnAnInjectedRegressionAndNamesTheMetric:
    """plan.md Prompt 39: "CI fails on an injected regression and names the metric".

    The workflow file is not asserted to *exist* and left there. The command it
    runs is read out of the YAML and then executed against a corrupted copy of
    the golden tree, so this class fails if somebody edits the workflow to run
    something that no longer gates.
    """

    @staticmethod
    def _steps() -> list[dict[str, Any]]:
        document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        steps: list[dict[str, Any]] = document["jobs"]["eval"]["steps"]
        return steps

    @staticmethod
    def _commands() -> list[str]:
        return [
            str(step["run"])
            for step in TestTheCIGateFailsOnAnInjectedRegressionAndNamesTheMetric._steps()
            if "run" in step
        ]

    def test_the_workflow_runs_the_gate_after_the_tests(self) -> None:
        commands = self._commands()
        gate = next(index for index, run in enumerate(commands) if "eval.run_eval" in run)
        tests = next(index for index, run in enumerate(commands) if run.startswith("pytest"))
        assert tests < gate, "the gate must not report a number a red harness produced"
        assert "--check" in commands[gate]

    def test_the_workflow_can_never_record_and_never_writes_the_golden_set(self) -> None:
        document = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
        assert document["env"]["LLM__MODE"] == "replay"
        text = WORKFLOW.read_text(encoding="utf-8")
        assert "LLM__MODE: record" not in text
        assert "append_golden --write" not in text
        # The drain runs in CI, but only to report. A job that appended cases
        # would grow the committed set from a throwaway database nobody read.
        assert any("append_golden" in run for run in self._commands())

    async def test_the_gate_command_exits_non_zero_and_names_the_regressed_metric(
        self, golden_copy: Path, tmp_path: Path
    ) -> None:
        baseline = tmp_path / "baseline.json"
        clean = await run_harness(
            ["--no-database", "--limit", "6", "--commit", "--yes"],
            golden_root=golden_copy,
            baseline=baseline,
        )
        assert clean.exit_code == 0

        # A ground-truth value the extractor demonstrably reads correctly today,
        # moved. Both precision and recall must fall: the field is asserted and
        # now disagrees rather than merely being absent.
        path = golden_copy / "extraction" / "cases.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["cases"][0]["truth"]["lines"][0]["unit_price"] = "424242.0000"
        path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")

        regressed = await run_harness(
            # The flag the workflow passes, verbatim.
            ["--no-database", "--limit", "6", "--check"],
            golden_root=golden_copy,
            baseline=baseline,
        )

        assert regressed.exit_code == 1
        assert "REGRESSION in" in regressed.stdout
        named = {comparison.key for comparison in regressed.regressions}
        assert "golden.extraction.f1" in named
        assert "golden.extraction.precision" in named
        # Named in the log, not merely in the return value: a CI log is the only
        # thing most people will ever read.
        for key in named:
            assert key in regressed.stdout

    def test_the_confidently_wrong_rate_is_a_gated_metric_in_the_committed_baseline(
        self,
    ) -> None:
        """spec §10.4 names two metrics that fail the build. This is the second.

        It is only produced by a full run with a database, so this asserts the
        committed baseline still carries it as a gate rather than re-running the
        pipeline for the third time in one suite.
        """
        baseline = json.loads(
            (REPO_ROOT / "eval" / "baselines" / "eval.json").read_text(encoding="utf-8")
        )
        gated = {key for key, entry in baseline["metrics"].items() if entry["gate"]}
        assert "metrics.confidently_wrong_rate" in gated
        assert {"golden.extraction.f1", "golden.extraction.precision"} <= gated


# ======================================================= the holdout, and the corpus


class TestTheHoldoutCannotEnterTheGoldenSet:
    """The single most important refusal in this module."""

    def test_a_correction_against_a_holdout_document_is_refused(
        self, db_session: Session, settings: Settings
    ) -> None:
        holdout = next(iter(sorted((CORPUS_ROOT / "holdout").glob("*.txt"))), None)
        assert holdout is not None, "the holdout corpus is committed"
        quote = _quote(db_session, line=PRICELESS_LINE)
        quote.source_uri = str(holdout)
        db_session.flush()

        with pytest.raises(HoldoutTouchedError, match="holdout"):
            source_ref(quote)

    def test_the_committed_corrections_file_names_no_holdout_document(self) -> None:
        path = corrections_path()
        if not path.is_file():
            pytest.skip("no corrections have been appended yet")
        assert "holdout" not in path.read_text(encoding="utf-8").lower()

    def test_an_absent_corrections_file_loads_as_an_empty_set(self, tmp_path: Path) -> None:
        # Unlike the four generated sets, this one legitimately does not exist
        # until a reviewer has corrected something. A fresh checkout must not
        # raise on that.
        (tmp_path / "extraction").mkdir()
        assert load_correction_cases(root=tmp_path) == ()

    def test_a_train_document_is_referenced_by_path_and_digest_not_copied(
        self, db_session: Session
    ) -> None:
        case = load_extraction_cases()[0]
        quote = _quote(db_session, line=PRICELESS_LINE)
        quote.source_uri = str(CORPUS_ROOT / case.source_path)
        db_session.flush()

        reference = source_ref(quote)

        assert reference.path == case.source_path
        assert reference.sha256 == case.source_sha256
        assert reference.digest_of == "file"
        # Referenced, not copied. A second copy of ninety documents is a second
        # thing that can drift from the first.
        assert reference.text is None


# =========================================================== the pieces, on their own


class TestTheContentHash:
    def test_it_ignores_who_corrected_and_when(self) -> None:
        assert _a_case(reviewer="ada").content_hash == _a_case(reviewer="grace").content_hash

    @pytest.mark.parametrize(
        ("key", "value"),
        [
            ("source_sha256", "b" * 64),
            ("line_no", 2),
            ("field", "currency"),
            ("corrected_value", "9.9900"),
        ],
    )
    def test_every_part_of_the_correction_changes_it(self, key: str, value: Any) -> None:
        assert _a_case().content_hash != _a_case(**{key: value}).content_hash

    def test_the_cell_key_ignores_the_value_and_nothing_else(self) -> None:
        assert _a_case().field_key == _a_case(corrected_value="0.0100").field_key
        assert _a_case().field_key != _a_case(field="currency").field_key
        assert _a_case().field_key != _a_case(line_no=2).field_key


class TestTheFailureClassification:
    @pytest.mark.parametrize(
        ("agent", "corrected", "expected"),
        [
            (None, "1.2345", MISSED),
            ("0.9900", "1.2345", WRONG),
            ("0.9900", None, HALLUCINATED),
        ],
    )
    def test_the_pair_of_values_names_the_failure(
        self, agent: Any, corrected: Any, expected: str
    ) -> None:
        assert classify(agent, corrected) == expected

    def test_clearing_a_value_the_document_never_stated_is_recorded_as_a_hallucination(
        self, client: TestClient, db_session: Session, settings: Settings, golden_file: Path
    ) -> None:
        # The reviewer empties the cell: the extractor produced a lead time the
        # document does not state. That is the failure the whole confidence
        # scale exists to catch, and it must not be filed as "wrong value".
        # ``lead_time_days`` is not a required field (spec §3.5 names it
        # optional), so clearing it does not reopen the quotation; the shelf
        # life supplied alongside is what closes the task.
        quote, task = _escalate_on_round_budget(db_session, settings, line=SHELFLESS_LINE)
        _correct(client, task, quote, lead_time_days="", shelf_life_months="36", reviewer="ada")

        cases = drain(db_session, path=golden_file, write=True).added
        [case] = [item for item in cases if item.field == "lead_time_days"]
        assert case.failure == HALLUCINATED
        assert case.corrected_value is None
        assert case.agent_value == 45


class TestTheReport:
    def test_it_accounts_for_every_case_it_was_given(self, golden_file: Path) -> None:
        first = _a_case(corrected_value="1.2345", corrected_at="2026-01-05T09:00:00")
        superseding = _a_case(corrected_value="0.7500", corrected_at="2026-02-01T09:00:00")
        other = _a_case(field="currency", corrected_value="USD")
        append([first], path=golden_file, write=True)

        report = append([first, superseding, other], path=golden_file, write=True)

        assert len(report.added) == 2  # the superseding price, and the currency
        assert len(report.superseded) == 1
        assert len(report.duplicates) == 0
        assert report.total_cases == 2
        rendered = "\n".join(report.render())
        assert "appended           2" in rendered
        assert "superseded         1" in rendered

    def test_an_empty_report_is_not_a_change(self) -> None:
        assert AppendReport().changed is False

    def test_a_file_written_by_a_future_version_is_refused_rather_than_rewritten(
        self, golden_file: Path
    ) -> None:
        write_document([_a_case()], path=golden_file)
        document = json.loads(golden_file.read_text(encoding="utf-8"))
        document["version"] = CORRECTIONS_VERSION + 1
        golden_file.write_text(json.dumps(document), encoding="utf-8")

        with pytest.raises(ValueError, match="version"):
            append([_a_case(field="currency")], path=golden_file, write=True)


# ============================================================ scoring the new cases


class TestTheSetIsScorable:
    """A regression case nobody can score is a case that does nothing.

    Both tests re-extract a **committed train document** through the replayed
    fixtures, which is what a later run would do, so a case built by this module
    is shown to be answerable rather than merely well-formed.
    """

    @staticmethod
    def _case_from_train(field: str, value: Any) -> CorrectionCase:
        golden = next(case for case in load_extraction_cases() if case.source_path.endswith(".txt"))
        digest = content_hash(
            source_sha256=golden.source_sha256,
            line_no=1,
            field=field,
            corrected_value=value,
        )
        return CorrectionCase(
            content_hash=digest,
            case_id=f"correction_{digest[:12]}",
            field_key=field_key(source_sha256=golden.source_sha256, line_no=1, field=field),
            source_path=golden.source_path,
            source_sha256=golden.source_sha256,
            source_digest_of="file",
            source_text=None,
            source_type=golden.source_type,
            quote_ref=Path(golden.source_path).name,
            supplier=None,
            line_no=1,
            field=field,
            corrected_value=value,
            agent_value=None,
            agent_confidence=None,
            match_tier=None,
            failure=MISSED,
            confidently_wrong=False,
            reviewer="ada",
            review_task_id="task-1",
            review_task_reason="low_confidence",
            correction_id="correction-1",
            corrected_at="2026-01-05T09:00:00+00:00",
            supersedes=(),
        )

    async def test_a_case_whose_value_the_extractor_now_produces_agrees(
        self, settings: Settings
    ) -> None:
        golden = next(case for case in load_extraction_cases() if case.source_path.endswith(".txt"))
        quantity = golden.truth["lines"][0]["quantity"]
        case = self._case_from_train("quantity", quantity)

        result = await score_correction_cases([case], llm=build_llm_client(settings))

        assert result.scored == 1
        assert result.agreed == 1
        assert result.agreement == 1
        assert result.skipped == ()

    async def test_a_case_the_extractor_still_gets_wrong_is_named(self, settings: Settings) -> None:
        case = self._case_from_train("quantity", 424242)

        result = await score_correction_cases([case], llm=build_llm_client(settings))

        assert result.scored == 1
        assert result.agreed == 0
        assert len(result.still_wrong) == 1
        assert "quantity" in result.still_wrong[0]

    async def test_a_case_whose_document_is_not_in_this_checkout_is_skipped_by_name(
        self, settings: Settings
    ) -> None:
        # The realistic shape of a production case: the document lives wherever
        # the quotation arrived from. It is skipped and named, never scored
        # against nothing and never dispatched to a model to find out.
        case = _a_case()
        result = await score_correction_cases([case], llm=build_llm_client(settings))
        assert result.scored == 0
        assert result.skipped == ((case.case_id, "the source document is not in this checkout"),)


class TestTheGoldenTreeIsUndisturbed:
    def test_the_generated_extraction_set_is_not_where_corrections_go(self) -> None:
        """``eval.golden.build`` rebuilds ``cases.json`` from the manifest and a
        test asserts the committed file is byte-identical to what it produces. A
        correction appended in there would be deleted by the next regeneration,
        silently, with the regeneration looking correct."""
        assert corrections_path().name == "corrections.json"
        assert corrections_path().parent == GOLDEN_ROOT / "extraction"
        cases = json.loads((GOLDEN_ROOT / "extraction" / "cases.json").read_text(encoding="utf-8"))
        assert cases["seeded_from"].startswith("fixtures/quotes/manifest.json")
        assert all("correction" not in case for case in cases["cases"][0])

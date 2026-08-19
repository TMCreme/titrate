#!/usr/bin/env python3
"""The demo — plan.md Prompt 40 item 1, spec §14's recording.

One command, one seeded world, one narrated timeline on virtual time. Every
model response it needs is a committed fixture: **the demo dispatches no model
call and cannot**, because the only client it constructs is ``ReplayLLMClient``
(``llm.mode=replay`` imports no provider SDK and opens no socket) and the
supplier is ``SupplierSimulator(llm=None)``, whose every structural decision is
seeded RNG. ``BudgetLedger.spent()`` is read before and after and printed; it
has never moved.

--------------------------------------------------------------------------
WHY THIS IS THREE THREADS AND NOT ONE — read this before reading the output
--------------------------------------------------------------------------

plan.md Prompt 40 asks for one supplier that (a) answers only part of what it
was asked so the agent chases again, (b) then revises a price it had already
quoted so the agent escalates ``CONTRADICTORY_VALUE``, and (c) is finally
unstuck by a reviewer correction that re-enters the loop and reaches ``ACCEPT``.

No supplier in this project can do all three, and every reason is structural
rather than accidental:

1.  **(a) and (b) are different rows of the persona table.**
    ``simulation/personas.py`` gives ``partial`` ``fields_per_round=1`` and
    ``contradicts=False``; ``contradictory`` gets ``contradicts=True`` and
    ``fields_per_round=None`` — it answers everything at once, so it leaves no
    second chase to make. A supplier row carries exactly one persona
    (``supplier.persona``, a CHECK-constrained column seeded from the corpus
    manifest), and revising a price is the only thing ``contradicts`` does. So
    "makes partial progress" and "revises a price" cannot be the same supplier
    without inventing a persona this project's spec does not have.

2.  **(b) and (c) exclude each other in the risk layer.** A revised price
    becomes a **blocking** ``PRICE_REVISED_MID_THREAD`` finding, synthesised by
    ``AgentExecutor._reevaluate_risk`` because the merge deliberately does not
    overwrite the contradicted value. A correction then clears it — and an
    evaluation that finds *nothing* writes no rows, so
    ``state_builder._latest_risk_report``, which reconstructs the current report
    as the rows carrying the newest ``created_at_virtual``, still reads the
    superseded finding and the loop is not handed back. That is the open seam
    WAVE_7_REPORT §9 documents with its fix named, and two tests assert the
    current honest behaviour and say in their docstrings that they invert when
    it lands. Consequently a correction can only reach ``ACCEPT`` on a quotation
    that has **never** had a risk finding.

3.  **(c) additionally needs every line matched at tier ``exact``.** A line's
    confidence is the *minimum* of its match score and its required fields'
    scores (``decision/confidence.py``), and a tier-``llm`` match is worth
    ``0.60`` for ever — no correction can lift it past ``auto_accept_min`` 0.85.
    Across the 90-quote train split exactly **one** escalation satisfies all of
    that, and its supplier is ``silent``: it is thread 3 below.

So the demo runs the three real threads that between them are plan.md's arc,
each a genuine replay of committed fixtures, and prints a ``DIVERGENCE`` line at
every point where a thread stands in for a beat it cannot produce. Nothing is
staged: every status, finding, price and escalation reason below is read back
out of PostgreSQL after the code that owns it wrote it.

``--scenario partial`` — the closest *single* arc to plan.md's — runs thread 1
alone; ``contradiction`` and ``resolution`` run threads 2 and 3.

--------------------------------------------------------------------------
DETERMINISM
--------------------------------------------------------------------------

**stdout is byte-identical between runs and stderr is not.** Everything that
cannot be reproduced — row ids, wall-clock seconds, structlog's alert and
warning lines — goes to stderr; the narrated timeline on stdout carries virtual
timestamps only. ``tests/test_demo.py`` diffs two runs' stdout.

The URLs a reviewer needs (``/review/<task_id>`` and friends) contain row ids
and are therefore on stderr too. Run with ``--commit`` and those rows survive
for ``make serve``; by default the whole demo lives inside one transaction that
is rolled back, so it is repeatable against a real database without leaving
anything behind.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, TextIO, cast
from uuid import UUID

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:  # run straight from a checkout
    sys.path.insert(0, str(REPO_ROOT / "src"))

import httpx  # noqa: E402
import structlog  # noqa: E402
from fastapi import FastAPI  # noqa: E402
from sqlalchemy import create_engine, func, inspect, select  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from titrate.decision.agent_types import Chase  # noqa: E402
from titrate.decision.risk.finding_model import RiskFindingRow  # noqa: E402
from titrate.domain.agent_run_model import AgentRun  # noqa: E402
from titrate.domain.alert_model import AlertRow  # noqa: E402
from titrate.domain.correction_model import Correction  # noqa: E402
from titrate.domain.enums import QuoteStatus  # noqa: E402
from titrate.domain.events_model import QuoteEvent, QuoteEventType  # noqa: E402
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine  # noqa: E402
from titrate.domain.offer_model import Offer  # noqa: E402
from titrate.domain.seed import seed_all  # noqa: E402
from titrate.domain.task_models import ApprovalStatus, ApprovalTask, ReviewTask  # noqa: E402
from titrate.enrichment.matching.cascade import MatchingCascade  # noqa: E402
from titrate.infra.clock import Clock, VirtualClock, get_clock  # noqa: E402
from titrate.infra.config import Settings, get_settings, load_settings  # noqa: E402
from titrate.infra.db import get_session  # noqa: E402
from titrate.infra.llm.base import LLMClient  # noqa: E402
from titrate.infra.llm.budget import BudgetLedger  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402
from titrate.main import create_app  # noqa: E402
from titrate.orchestration.dispatch import (  # noqa: E402
    ApprovedChaseSource,
    LoggingTransport,
    approve_and_dispatch,
)
from titrate.orchestration.pipeline import (  # noqa: E402
    build_executor,
    build_matching_cascade,
    build_scheduler,
    process_quote,
)
from titrate.orchestration.scheduler import WakeOutcome  # noqa: E402
from titrate.simulation.simulator import SupplierSimulator  # noqa: E402

CONFIG_FILE: Final = REPO_ROOT / "config" / "default.yaml"
CORPUS_ROOT: Final = REPO_ROOT / "fixtures" / "quotes"

#: The instant the simulated world starts, shared with ``scripts/run_corpus.py``
#: and ``tests/fixtures_db.py`` so a demo, a corpus run and the suite place the
#: same quotation on the same day. Every thread starts its own
#: :class:`VirtualClock` here, so the three timelines read against each other
#: rather than against whatever instant the previous thread left behind.
VIRTUAL_EPOCH: Final = datetime(2026, 1, 5, 9, 0, 0, tzinfo=UTC)

#: How many wakes one thread may be driven through before the demo gives up.
#: ``agent.rounds_budget`` is 3 and the time budget caps the last wake, so this
#: is already generous; a cap that is hit is reported rather than swallowed,
#: for :mod:`titrate.orchestration.demo_driver`'s reason — a demo that hangs
#: takes the whole run with it, and in CI it takes the build.
MAX_WAKES: Final = 8

_TIME_WIDTH: Final = 18
_BEAT_WIDTH: Final = 20
_RULE: Final = "-" * 78


class Beat(StrEnum):
    """The stages of the narrated timeline.

    A closed vocabulary rather than log prose, because ``tests/test_demo.py``
    asserts that **every stage was reached** and an assertion on a substring of
    a sentence is an assertion about wording. Each member is emitted by exactly
    one place below, immediately after the fact it names has been read back out
    of the database.
    """

    QUOTE_ARRIVED = "QUOTE ARRIVED"
    EXTRACTED = "EXTRACTED"
    MATCHED = "MATCHED"
    RISK_EVALUATED = "RISK"
    CHASE_DECIDED = "DECISION CHASE"
    DRAFT_QUEUED = "DRAFT QUEUED"
    DRAFT_APPROVED = "APPROVED"
    CHASE_DISPATCHED = "CHASE SENT"
    CLOCK_ADVANCED = "CLOCK ADVANCED"
    SUPPLIER_REPLIED = "SUPPLIER REPLIED"
    SUPPLIER_SILENT = "SUPPLIER SILENT"
    MERGE_PARTIAL_PROGRESS = "MERGE PROGRESS"
    MERGE_NO_PROGRESS = "MERGE NO PROGRESS"
    CONTRADICTION_RECORDED = "CONTRADICTION"
    CHASED_AGAIN = "CHASED AGAIN"
    ESCALATED = "ESCALATED"
    REVIEWER_CORRECTED = "CORRECTION"
    ALERT_RAISED = "ALERT"
    LOOP_REENTERED = "LOOP RE-ENTERED"
    LOOP_HELD = "LOOP HELD"
    ACCEPTED = "ACCEPTED"
    OFFERS_WRITTEN = "OFFERS WRITTEN"
    DIVERGENCE = "DIVERGENCE"


@dataclass(frozen=True, slots=True)
class BeatRecord:
    """One narrated beat, as a caller (or a test) reads it rather than as prose."""

    scenario: str
    beat: Beat
    at_virtual: datetime
    detail: str


@dataclass(frozen=True, slots=True)
class ReviewerEdit:
    """One cell a reviewer types into the correction form, and where it came from.

    ``why`` is narrated. A demo that typed a value without saying where a person
    would have got it has quietly invented data, and the whole point of the
    correction beat is that the value came from somewhere a human could read.
    """

    line_no: int
    field: str
    value: str
    why: str


@dataclass(frozen=True, slots=True)
class Scenario:
    """One thread: a real quotation, the reviewer's act, and what it stands for."""

    key: str
    path: str
    headline: str
    covers: str
    #: Which review task the reviewer opens, by ``reason_code``. A quotation can
    #: carry two open tasks — a contradiction and the blocking finding it caused
    #: — and which one a reviewer works is part of the scenario.
    task_reason: str
    edits: tuple[ReviewerEdit, ...]
    expected_beats: frozenset[Beat]
    #: plan.md beats this thread cannot produce, and the structural reason. Each
    #: is narrated in place as a ``DIVERGENCE`` beat.
    divergences: tuple[str, ...]


SCENARIOS: Final[Mapping[str, Scenario]] = {
    "partial": Scenario(
        key="partial",
        path="train/quote_051.txt",
        headline="the partial supplier - two chases, real progress each time",
        covers="plan.md beats 1-6 and 10; spec §14 'quote in -> ... -> partial reply -> merge'",
        task_reason="risk_blocking",
        edits=(
            ReviewerEdit(
                line_no=1,
                field="dosage_form",
                value="injection",
                why=(
                    "the one field the supplier never got round to. The cascade resolved "
                    "line 1 to a catalogue product whose form is stated there, so a "
                    "reviewer reads it off the match rather than guessing"
                ),
            ),
        ),
        expected_beats=frozenset(
            {
                Beat.QUOTE_ARRIVED,
                Beat.EXTRACTED,
                Beat.MATCHED,
                Beat.RISK_EVALUATED,
                Beat.CHASE_DECIDED,
                Beat.DRAFT_QUEUED,
                Beat.DRAFT_APPROVED,
                Beat.CHASE_DISPATCHED,
                Beat.CLOCK_ADVANCED,
                Beat.SUPPLIER_REPLIED,
                Beat.MERGE_PARTIAL_PROGRESS,
                Beat.CHASED_AGAIN,
                Beat.ESCALATED,
                Beat.REVIEWER_CORRECTED,
                Beat.LOOP_HELD,
                Beat.DIVERGENCE,
            }
        ),
        divergences=(
            "plan.md beats 7-8 - 'the second reply contradicts an earlier price ... the "
            "agent escalates with CONTRADICTORY_VALUE'. This supplier's persona has "
            "contradicts=False (simulation/personas.py), so it cannot revise a price. What "
            "it does instead is finally name one, and the deterministic risk engine stops "
            "the quotation on that. Thread 2 is the contradiction.",
            "plan.md beat 9 - 'a reviewer correction resolves it and the loop re-enters to "
            "ACCEPT'. It does not here, and the refusal is correct rather than a seam: the "
            "reviewer filled the missing field, but the price the supplier finally named is "
            "still outside the trailing band, so the quotation is still a human's. Thread 3 "
            "is the correction that does re-enter.",
        ),
    ),
    "contradiction": Scenario(
        key="contradiction",
        path="train/quote_111.pdf",
        headline="the supplier that moves a price mid-thread - CONTRADICTORY_VALUE",
        covers="plan.md beats 7-8; spec §14 'merge -> escalation'",
        task_reason="contradictory_value",
        edits=(
            ReviewerEdit(
                line_no=1,
                field="unit_price",
                value="0.2034",
                why=(
                    "the reviewer decides which of the two prices stands. The agent never "
                    "chooses: spec §4.6 keeps both and overwrites neither, which is why "
                    "this correction is a commercial decision and not a data fix"
                ),
            ),
        ),
        expected_beats=frozenset(
            {
                Beat.QUOTE_ARRIVED,
                Beat.EXTRACTED,
                Beat.MATCHED,
                Beat.RISK_EVALUATED,
                Beat.CHASE_DECIDED,
                Beat.DRAFT_QUEUED,
                Beat.DRAFT_APPROVED,
                Beat.CHASE_DISPATCHED,
                Beat.CLOCK_ADVANCED,
                Beat.SUPPLIER_REPLIED,
                Beat.CONTRADICTION_RECORDED,
                Beat.ESCALATED,
                Beat.REVIEWER_CORRECTED,
                Beat.ALERT_RAISED,
                Beat.LOOP_HELD,
                Beat.DIVERGENCE,
            }
        ),
        divergences=(
            "plan.md beats 5-6 - 'the supplier replies with one of the two fields ... merge "
            "records partial progress; the agent chases again'. This persona has "
            "fields_per_round=None: it answers everything asked in one reply, so there is no "
            "second chase to make. Thread 1 is the partial progress.",
            "plan.md beat 9 - 'the loop re-enters to ACCEPT'. It cannot here, and this one "
            "IS the open seam: the correction clears the last risk finding, the fresh "
            "evaluation is empty, an empty evaluation writes no risk_finding rows, and "
            "state_builder._latest_risk_report therefore still reads the superseded "
            "finding. WAVE_7_REPORT §9 names the fix. Thread 3 avoids it by being a "
            "quotation that never had a risk finding at all.",
        ),
    ),
    "resolution": Scenario(
        key="resolution",
        path="train/quote_066.pdf",
        headline="the correction that unsticks a quotation - and writes the offers",
        covers="plan.md beat 9; spec §14 'correction -> resolution'",
        task_reason="round_budget_exhausted",
        edits=(
            ReviewerEdit(
                line_no=1,
                field="inn",
                value="alteplase",
                why="'Actilyse' is a brand name; a person knows the molecule, no tier did",
            ),
            ReviewerEdit(
                line_no=2,
                field="inn",
                value="hyoscine butylbromide",
                why="the document misspells it 'butylbromida', which is why no tier resolved it",
            ),
        ),
        expected_beats=frozenset(
            {
                Beat.QUOTE_ARRIVED,
                Beat.EXTRACTED,
                Beat.MATCHED,
                Beat.RISK_EVALUATED,
                Beat.CHASE_DECIDED,
                Beat.DRAFT_QUEUED,
                Beat.DRAFT_APPROVED,
                Beat.CHASE_DISPATCHED,
                Beat.CLOCK_ADVANCED,
                Beat.SUPPLIER_SILENT,
                Beat.CHASED_AGAIN,
                Beat.ESCALATED,
                Beat.REVIEWER_CORRECTED,
                Beat.LOOP_REENTERED,
                Beat.ACCEPTED,
                Beat.OFFERS_WRITTEN,
                Beat.DIVERGENCE,
            }
        ),
        divergences=(
            "plan.md beats 5-7 - 'the supplier replies ... merge records partial progress ... "
            "the second reply contradicts an earlier price'. This supplier never answers at "
            "all (persona `silent`, silence_rounds=3), which is why the agent runs its round "
            "budget out. It is the only escalation in the 90-quote train split that a "
            "reviewer correction can turn into an accepted offer - see the header of "
            "scripts/demo.py for why it is the only one.",
        ),
    ),
}

DEFAULT_ORDER: Final = ("partial", "contradiction", "resolution")


# --------------------------------------------------------------------- narration


class Narrator:
    """Writes the timeline to stdout and remembers the beats for a caller.

    Two streams, deliberately. ``out`` takes the reproducible timeline; ``aside``
    takes everything carrying a row id or a wall-clock reading. Keeping them
    apart is what lets ``tests/test_demo.py`` diff two runs byte for byte instead
    of diffing them modulo a regular expression, which is a test that stops
    noticing the thing it was written to notice.
    """

    __slots__ = ("_aside", "_out", "_scenario", "beats")

    def __init__(self, out: TextIO, aside: TextIO) -> None:
        self._out = out
        self._aside = aside
        self._scenario = "-"
        self.beats: list[BeatRecord] = []

    def scenario(self, name: str) -> None:
        self._scenario = name

    def say(self, text: str = "") -> None:
        print(text, file=self._out, flush=True)

    def note(self, text: str) -> None:
        """An aside: ids, URLs, wall clock. Never part of the diffed timeline."""
        print(text, file=self._aside, flush=True)

    def beat(self, beat: Beat, at: datetime, detail: str, *, extra: Iterable[str] = ()) -> None:
        self.beats.append(BeatRecord(self._scenario, beat, at, detail))
        stamp = at.strftime("%Y-%m-%d %H:%M")
        self.say(f"{stamp:<{_TIME_WIDTH}}{beat.value:<{_BEAT_WIDTH}}{detail}")
        pad = " " * (_TIME_WIDTH + _BEAT_WIDTH)
        for line in extra:
            self.say(f"{pad}. {line}")


@dataclass(slots=True)
class DemoTranscript:
    """What one demo run did, for a caller that wants to assert on it."""

    scenarios: tuple[str, ...]
    ledger_before: Decimal
    ledger_after: Decimal
    beats: tuple[BeatRecord, ...] = ()
    wall_seconds: float = 0.0
    quotes: dict[str, UUID] = field(default_factory=dict)
    #: ``scenario key -> the quotation's terminal status``.
    outcomes: dict[str, str] = field(default_factory=dict)
    cap_hit: tuple[str, ...] = ()

    @property
    def spent(self) -> Decimal:
        return self.ledger_after - self.ledger_before

    def reached(self, scenario: str | None = None) -> frozenset[Beat]:
        """Which beats this run actually reached, optionally for one thread."""
        return frozenset(
            record.beat for record in self.beats if scenario is None or record.scenario == scenario
        )


# ------------------------------------------------------------------ small reads


def _quote_of(session: Session, quote_id: UUID) -> Quote:
    quote = session.get(Quote, quote_id)
    if quote is None:  # pragma: no cover - it was created moments ago
        raise RuntimeError(f"quote {quote_id} vanished mid-demo")
    return quote


def _lines(quote: Quote) -> list[QuoteLine]:
    return sorted(quote.lines, key=lambda line: line.line_no)


def _run_of(session: Session, quote_id: UUID) -> AgentRun | None:
    return session.execute(
        select(AgentRun).where(AgentRun.quote_id == quote_id)
    ).scalar_one_or_none()


def _events(session: Session, quote_id: UUID, event_type: QuoteEventType) -> list[QuoteEvent]:
    return list(
        session.execute(
            select(QuoteEvent)
            .where(
                QuoteEvent.quote_id == quote_id,
                QuoteEvent.event_type == event_type.value,
            )
            .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        ).scalars()
    )


def _extraction_cost(session: Session, quote_id: UUID) -> Decimal:
    """What extraction, matching and consensus cost, off the pipeline's own event.

    Read rather than recomputed, for ``scripts/run_corpus.py``'s reason: a second
    derivation here would be a second answer to a spec §10.2 question.
    """
    for payload in session.execute(
        select(QuoteEvent.payload).where(QuoteEvent.quote_id == quote_id)
    ).scalars():
        detail = payload.get("detail") if isinstance(payload, dict) else None
        if isinstance(detail, dict) and "total_cost_usd" in detail:
            return Decimal(str(detail["total_cost_usd"]))
    return Decimal("0")


def _walk_for_matches(node: Any, found: dict[int, float]) -> None:  # noqa: ANN401 - payloads open
    if isinstance(node, Mapping):
        if {"line_no", "tier", "similarity"} <= set(node):
            line_no, similarity = node.get("line_no"), node.get("similarity")
            if isinstance(line_no, int) and isinstance(similarity, int | float):
                found[int(line_no)] = float(similarity)
            return
        for value in node.values():
            _walk_for_matches(value, found)
        return
    if isinstance(node, list | tuple):
        for value in node:
            _walk_for_matches(value, found)


def _similarities(session: Session, quote_id: UUID) -> dict[int, float]:
    """``line_no -> the similarity that resolved it``, found by shape in the trace.

    ``quote_line`` has no column for ``MatchResult.similarity`` (WAVE_4_REPORT
    §7), so the number lives only in the ``EXTRACTED`` transition's payload.
    Found by shape rather than by a path list, exactly as the review UI and the
    correction handler find it: a path stops working the day a payload's layout
    moves, and the failure mode of that is a demo quietly narrating a floor.
    """
    found: dict[int, float] = {}
    for event in session.execute(
        select(QuoteEvent)
        .where(QuoteEvent.quote_id == quote_id)
        # Ordered, so that a payload nesting a second trace of the same line
        # cannot make the narration depend on the order PostgreSQL felt like
        # returning rows in. Nothing re-matches a line today; a demo whose
        # output moved the day something did would be a demo nobody trusted.
        .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
    ).scalars():
        _walk_for_matches(event.payload or {}, found)
    return found


def _catalogue_names(session: Session, lines: Sequence[QuoteLine]) -> dict[int, str]:
    ids = [line.matched_product_id for line in lines if line.matched_product_id is not None]
    if not ids:
        return {}
    products = {
        product.id: product
        for product in session.execute(
            select(CatalogueProduct).where(CatalogueProduct.id.in_(ids))
        ).scalars()
    }
    named: dict[int, str] = {}
    for line in lines:
        product = products.get(line.matched_product_id) if line.matched_product_id else None
        if product is not None:
            named[line.line_no] = f"{product.inn} {product.strength_value}{product.strength_unit}"
    return named


def _fields_phrase(outstanding: Mapping[Any, Iterable[str]]) -> str:
    """``line 1 currency, dosage_form; line 3 inn`` — sorted, so it never reorders."""
    parts = [
        f"line {int(line_no)} " + ", ".join(sorted(names))
        for line_no, names in sorted(outstanding.items(), key=lambda item: int(item[0]))
        if list(names)
    ]
    return "; ".join(parts) if parts else "nothing"


def _hours(delta: timedelta) -> str:
    return f"+{int(delta.total_seconds() // 3600)}h"


def _span(delta: timedelta) -> str:
    """``5 days`` / ``36 hours`` — ``str(timedelta)`` renders ``4 days, 0:00:00``."""
    hours = int(delta.total_seconds() // 3600)
    days, rest = divmod(hours, 24)
    if days and not rest:
        return f"{days} day" + ("s" if days != 1 else "")
    if days:
        return f"{days}d {rest}h"
    return f"{hours} hour" + ("s" if hours != 1 else "")


def _money(amount: Decimal) -> str:
    return f"${amount:.6f}"


def _latest_findings(session: Session, quote_id: UUID) -> list[str]:
    """The findings of the most recent evaluation, as the state builder reads them."""
    latest = (
        select(func.max(RiskFindingRow.created_at_virtual))
        .where(RiskFindingRow.quote_id == quote_id)
        .scalar_subquery()
    )
    rows = session.execute(
        select(RiskFindingRow).where(
            RiskFindingRow.quote_id == quote_id,
            RiskFindingRow.created_at_virtual == latest,
        )
    ).scalars()
    return sorted(f"{row.rule_code} ({row.severity}): {row.message}" for row in rows)


# ------------------------------------------------------------------- one thread


class _Thread:
    """One scenario, driven. Split out so ``run_demo`` reads as its three steps."""

    def __init__(
        self,
        session: Session,
        scenario: Scenario,
        *,
        settings: Settings,
        llm: LLMClient,
        cascade: MatchingCascade,
        narrator: Narrator,
        app_for: Callable[[Clock], FastAPI],
    ) -> None:
        self._session = session
        self._scenario = scenario
        self._settings = settings
        self._llm = llm
        self._cascade = cascade
        self._say = narrator
        self.clock = VirtualClock(VIRTUAL_EPOCH)
        self._app = app_for(self.clock)
        self._executor = build_executor(clock=self.clock, settings=settings, llm=llm)
        self._scheduler = build_scheduler(
            clock=self.clock,
            settings=settings,
            executor=self._executor,
            # The default: llm=None, the free path. Seam I7 makes every
            # structural choice a persona takes a function of a blake2b-seeded
            # RNG over (persona, seed, round_no); only wording would come from a
            # model, and no consumer of a reply reads the wording.
            supplier=SupplierSimulator(),
            # NOT AgentExecutor.chase_for, which returns a draft whatever its
            # status. This one returns None for a PENDING or REJECTED row, so
            # the approval below is load-bearing: skip it and the supplier is
            # never answered, because nothing was sent.
            chases=ApprovedChaseSource(),
        )
        self._quote_id: UUID | None = None
        self._narrated_escalations: set[UUID] = set()
        self.cap_hit = False

    @property
    def quote_id(self) -> UUID:
        if self._quote_id is None:  # pragma: no cover - set by intake()
            raise RuntimeError("the thread has not ingested its quotation yet")
        return self._quote_id

    # -- 1. intake -------------------------------------------------------

    async def intake(self) -> None:
        """Ingest, extract, match, score, evaluate risk, decide round 1."""
        processed = await process_quote(
            self._session,
            CORPUS_ROOT / self._scenario.path,
            clock=self.clock,
            settings=self._settings,
            executor=self._executor,
            cascade=self._cascade,
            # Passed, never defaulted: ``ingest_and_extract`` builds its own
            # client when this is omitted, and under LLM__MODE=record that one
            # dispatches. run_corpus.py paid $0.2125 to learn it.
            llm=self._llm,
        )
        self._quote_id = processed.quote_id
        session, at = self._session, self.clock.now()
        quote = _quote_of(session, self.quote_id)
        lines = _lines(quote)

        self._say.beat(
            Beat.QUOTE_ARRIVED,
            at,
            f"{Path(quote.source_uri).name} - {quote.supplier.name}",
            extra=[
                f"persona `{quote.supplier.persona}`, "
                f"{'approved' if quote.supplier.is_approved else 'NOT approved'} supplier, "
                f"{len(lines)} line(s)",
            ],
        )
        self._say.beat(
            Beat.EXTRACTED,
            at,
            f"{len(lines)} line(s) read for "
            f"{_money(_extraction_cost(session, self.quote_id))} of model calls",
            extra=["every one of them replayed from fixtures/llm; nothing was dispatched"],
        )

        similarity = _similarities(session, self.quote_id)
        names = _catalogue_names(session, lines)
        self._say.beat(
            Beat.MATCHED,
            at,
            f"{len(lines)} line(s) through the four-tier cascade",
            extra=[
                f"line {line.line_no} {line.product_text!r} -> {line.match_tier}"
                + (f" {similarity[line.line_no]:.2f}" if line.line_no in similarity else "")
                + (f" -> {names[line.line_no]}" if line.line_no in names else " -> no product")
                for line in lines
            ],
        )

        report = processed.report
        self._say.beat(
            Beat.RISK_EVALUATED,
            at,
            f"{len(report)} finding(s): {len(report.blocking())} blocking, "
            f"{len(report.advisory())} advisory",
            extra=[f"{finding.rule_code}: {finding.message}" for finding in report],
        )

        action = processed.round.action
        if isinstance(action, Chase):
            self._say.beat(
                Beat.CHASE_DECIDED,
                at,
                f"outstanding - {_fields_phrase(action.fields)}",
                extra=[
                    "the policy is a pure function of the state above "
                    "(decision/policy.py); no model was asked what to do",
                ],
            )
        else:  # pragma: no cover - all three scenarios chase on round 1
            self._say.say(
                f"  round 1 decided {processed.round.action_name}: {processed.round.reason}"
            )
        self._narrate_new_escalations()

    # -- 2. the loop -----------------------------------------------------

    def drive(self) -> None:
        """Approve, advance the clock to the next wake, tick. Until nothing is due."""
        session = self._session
        for _ in range(MAX_WAKES):
            self._approve_pending()
            run = _run_of(session, self.quote_id)
            if run is None or run.state != "ACTIVE" or run.next_wake_virtual is None:
                return
            wake = run.next_wake_virtual
            if wake > self.clock.now():
                delta = wake - self.clock.now()
                self.clock.advance_to(wake)
                self._say.beat(
                    Beat.CLOCK_ADVANCED,
                    wake,
                    f"{_hours(delta)} of virtual time in well under a millisecond of real time",
                    extra=[
                        "advance_to, not advance: the empty interval is skipped rather than "
                        "simulated, which is what makes five days of chasing cost nothing",
                    ],
                )
            result = self._scheduler.tick(session)
            for outcome in result.outcomes:
                if outcome.quote_id == self.quote_id:
                    self._narrate_wake(outcome)
            session.commit()
        self.cap_hit = True  # pragma: no cover - three rounds cannot reach eight wakes

    def _approve_pending(self) -> None:
        """A human approves each drafted chase, and only then does anything leave."""
        session = self._session
        pending = list(
            session.execute(
                select(ApprovalTask)
                .where(
                    ApprovalTask.quote_id == self.quote_id,
                    ApprovalTask.status == ApprovalStatus.PENDING.value,
                )
                .order_by(ApprovalTask.round_no)
            ).scalars()
        )
        for task in pending:
            at = self.clock.now()
            self._say.beat(
                Beat.DRAFT_QUEUED,
                task.created_at_virtual,
                f"round {task.round_no}: {task.draft_subject!r}",
                extra=[
                    f"asks for {_fields_phrase(task.outstanding_fields)}",
                    f"drafted by claude-sonnet-5 for "
                    f"{_money(task.cost_usd or Decimal(0))} (replayed); it cleared the "
                    "price-invention guard, and its status is PENDING",
                    "nothing has been sent - the supplier has not been asked anything yet",
                ],
            )
            dispatched = approve_and_dispatch(
                session,
                task,
                clock=self.clock,
                transport=LoggingTransport(),
                approved_by="demo-reviewer",
            )
            self._say.beat(
                Beat.DRAFT_APPROVED,
                at,
                f"round {task.round_no} approved by demo-reviewer, unedited",
                extra=[
                    "spec §4.5's boundary: OutboundMessage refuses to construct for a task "
                    "that is not APPROVED, so this is the only way the text can leave",
                ],
            )
            self._say.beat(
                Beat.CHASE_DISPATCHED,
                at,
                f"transport {dispatched.receipt.transport!r}, "
                f"delivered={dispatched.receipt.detail.get('delivered')}",
                extra=[
                    "no supplier channel is configured, so the message is logged only. The "
                    "simulated supplier is asked at the next wake, and only for an APPROVED "
                    "draft",
                ],
            )
            session.commit()

    def _narrate_wake(self, outcome: WakeOutcome) -> None:
        at = self.clock.now()
        reply = outcome.reply
        if reply is None:
            pass
        elif outcome.replied:
            supplied = ", ".join(
                f"line {item.line_no} {item.field}={item.value}"
                for item in cast(Any, reply).supplied
            )
            self._say.beat(
                Beat.SUPPLIER_REPLIED,
                at,
                f"round {cast(Any, reply).round_no}: {supplied or 'nothing'}",
                extra=[
                    "the persona read what was asked out of the chase PROSE "
                    "(simulation/simulator.parse_request); seam I7 forbids handing it the "
                    "outstanding-field list, so a vague chase gets a vague answer",
                ],
            )
            self._narrate_merge()
        else:
            self._say.beat(
                Beat.SUPPLIER_SILENT,
                at,
                str(getattr(reply, "reason", "no answer")),
                extra=[
                    "a silence is not a reply: it is not merged and it does not move "
                    "consecutive_no_progress. Only the deadline ends it",
                ],
            )

        if outcome.round.action_name == "CHASE":
            run = _run_of(self._session, self.quote_id)
            self._say.beat(
                Beat.CHASED_AGAIN,
                at,
                f"round {run.round_no if run is not None else 0} - still outstanding: "
                f"{_fields_phrase(run.outstanding_fields if run is not None else {})}",
            )
        self._narrate_new_escalations()

    def _narrate_merge(self) -> None:
        merges = _events(self._session, self.quote_id, QuoteEventType.MERGE)
        if not merges:  # pragma: no cover - a reply always writes one
            return
        event = merges[-1]
        payload = event.payload or {}
        contradictions = payload.get("contradictions") or []
        progress = bool(payload.get("made_progress"))
        beat = Beat.MERGE_PARTIAL_PROGRESS if progress else Beat.MERGE_NO_PROGRESS
        self._say.beat(
            beat,
            event.created_at_virtual,
            f"filled {_fields_phrase(payload.get('filled') or {})}; "
            f"still outstanding {_fields_phrase(payload.get('outstanding') or {})}",
            extra=[
                "progress is measured against what was ASKED FOR, not against activity "
                "(decision/merge.py): a reply full of unrequested data makes none",
            ],
        )
        for item in contradictions:
            self._say.beat(
                Beat.CONTRADICTION_RECORDED,
                event.created_at_virtual,
                f"line {item.get('line_no')} {item.get('field')}: we hold "
                f"{item.get('existing')}, the reply says {item.get('incoming')}",
                extra=[
                    "neither value is overwritten. Spec §4.6 rule 2 keeps both and escalates "
                    "the line, because a commercial term that moved with no record is "
                    "exactly what a person has to settle",
                ],
            )

    def _narrate_new_escalations(self) -> None:
        """Every ``ESCALATION`` row this thread has not narrated yet, in order.

        Read off the event rather than off ``RoundOutcome``, because **one wake
        can escalate twice for two different reasons and only one of them is a
        round's decision**: a reply that contradicts a price is escalated by
        ``AgentExecutor.merge_reply_into`` before the round runs at all, and the
        round then escalates again on the blocking finding that contradiction
        produced. Narrating only the round's would hide ``CONTRADICTORY_VALUE``
        — which is plan.md beat 8 — behind ``RISK_BLOCKING``.
        """
        for event in _events(self._session, self.quote_id, QuoteEventType.ESCALATION):
            if event.id in self._narrated_escalations:
                continue
            self._narrated_escalations.add(event.id)
            payload = event.payload or {}
            reason = str(payload.get("reason", "unknown"))
            extra = [
                f"the reviewer's case names {_fields_phrase(payload.get('flagged_fields') or {})}"
            ]
            if reason.startswith("risk_"):
                extra.extend(_latest_findings(self._session, self.quote_id))
            self._say.beat(
                Beat.ESCALATED,
                event.created_at_virtual,
                f"{reason} - the quotation is now a human's",
                extra=extra,
            )

    # -- 3. the reviewer -------------------------------------------------

    async def review(self) -> None:
        """A person opens the task and posts the correction form. Real HTTP."""
        session = self._session
        task = session.execute(
            select(ReviewTask)
            .where(
                ReviewTask.quote_id == self.quote_id,
                ReviewTask.reason_code == self._scenario.task_reason,
            )
            .limit(1)
        ).scalar_one_or_none()
        if task is None:  # pragma: no cover - all three scenarios open their task
            self._say.beat(
                Beat.DIVERGENCE,
                self.clock.now(),
                f"no {self._scenario.task_reason!r} task was opened, so the reviewer beat "
                "could not run on this thread",
            )
            return

        quote = _quote_of(session, self.quote_id)
        by_no = {line.line_no: line for line in _lines(quote)}
        form: dict[str, str] = {"reviewer": "demo-reviewer"}
        for edit in self._scenario.edits:
            form[f"line.{by_no[edit.line_no].id}.{edit.field}"] = edit.value

        self._say.note(f"    reviewer opens  /review/{task.id}   [{task.reason_code}]")
        response = await self._post(f"/review/{task.id}/correct", form)
        if response.status_code != 200:  # pragma: no cover - the form is built from the rows
            raise RuntimeError(
                f"the correction form was refused with HTTP {response.status_code}: "
                f"{response.text[:300]}"
            )
        session.expire_all()

        rows = list(
            session.execute(
                select(Correction).where(Correction.review_task_id == task.id)
            ).scalars()
        )
        self._say.beat(
            Beat.REVIEWER_CORRECTED,
            self.clock.now(),
            f"{len(rows)} field(s) corrected through POST /review/<task>/correct",
            extra=[
                f"line {edit.line_no} {edit.field} = {edit.value!r} - {edit.why}"
                for edit in self._scenario.edits
            ]
            + [
                "each correction row keeps the agent's value, its confidence AT EXTRACTION "
                "and the tier that matched it - the three things the write destroys",
            ],
        )
        self._narrate_alerts()
        self._narrate_reentry()

    async def _post(self, path: str, form: Mapping[str, str]) -> httpx.Response:
        transport = httpx.ASGITransport(app=self._app)
        async with httpx.AsyncClient(transport=transport, base_url="http://demo") as client:
            return await client.post(path, data=dict(form))

    def _narrate_alerts(self) -> None:
        rows = [
            row
            for row in self._session.execute(select(AlertRow)).scalars()
            if str((row.payload or {}).get("quote_id")) == str(self.quote_id)
        ]
        # Sorted on the payload rather than on the row id, which is random, and
        # on three keys rather than one so two alerts about the same field on
        # different lines cannot swap places between runs.
        rows.sort(
            key=lambda item: (
                item.created_at_virtual,
                str((item.payload or {}).get("line_no", "")),
                str((item.payload or {}).get("field", "")),
            )
        )
        for row in rows:
            payload = row.payload or {}
            self._say.beat(
                Beat.ALERT_RAISED,
                row.created_at_virtual,
                f"{row.severity} {row.alert_type} - line {payload.get('line_no')} "
                f"{payload.get('field')}: the agent said {payload.get('agent_value')} at "
                f"confidence {payload.get('confidence')} and a reviewer wrote "
                f"{payload.get('corrected_value')}",
                extra=[
                    "spec §10.3 alert 2. A crash is loud and someone fixes it; a system that "
                    "is confidently wrong is never reviewed, and in a marketplace that is "
                    "what costs money",
                ],
            )

    def _narrate_reentry(self) -> None:
        """Read what the correction handler recorded, rather than re-deciding it."""
        for event in reversed(_events(self._session, self.quote_id, QuoteEventType.ACTION)):
            payload = event.payload or {}
            if payload.get("action") != "CORRECT":
                continue
            detail = payload.get("detail") or {}
            at = event.created_at_virtual
            if detail.get("reentered"):
                self._say.beat(
                    Beat.LOOP_REENTERED,
                    at,
                    "complete and risk-clear - the agent looked again and chose "
                    f"{detail.get('loop_action')}",
                    extra=[
                        "spec §3.4's IN_REVIEW -> ASSESSED edge, drawn for exactly this: the "
                        "reviewer hands the quotation back rather than resolving it by hand",
                    ],
                )
                self._narrate_accept(at)
            else:
                extra = [f"reason: {detail.get('reentry_reason')}"]
                if detail.get("evaluation_cleared_but_unrepresentable"):
                    extra.append(
                        "the fresh evaluation found NOTHING and could not say so: an empty "
                        "evaluation writes no risk_finding rows, so the superseded set "
                        "stays in force. WAVE_7_REPORT §9, where the fix is named"
                    )
                self._say.beat(
                    Beat.LOOP_HELD, at, "the quotation stays with the reviewer", extra=extra
                )
            return

    def _narrate_accept(self, at: datetime) -> None:
        quote = _quote_of(self._session, self.quote_id)
        if quote.status is not QuoteStatus.ACCEPTED:
            return
        offers = list(
            self._session.execute(select(Offer).where(Offer.quote_id == self.quote_id)).scalars()
        )
        self._say.beat(Beat.ACCEPTED, at, "status ACCEPTED, agent run RESOLVED")
        self._say.beat(
            Beat.OFFERS_WRITTEN,
            at,
            f"{len(offers)} offer row(s) at the prices the supplier had quoted all along",
            extra=[
                f"line {index}: {offer.currency} {offer.unit_price} x {offer.quantity}"
                for index, offer in enumerate(
                    sorted(offers, key=lambda item: str(item.unit_price)), start=1
                )
            ],
        )

    # -- 4. closing ------------------------------------------------------

    def close(self) -> str:
        session = self._session
        quote = _quote_of(session, self.quote_id)
        run = _run_of(session, self.quote_id)
        offers = session.execute(
            select(func.count()).select_from(Offer).where(Offer.quote_id == self.quote_id)
        ).scalar_one()
        self._say.say()
        self._say.say(
            f"  thread ends: quote {quote.status.value}, run "
            f"{run.state if run is not None else 'NONE'}, {offers} offer row(s), "
            f"{_span(self.clock.now() - VIRTUAL_EPOCH)} of virtual time"
        )
        for note in self._scenario.divergences:
            self._say.beat(Beat.DIVERGENCE, self.clock.now(), note)
        self._say.note(f"    quote id        {quote.id}")
        for review_task in session.execute(
            select(ReviewTask).where(ReviewTask.quote_id == self.quote_id)
        ).scalars():
            self._say.note(
                f"    review task     /review/{review_task.id}  "
                f"[{review_task.reason_code}, {review_task.status}]"
            )
        for approval in session.execute(
            select(ApprovalTask).where(ApprovalTask.quote_id == self.quote_id)
        ).scalars():
            self._say.note(f"    approval task   /approvals/{approval.id}  [{approval.status}]")
        return quote.status.value


# ---------------------------------------------------------------------- the run


def _preflight(session: Session) -> None:
    """Refuse to start against a database the migrations have not reached."""
    inspector = inspect(session.get_bind())
    missing = [
        name
        for name in ("quote", "agent_run", "approval_task", "review_task", "correction", "alert")
        if not inspector.has_table(name)
    ]
    if missing:
        raise SystemExit(
            f"the demo database is missing {', '.join(missing)}. Run "
            "`.venv/bin/alembic upgrade head` against DATABASE__URL first; see docs/DEMO.md."
        )


def _app_factory(session: Session, settings: Settings) -> Callable[[Clock], FastAPI]:
    """The real app, on the demo's own session and the calling thread's clock.

    The reviewer's correction goes through the same HTTP endpoint a browser
    posts to — routing, form parsing, write-back, rescoring, re-evaluation and
    loop re-entry included. Calling the handler function directly would
    demonstrate a function; this demonstrates the button.
    """

    def build(clock: Clock) -> FastAPI:
        app = create_app(settings=settings)
        app.dependency_overrides[get_session] = lambda: session
        app.dependency_overrides[get_clock] = lambda: clock
        app.dependency_overrides[get_settings] = lambda: settings
        return app

    return build


def _header(narrator: Narrator, keys: Sequence[str], settings: Settings) -> None:
    narrator.say("=" * 78)
    narrator.say("titrate - the demo   (plan.md Prompt 40, spec §14)")
    narrator.say("=" * 78)
    narrator.say()
    narrator.say(
        "One seeded world, one narrated timeline, virtual time in the left column. Every\n"
        "model response below is a committed fixture: llm.mode is replay, which imports no\n"
        "provider SDK and opens no socket, and the supplier is the free seeded simulator.\n"
        "Nothing is sent to anybody; the only transport in the project is a log writer."
    )
    narrator.say()
    if len(keys) > 1:
        narrator.say(
            "plan.md's arc asks ONE supplier to make partial progress, then revise a price,\n"
            "then be unstuck by a correction that reaches ACCEPT. No supplier in this project\n"
            "can do all three: `contradicts` and `fields_per_round` are different rows of the\n"
            "persona table and a supplier has one persona, and a revised price becomes a\n"
            "blocking finding a correction cannot clear from the state builder's point of\n"
            "view (WAVE_7_REPORT §9). So the arc runs as three real threads, and every point\n"
            "where a thread stands in for a beat it cannot produce is printed as DIVERGENCE.\n"
            "The header of scripts/demo.py has the full reasoning."
        )
        narrator.say()
    narrator.say(f"virtual epoch     {VIRTUAL_EPOCH:%Y-%m-%d %H:%M} UTC, for every thread")
    narrator.say(
        f"agent budgets     {settings.agent.rounds_budget} chases, "
        f"{settings.agent.time_budget_hours}h, chase interval "
        f"{settings.agent.chase_interval_hours}h"
    )
    narrator.say(f"llm mode          {settings.llm.mode}")
    narrator.say()


def _thread_banner(narrator: Narrator, index: int, total: int, scenario: Scenario) -> None:
    narrator.say()
    narrator.say(_RULE)
    narrator.say(f"THREAD {index} of {total} - {scenario.headline}")
    narrator.say(f"   {scenario.path}")
    narrator.say(f"   covers: {scenario.covers}")
    narrator.say(_RULE)


def _footer(narrator: Narrator, transcript: DemoTranscript, keys: Sequence[str]) -> None:
    narrator.say()
    narrator.say("=" * 78)
    narrator.say("WHAT THIS RUN COST")
    narrator.say("=" * 78)
    narrator.say(
        f"  lifetime ledger before {_money(transcript.ledger_before)}   "
        f"after {_money(transcript.ledger_after)}   "
        f"this run {_money(transcript.spent)}"
    )
    narrator.say(
        "  Replay never touches the ledger, so a demo that had dispatched anything would\n"
        "  show it on that line. The extraction and drafting figures in the timeline are\n"
        "  what a LIVE run would bill; a replayed fixture reports the price it was\n"
        "  recorded at."
    )
    narrator.say()
    narrator.say("OUTCOMES")
    for key in keys:
        narrator.say(
            f"  {key:<15}{SCENARIOS[key].path:<22}{transcript.outcomes.get(key, 'not run')}"
        )
    if transcript.cap_hit:  # pragma: no cover - three rounds cannot reach eight wakes
        narrator.say(f"  CAP HIT on {', '.join(transcript.cap_hit)} - the thread did not settle")
    narrator.say()


async def run_demo(
    session: Session,
    *,
    settings: Settings,
    scenarios: Sequence[str] = DEFAULT_ORDER,
    out: TextIO | None = None,
    aside: TextIO | None = None,
) -> DemoTranscript:
    """Run the named scenarios against ``session``. The caller owns the transaction.

    ``main`` wraps the whole run in one transaction it rolls back;
    ``tests/test_demo.py`` hands in the suite's rollback session. The executor's
    own commits become SAVEPOINT releases inside it either way.
    """
    narrator = Narrator(
        out if out is not None else sys.stdout, aside if aside is not None else sys.stderr
    )
    _preflight(session)

    ceiling = Decimal(str(settings.budget.ceiling_usd))
    before = BudgetLedger(ceiling_usd=ceiling).spent()
    wall_start = time.perf_counter()

    _header(narrator, scenarios, settings)

    seed_all(session, clock=VirtualClock(VIRTUAL_EPOCH))
    # Committed before the first quotation so a thread that fails mid-pipeline
    # can be rolled back without taking the catalogue with it.
    session.commit()

    # Replay only, constructed once. ``build_llm_client`` on a replay setting
    # returns ReplayLLMClient, which reads fixtures off disk; there is no
    # recorder anywhere in this process and therefore no path to a dispatch.
    llm: LLMClient = build_llm_client(
        load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    )
    # All four tiers, warmed once. Two tiers would leave a third of the corpus
    # unmatched and PRODUCT_NOT_IN_CATALOGUE would block these quotations for a
    # reason that is about the cascade rather than about the agent.
    cascade = await build_matching_cascade(session, settings=settings, llm=llm)

    transcript = DemoTranscript(
        scenarios=tuple(scenarios), ledger_before=before, ledger_after=before
    )
    app_for = _app_factory(session, settings)
    caps: list[str] = []

    for index, key in enumerate(scenarios, start=1):
        scenario = SCENARIOS[key]
        narrator.scenario(key)
        _thread_banner(narrator, index, len(scenarios), scenario)
        thread = _Thread(
            session,
            scenario,
            settings=settings,
            llm=llm,
            cascade=cascade,
            narrator=narrator,
            app_for=app_for,
        )
        await thread.intake()
        thread.drive()
        await thread.review()
        transcript.quotes[key] = thread.quote_id
        transcript.outcomes[key] = thread.close()
        if thread.cap_hit:  # pragma: no cover - three rounds cannot reach eight wakes
            caps.append(key)

    transcript.beats = tuple(narrator.beats)
    transcript.cap_hit = tuple(caps)
    transcript.ledger_after = BudgetLedger(ceiling_usd=ceiling).spent()
    transcript.wall_seconds = time.perf_counter() - wall_start

    _footer(narrator, transcript, scenarios)
    narrator.note(f"    wall clock      {transcript.wall_seconds:.3f}s")
    return transcript


# ------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--scenario",
        choices=("all", *DEFAULT_ORDER),
        default="all",
        help="'all' (default) runs the three threads that together are plan.md's arc",
    )
    parser.add_argument(
        "--commit",
        action="store_true",
        help="keep the rows so `make serve` can show them. Off by default: the demo is "
        "repeatable only if it leaves none behind",
    )
    return parser


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    keys = DEFAULT_ORDER if args.scenario == "all" else (args.scenario,)

    # structlog prints to stdout by default and the alert this demo raises
    # carries row ids. Routed to stderr so the timeline stays reproducible.
    structlog.configure(logger_factory=structlog.PrintLoggerFactory(file=sys.stderr))

    settings = load_settings(config_file=CONFIG_FILE)
    engine = create_engine(settings.database.url, pool_pre_ping=True, future=True)
    connection = engine.connect()
    outer = connection.begin()
    session = Session(
        bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False
    )
    try:
        transcript = await run_demo(session, settings=settings, scenarios=keys, out=stdout)
        if args.commit:
            outer.commit()
            print("    rows committed - run `make serve` and open /review", file=sys.stderr)
        return 1 if transcript.cap_hit else 0
    finally:
        session.close()
        if outer.is_active:
            outer.rollback()
        connection.close()
        engine.dispose()


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""Correction write-back and loop re-entry — spec §9.3, plan.md Prompt 33.

Spec §9.3 draws five steps and calls the last of them *"the single most
important thing to demonstrate"*:

    reviewer corrects a field → correction row written → quote_line updated,
    completeness recomputed → **if the quote is now complete and risk-clear, the
    agent loop re-enters** → the correction joins the golden eval set

This module is the first four. The fifth belongs to plan.md Prompt 39, and the
table it reads — :class:`~titrate.domain.correction_model.Correction` — is
written here with the two columns that make it worth reading afterwards: the
confidence the agent carried and the tier that resolved its match, both captured
**before** anything is overwritten. Neither can be recovered later; see that
module's docstring.

Four endpoints, all of them ``POST`` from a plain HTML form:

``/review/{task_id}/correct``
    Write a ``correction`` per changed field, update the lines, recompute
    completeness and confidence, re-evaluate risk, and re-enter the loop when
    the quotation is complete and risk-clear.
``/review/{task_id}/override``
    Set aside one **advisory** finding, with a mandatory reason.
``/review/{task_id}/escalate``
    Force-escalate: stop the loop on a human's instruction.
``/review/{task_id}/dismiss``
    Close the task without changing the quotation.

Five decisions this module makes that the code alone does not explain.

**The posted body is parsed with ``parse_qsl`` rather than with FastAPI's
``Form()`` or Starlette's ``request.form()``.** The correction form's field names
are dynamic — ``line.<line_id>.<field>``, one per editable cell — so they could
not be declared as parameters anyway; and both of the framework paths assert
``python-multipart`` is importable before they will parse *any* form, urlencoded
ones included. This project does not depend on it, and adding a dependency is an
edit to ``pyproject.toml``, which the wave integrator owns (AGENT_CONTRACT §6).
An HTML form with no ``enctype`` posts ``application/x-www-form-urlencoded``,
which the standard library reads in one line.

**A corrected field's confidence becomes 1.000.** Spec §7.3's scale measures how
a value was *extracted* — 0.95 for a value locatable in the source text, and the
0.05 gap is the extractor's own fallibility. A value a person read out of the
document and typed in was not extracted, and the scale has nothing left to say
about it. Writing anything below 1.000 would also make the loop unable to accept
a quotation a human had just completed, which is exactly the demonstration spec
§9.3 asks for.

**A re-evaluation is stamped strictly after the one it supersedes.**
``risk_finding`` is append-only and
:func:`~titrate.orchestration.state_builder.build_state` reads only the rows
carrying the maximum ``created_at_virtual``, so two evaluations sharing an
instant are *unioned*. Under a virtual clock that has not moved since the
escalation — the ordinary case for a reviewer working a demo — a correction
would then leave the stale blocking finding in force beside the fresh clean
report, and the loop would re-escalate on a price the reviewer had just fixed.
:func:`_evaluation_instant` is one microsecond of defence against that.

**``PRICE_REVISED_MID_THREAD`` is carried forward across a re-evaluation.**
:func:`~titrate.decision.risk.engine.evaluate` cannot produce it — the executor
synthesises it from the merge, because the merge deliberately does not overwrite
a contradicted value and so the pair "current versus previous" never exists on
the row. Re-running the rules would therefore silently clear a blocking finding
nobody decided to clear. It is carried until the reviewer corrects the
``unit_price`` of the line it names, which *is* the reviewer choosing which
price stands.

**The reviewer's acts are traced as ``ACTION`` events.** Spec §10.1's vocabulary
is closed and has no member for "a human did something"; ``CORRECTION`` covers
the field write itself, and everything else a reviewer does — an override, a
force-escalation, a dismissal — is something that was *done to* the quotation,
which is what ``ACTION`` records. The reason always travels in the payload, so
no reviewer decision is ever recorded without the sentence that justifies it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from typing import Any
from urllib.parse import parse_qsl
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse
from sqlalchemy import Integer, Numeric, String, func, inspect, select
from sqlalchemy.orm import Session

from titrate.decision.confidence import (
    EMBEDDING_BASE,
    EXACT_SCORE,
    FUZZY_BASE,
    LLM_SCORE,
    NONE_SCORE,
    line_confidence,
    match_confidence,
)
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.context import build_context
from titrate.decision.risk.engine import evaluate
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.rules import RiskThresholds
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.correction_model import Correction
from titrate.domain.enums import QuoteStatus, can_transition
from titrate.domain.events_model import QuoteEvent
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.repositories import QuoteRepository
from titrate.domain.task_models import ReviewStatus, ReviewTask
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.executor import AgentExecutor
from titrate.orchestration.state_builder import build_state
from titrate.presentation.routes.review import (
    FIELD_ORDER,
    ClockDep,
    SessionDep,
    SettingsDep,
    templates,
)
from titrate.telemetry.alerts import build_alert_service
from titrate.telemetry.events import (
    ActionPayload,
    CorrectionPayload,
    EventEmitter,
    RiskEvalPayload,
    RiskFindingSnapshot,
)

__all__ = [
    "CARRIED_RULE_CODES",
    "GOLDEN_APPEND_HOOK",
    "REVIEWER_CONFIDENCE",
    "TIER_FLOOR",
    "URLENCODED",
    "Applied",
    "FieldChange",
    "Reentry",
    "router",
]

router = APIRouter(tags=["review"])

#: plan.md Prompt 39 item 2. Set by a caller that wants the correction-to-golden
#: drain to run in-process; ``None`` otherwise, because the durable queue IS the
#: ``correction`` table and ``python -m eval.append_golden --write`` is what
#: reads it. Never import ``eval`` from this module: it is not part of the
#: distribution, and layer 6 importing the harness would invert the dependency.
GOLDEN_APPEND_HOOK: Callable[[Session, UUID], None] | None = None

#: What a field a person read out of the source document and typed in is worth.
#: Above every provenance score in spec §7.3, and deliberately so — see the
#: module docstring.
REVIEWER_CONFIDENCE = Decimal("1.000")

#: The lowest match confidence each tier can produce (``decision/confidence.py``
#: §7.1). Used only when the similarity that produced a line's match cannot be
#: found in the trace: it is the tightest *lower* bound the persisted state
#: supports, and a reconstruction that guessed high would manufacture confidence
#: no measurement ever produced.
TIER_FLOOR: Mapping[str, Decimal] = {
    "exact": EXACT_SCORE,
    "fuzzy": FUZZY_BASE,
    "embedding": EMBEDDING_BASE,
    "llm": LLM_SCORE,
    "none": NONE_SCORE,
}

#: Rule codes ``evaluate()`` cannot reproduce, mapped to the field whose
#: correction resolves them. See the module docstring.
CARRIED_RULE_CODES: Mapping[str, str] = {
    str(RuleCode.PRICE_REVISED_MID_THREAD): "unit_price",
}

#: The smallest step a ``timestamptz`` can represent, and therefore the smallest
#: gap that puts one evaluation strictly after another.
_ONE_TICK = timedelta(microseconds=1)

#: The prefix the middle pane of ``review_detail.html`` gives every editable
#: cell: ``line.<line_id>.<field>``.
_FIELD_PREFIX = "line."

#: The columns of ``quote_line``, by name, so a posted string is coerced to the
#: type the column actually holds rather than to a type listed here.
_COLUMN_TYPES = {column.key: column.type for column in inspect(QuoteLine).columns}


# ---------------------------------------------------------------------------
# what a request said
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldChange:
    """One field a reviewer changed, and everything the agent believed about it.

    Built **before** the line is written, because three of these five values are
    destroyed by writing it.
    """

    line_id: UUID
    line_no: int
    field: str
    agent_value: Any
    corrected_value: Any
    agent_confidence: Decimal | None
    match_tier: str | None

    @property
    def cleared(self) -> bool:
        return self.corrected_value is None


@dataclass(frozen=True, slots=True)
class Reentry:
    """Whether the loop was handed the quotation back, and what it did with it."""

    entered: bool
    reason: str
    action: str = "—"
    action_reason: str = "—"
    quote_status: str = "—"
    run_state: str = "—"
    offers_written: int = 0


@dataclass(slots=True)
class Applied:
    """The state of the quotation after a reviewer's act, for the result page."""

    changes: list[FieldChange] = field(default_factory=list)
    outstanding: dict[int, list[str]] = field(default_factory=dict)
    line_confidence: dict[int, str] = field(default_factory=dict)
    blocking: tuple[RiskFinding, ...] = ()
    advisory: tuple[RiskFinding, ...] = ()
    #: The re-evaluation found nothing and could not say so — see
    #: :func:`_supersedes_everything`. Surfaced rather than swallowed: the
    #: reviewer is told why the loop was not handed a quotation they have just
    #: made clean.
    unrepresentable_clear: bool = False

    @property
    def complete(self) -> bool:
        return not self.outstanding

    @property
    def risk_clear(self) -> bool:
        return not self.blocking and not self.advisory


# ---------------------------------------------------------------------------
# small conversions
# ---------------------------------------------------------------------------


def _json_value(value: Any) -> Any:  # noqa: ANN401 - column values are genuinely open
    """A column value as a JSON scalar. Money becomes a string, never a float."""
    if isinstance(value, Decimal | UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _jsonable(value: Any) -> Any:  # noqa: ANN401 - payload detail is genuinely open
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, list | tuple | set | frozenset):
        return [_jsonable(item) for item in value]
    return _json_value(value)


def _traced(value: Any) -> str | None:  # noqa: ANN401 - column values are open
    """A value as the trace and the ``correction`` row both state it.

    ``str(Decimal)`` rather than the display form: the row stores ``"0.9900"``
    because the column is ``numeric(14,4)``, and an event saying ``"0.99"``
    beside it would make a reader wonder which of the two was the real
    correction. ``None`` stays ``None`` — the absence is the fact.
    """
    return None if value is None else str(_json_value(value))


def _render(value: Any) -> str:  # noqa: ANN401 - column values are genuinely open
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return f"{value.normalize():f}"
    return str(value)


def _snapshot(finding: RiskFinding) -> RiskFindingSnapshot:
    return RiskFindingSnapshot(
        rule_code=finding.rule_code,
        severity=str(finding.severity),
        line_id=finding.line_id,
        observed_value=finding.observed_value,
        expected_bound=finding.expected_bound,
        message=finding.message,
    )


class _ReviewerError(Exception):
    """A request a reviewer can fix by resubmitting. Rendered, not raised as JSON."""

    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


def _coerce(field_name: str, raw: str) -> Any:  # noqa: ANN401 - column values are open
    """A posted string as the type its column holds. Blank clears the field.

    Blank is ``None`` and not ``""`` on purpose: ``NULL`` is the signal that
    drives the chase loop (``domain/models.py`` says so at every extracted
    column), so a reviewer emptying a cell returns that field to *outstanding*
    rather than filling it with a value no supplier ever stated.
    """
    text = raw.strip()
    if not text:
        return None
    column_type = _COLUMN_TYPES[field_name]
    try:
        if isinstance(column_type, Integer):
            return int(text)
        if isinstance(column_type, Numeric):
            return Decimal(text)
    except (ValueError, InvalidOperation) as exc:
        raise _ReviewerError(f"{field_name!r} must be a number; {text!r} is not one") from exc
    length = getattr(column_type, "length", None)
    if isinstance(column_type, String) and length is not None and len(text) > length:
        raise _ReviewerError(
            f"{field_name!r} holds at most {length} characters; {text!r} is {len(text)}"
        )
    return text


def _same(left: Any, right: Any) -> bool:  # noqa: ANN401 - column values are open
    """Whether a posted value is the value already on the row.

    ``Decimal`` is compared numerically, so re-submitting the form unedited does
    not record ``1.2345`` -> ``1.2345`` as a correction: ``Decimal("1.2345")``
    and ``Decimal("1.23450")`` are equal but not identical, and the second is
    what a round trip through the input box produces.
    """
    if left is None or right is None:
        return left is None and right is None
    if isinstance(left, Decimal) and isinstance(right, Decimal):
        return left == right
    return bool(left == right)


# ---------------------------------------------------------------------------
# the form
# ---------------------------------------------------------------------------


#: What an HTML ``<form method="post">`` sends when it names no ``enctype``,
#: which is every form this UI renders.
URLENCODED = "application/x-www-form-urlencoded"


async def _posted(request: Request) -> dict[str, str]:
    """The posted form, parsed out of the body by the standard library.

    Not ``await request.form()``: Starlette asserts ``python-multipart`` is
    importable before it will parse *any* form, urlencoded ones included, and
    this project does not depend on it — adding a dependency is an edit to
    ``pyproject.toml``, which the wave integrator owns (AGENT_CONTRACT §6).
    ``parse_qsl`` reads the one encoding these forms actually use, in one line
    and with nothing to install.

    ``keep_blank_values`` is the load-bearing flag: an emptied cell is how a
    reviewer clears a field, and dropping blanks would make clearing a value
    impossible while looking as though it had worked.
    """
    media_type = request.headers.get("content-type", "").split(";")[0].strip().lower()
    if media_type and media_type != URLENCODED:
        raise HTTPException(
            status_code=415,
            detail=f"this endpoint takes {URLENCODED}; got {media_type!r}",
        )
    body = (await request.body()).decode("utf-8")
    return dict(parse_qsl(body, keep_blank_values=True))


def _reviewer(form: Mapping[str, str]) -> str | None:
    name = form.get("reviewer", "").strip()
    return name or None


def _changes(form: Mapping[str, str], lines: Sequence[QuoteLine]) -> list[FieldChange]:
    """Every posted cell whose value differs from the one on the row.

    Unknown line ids and unknown field names are refused rather than skipped: a
    correction that silently did nothing would look exactly like a correction
    that was applied, and the reviewer would move on.
    """
    by_id = {line.id: line for line in lines}
    changes: list[FieldChange] = []
    for key, raw in form.items():
        if not key.startswith(_FIELD_PREFIX):
            continue
        parts = key.split(".")
        if len(parts) != 3:
            raise _ReviewerError(f"malformed field name {key!r}; expected line.<line_id>.<field>")
        _, line_ref, field_name = parts
        try:
            line_id = UUID(line_ref)
        except ValueError as exc:
            raise _ReviewerError(f"{line_ref!r} is not a line id") from exc
        line = by_id.get(line_id)
        if line is None:
            raise _ReviewerError(f"line {line_id} does not belong to this quotation")
        if field_name not in FIELD_ORDER:
            raise _ReviewerError(f"{field_name!r} is not an editable field of a quote line")

        new_value = _coerce(field_name, raw)
        old_value = getattr(line, field_name)
        if _same(old_value, new_value):
            continue
        scores = line.field_confidence or {}
        raw_score = scores.get(field_name)
        changes.append(
            FieldChange(
                line_id=line.id,
                line_no=line.line_no,
                field=field_name,
                agent_value=old_value,
                corrected_value=new_value,
                # The field's own score, never the line's. A field the agent did
                # not extract has no confidence, and lending it the line's would
                # put a number nobody measured into the table calibration is
                # computed from.
                agent_confidence=None if raw_score is None else Decimal(str(raw_score)),
                match_tier=line.match_tier,
            )
        )
    changes.sort(key=lambda change: (change.line_no, FIELD_ORDER.index(change.field)))
    return changes


# ---------------------------------------------------------------------------
# confidence, recomputed
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Match:
    """The two attributes ``match_confidence`` reads. Seam I4's shape, not its class."""

    tier: str
    similarity: float


def _match_scores(events: Sequence[QuoteEvent]) -> dict[int, _Match]:
    """``line_no -> the match that resolved it``, recovered from the trace.

    ``quote_line`` has no column for ``MatchResult.similarity`` (WAVE_4_REPORT
    §7), so the match component of a line's confidence cannot be recomputed from
    the row. It is not lost, though: ``enrichment/pipeline.py`` writes every
    ``MatchTrace`` into the ``EXTRACTED`` transition's payload, and a trace is
    findable **by shape** — an object stating ``line_no``, ``tier`` and
    ``similarity`` together is one, wherever a payload nests it. Read the same
    way the review UI finds model calls, and for the same reason: a path list
    would stop working the day a payload layout changed, and the failure mode of
    that is a confidence quietly computed from a floor.
    """
    found: dict[int, _Match] = {}
    for event in events:
        _collect_matches(event.payload or {}, found)
    return found


def _collect_matches(node: Any, found: dict[int, _Match]) -> None:  # noqa: ANN401 - payloads open
    if isinstance(node, Mapping):
        if {"line_no", "tier", "similarity"} <= set(node):
            line_no = node.get("line_no")
            tier = node.get("tier")
            similarity = node.get("similarity")
            usable = (
                isinstance(line_no, int)
                and isinstance(tier, str)
                and isinstance(similarity, int | float)
            )
            if usable:
                found[int(line_no)] = _Match(str(tier), float(similarity))  # type: ignore[arg-type]
            return
        for value in node.values():
            _collect_matches(value, found)
        return
    if isinstance(node, list | tuple):
        for value in node:
            _collect_matches(value, found)


def _match_component(line: QuoteLine, matches: Mapping[int, _Match]) -> Decimal:
    match = matches.get(line.line_no)
    if match is not None and match.tier == (line.match_tier or match.tier):
        try:
            return match_confidence(match)
        except ValueError:  # pragma: no cover - a trace the cascade could not have written
            pass
    return TIER_FLOOR.get(line.match_tier or "none", NONE_SCORE)


def _rescore(
    line: QuoteLine,
    changed_fields: Sequence[str],
    *,
    matches: Mapping[int, _Match],
    required: frozenset[str],
) -> tuple[Decimal, dict[str, str]]:
    """The line's confidence after the reviewer's edits, and its per-field map.

    Every corrected field is scored :data:`REVIEWER_CONFIDENCE`; a *cleared*
    field loses its score entirely, because it now has no value to be confident
    about and belongs to the chase path (spec §7.3, ``LineConfidence.outstanding``).
    Everything else keeps the score the extractor gave it.
    """
    scores: dict[str, Decimal] = {
        name: Decimal(str(value)) for name, value in (line.field_confidence or {}).items()
    }
    for name in changed_fields:
        if getattr(line, name) is None:
            scores.pop(name, None)
        else:
            scores[name] = REVIEWER_CONFIDENCE
    computed = line_confidence(
        _match_component(line, matches),
        dict(scores),
        required_fields=required,
    )
    return computed.overall, computed.as_json()


# ---------------------------------------------------------------------------
# risk, re-evaluated
# ---------------------------------------------------------------------------


def _latest_rows(session: Session, quote_id: UUID) -> list[RiskFindingRow]:
    latest = (
        select(func.max(RiskFindingRow.created_at_virtual))
        .where(RiskFindingRow.quote_id == quote_id)
        .scalar_subquery()
    )
    return list(
        session.execute(
            select(RiskFindingRow).where(
                RiskFindingRow.quote_id == quote_id,
                RiskFindingRow.created_at_virtual == latest,
            )
        ).scalars()
    )


def _as_finding(row: RiskFindingRow) -> RiskFinding:
    return RiskFinding(
        rule_code=row.rule_code,
        severity=Severity(row.severity),
        line_id=row.line_id,
        observed_value=row.observed_value,
        expected_bound=row.expected_bound,
        message=row.message,
    )


def _evaluation_instant(session: Session, quote_id: UUID, now: datetime) -> datetime:
    """An instant strictly after the evaluation this one supersedes.

    See the module docstring: two evaluations sharing a ``created_at_virtual``
    are read as one set, so a re-evaluation made at a clock that has not moved
    would leave the findings it was meant to clear in force.
    """
    previous = session.execute(
        select(func.max(RiskFindingRow.created_at_virtual)).where(
            RiskFindingRow.quote_id == quote_id
        )
    ).scalar_one_or_none()
    if previous is None or previous < now:
        return now
    return previous + _ONE_TICK


def _reevaluate(
    session: Session,
    quote: Quote,
    *,
    settings: Settings,
    at: datetime,
    corrected: Mapping[UUID, set[str]],
) -> RiskReport:
    """Run spec §8's rules again, carrying forward what they cannot reproduce."""
    report = evaluate(
        build_context(
            session,
            quote_id=quote.id,
            as_of=at,
            thresholds=RiskThresholds.from_settings(settings.risk),
        )
    )
    carried = tuple(_carried(session, quote.id, corrected=corrected))
    if carried:
        report = RiskReport(tuple(report) + carried)
    persist_risk(report, session, quote_id=quote.id, evaluated_at_virtual=at)
    session.flush()
    return report


def _supersedes_everything(session: Session, quote_id: UUID, report: RiskReport) -> bool:
    """Whether this evaluation clears the last finding — which the schema cannot say.

    **This is the one integration seam this task could not close from the files
    it owns, and it is reported rather than papered over.**

    ``risk_finding`` has no evaluation identity: an evaluation *is* its rows, and
    :func:`~titrate.orchestration.state_builder.build_state` reconstructs the
    current report as the rows carrying the newest ``created_at_virtual``. An
    evaluation that finds nothing therefore writes nothing, and is indeterminate
    from no evaluation at all — so the previous set stays in force and the agent
    is told a price it has just been corrected on is still outside its band.

    The three ways out all need a file this task does not own: a nullable
    ``superseded_at_virtual`` on ``risk_finding``, an ``evaluation`` table, or —
    smallest by far — teaching ``_latest_risk_report`` that a ``RISK_EVAL`` event
    newer than the newest finding row describes an evaluation whose findings are
    in the event's own payload, which this module already writes on every pass.

    Until then the fact is *stated*: the result page says the loop could not be
    told, and the ``RISK_EVAL`` event records the clean evaluation, so the
    reviewer's work is not lost — only deferred. The same hole exists in
    ``AgentExecutor._reevaluate_risk`` and predates this task.
    """
    return not len(report) and bool(_latest_rows(session, quote_id))


def _carried(
    session: Session, quote_id: UUID, *, corrected: Mapping[UUID, set[str]]
) -> list[RiskFinding]:
    surviving = []
    for row in _latest_rows(session, quote_id):
        resolving_field = CARRIED_RULE_CODES.get(row.rule_code)
        if resolving_field is None:
            continue
        if row.line_id is not None and resolving_field in corrected.get(row.line_id, set()):
            continue
        surviving.append(_as_finding(row))
    return surviving


# ---------------------------------------------------------------------------
# the loop
# ---------------------------------------------------------------------------

#: The two statuses spec §3.4 lets a reviewer hand back to the loop.
#: ``IN_REVIEW -> ASSESSED`` is the edge ``domain/enums.py`` annotates with this
#: very section; ``ASSESSED`` is already there. Anything else — a quotation
#: awaiting a supplier, or already accepted — is not the loop's to re-enter, and
#: driving it would raise ``InvalidTransition`` from inside the executor.
_REENTERABLE = frozenset({QuoteStatus.IN_REVIEW, QuoteStatus.ASSESSED})


def _maybe_reenter(
    session: Session,
    quote: Quote,
    task: ReviewTask,
    *,
    clock: Clock,
    settings: Settings,
    reviewer: str | None,
    trigger: str,
) -> tuple[Reentry, Applied]:
    """Hand the quotation back to the agent, if spec §9.3's condition now holds.

    The condition is "complete and risk-clear" and nothing more: whether the
    loop then *accepts* is the policy's decision, not this module's. A quotation
    that is complete, risk-clear and still under ``auto_accept_min`` re-enters
    and is escalated again — which is the right outcome and the reason the
    condition is not "and the policy will accept".
    """
    applied = _state_of(session, quote, settings)

    if not applied.complete:
        missing = ", ".join(
            f"line {no}: {' '.join(names)}" for no, names in applied.outstanding.items()
        )
        return Reentry(False, f"still outstanding — {missing}"), applied
    if not applied.risk_clear:
        codes = ", ".join(sorted({f.rule_code for f in (*applied.blocking, *applied.advisory)}))
        return Reentry(False, f"risk is not clear — {codes}"), applied
    if quote.status not in _REENTERABLE:
        stuck = f"a {quote.status.value} quotation is not the loop's to re-enter"
        return Reentry(False, stuck), applied

    now = clock.now()
    _resolve(task, at=now, by=reviewer)
    quotes = QuoteRepository(clock)
    if quote.status is QuoteStatus.IN_REVIEW:
        # Spec §3.4's IN_REVIEW -> ASSESSED edge, drawn for exactly this: the
        # reviewer hands the quotation back rather than resolving it by hand.
        quotes.transition(
            session,
            quote.id,
            QuoteStatus.ASSESSED,
            reason=f"reviewer {trigger}: complete and risk-clear, returning to the loop",
            payload={"action": trigger.upper(), "review_task_id": task.id, "reviewer": reviewer},
        )
    runs = AgentRunRepository()
    if runs.get(session, quote.id) is not None:
        runs.set_state(session, quote.id, "ACTIVE")
        runs.set_last_action(session, quote.id, f"REVIEW:{trigger.upper()}")
    # Committed before the executor is entered: ``AgentExecutor._execute`` rolls
    # the session back if the action it dispatches raises, and the reviewer's
    # corrections must not be among the things that disappear.
    session.commit()

    outcome = AgentExecutor(clock=clock, settings=settings).run_round(session, quote.id)
    session.refresh(quote)
    return (
        Reentry(
            entered=True,
            reason="complete and risk-clear",
            action=outcome.action_name,
            action_reason=outcome.reason,
            quote_status=str(outcome.quote_status),
            run_state=str(outcome.run_state),
            offers_written=outcome.offers_written,
        ),
        applied,
    )


def _resolve(task: ReviewTask, *, at: datetime, by: str | None) -> None:
    task.status = ReviewStatus.RESOLVED.value
    task.resolved_at_virtual = at
    task.resolved_by = by


def _state_of(session: Session, quote: Quote, settings: Settings) -> Applied:
    """The same summary :func:`_maybe_reenter` builds, for a path that cannot re-enter."""
    state = build_state(session, quote.id, settings)
    return Applied(
        outstanding={no: sorted(names) for no, names in sorted(state.outstanding_fields.items())},
        line_confidence={
            line.line_no: "—" if line.confidence is None else f"{Decimal(line.confidence):.3f}"
            for line in sorted(quote.lines, key=lambda line: line.line_no)
        },
        blocking=state.risk_findings.blocking(),
        advisory=state.risk_findings.advisory(),
    )


# ---------------------------------------------------------------------------
# shared plumbing
# ---------------------------------------------------------------------------


def _task(session: Session, task_id: UUID) -> ReviewTask:
    task = session.get(ReviewTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"no review task {task_id}")
    return task


def _pending(task: ReviewTask) -> ReviewTask:
    if task.status != ReviewStatus.PENDING.value:
        raise _ReviewerError(
            f"review task {task.id} is {task.status}, not PENDING; a task that has already "
            "been resolved or dismissed cannot be acted on again",
            status_code=409,
        )
    return task


def _quote_of(session: Session, task: ReviewTask) -> Quote:
    quote = session.get(Quote, task.quote_id)
    if quote is None:  # pragma: no cover - review_task.quote_id is a CASCADE FK
        raise HTTPException(status_code=404, detail=f"no quote {task.quote_id}")
    return quote


def _events(session: Session, quote_id: UUID) -> list[QuoteEvent]:
    return list(
        session.execute(
            select(QuoteEvent)
            .where(QuoteEvent.quote_id == quote_id)
            .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        ).scalars()
    )


def _run_ids(session: Session, quote_id: UUID) -> tuple[UUID | None, int | None]:
    run = AgentRunRepository().get(session, quote_id)
    return (None, None) if run is None else (run.id, run.round_no)


def _result(
    request: Request,
    *,
    task: ReviewTask,
    quote: Quote,
    heading: str,
    applied: Applied,
    reentry: Reentry,
    note: str = "",
    error: str = "",
    status_code: int = 200,
) -> HTMLResponse:
    return templates.TemplateResponse(
        request,
        "review_result.html",
        {
            "heading": heading,
            "task": task,
            "quote": quote,
            "applied": applied,
            "reentry": reentry,
            "note": note,
            "error": error,
            "render": _render,
        },
        status_code=status_code,
    )


def _rejected(
    request: Request, task: ReviewTask, quote: Quote, exc: _ReviewerError
) -> HTMLResponse:
    return _result(
        request,
        task=task,
        quote=quote,
        heading="nothing was written",
        applied=Applied(),
        reentry=Reentry(False, "the request was rejected"),
        error=exc.message,
        status_code=exc.status_code,
    )


# ---------------------------------------------------------------------------
# POST /review/{task_id}/correct
# ---------------------------------------------------------------------------


@router.post("/review/{task_id}/correct", response_class=HTMLResponse)
async def correct(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> HTMLResponse:
    """Spec §9.3, end to end: write, update, recompute, and re-enter the loop."""
    task = _task(session, task_id)
    quote = _quote_of(session, task)
    form = await _posted(request)
    try:
        _pending(task)
        changes = _changes(form, sorted(quote.lines, key=lambda line: line.line_no))
    except _ReviewerError as exc:
        return _rejected(request, task, quote, exc)

    reviewer = _reviewer(form)
    if not changes:
        return _result(
            request,
            task=task,
            quote=quote,
            heading="no field was changed",
            applied=_state_of(session, quote, settings),
            reentry=Reentry(False, "nothing was corrected, so the loop was not re-entered"),
            note=(
                "Every posted value matched the value already on the row. Nothing was "
                "written and the task is still open."
            ),
        )

    now = clock.now()
    emitter = EventEmitter(clock)
    # Spec §10.3's Alert 2 fires *here*, per occurrence, because "immediately"
    # is the whole of it: a field the agent was confident about and got wrong is
    # a failure nobody was prompted to look at, and a nightly scan of it would
    # be a report rather than an alert. The detector returns None for a
    # low-confidence correction — a reviewer fixing a value the agent already
    # flagged is the system working — so nothing below has to branch.
    alerts = build_alert_service(settings, clock)
    run_id, round_no = _run_ids(session, quote.id)
    by_line = {line.id: line for line in quote.lines}
    corrected: dict[UUID, set[str]] = {}

    for change in changes:
        session.add(
            Correction(
                review_task_id=task.id,
                quote_line_id=change.line_id,
                field_name=change.field,
                agent_value=_json_value(change.agent_value),
                corrected_value=_json_value(change.corrected_value),
                agent_confidence=change.agent_confidence,
                match_tier=change.match_tier,
            )
        )
        correction_event = emitter.correction(
            session,
            quote_id=quote.id,
            payload=CorrectionPayload(
                line_no=change.line_no,
                field=change.field,
                from_value=_traced(change.agent_value),
                to_value=_traced(change.corrected_value),
                # Spec §10.3's alert 2 is a filter over this number. It is the
                # confidence the value carried *when it was extracted*, and the
                # next statement in this loop overwrites it.
                confidence_at_extraction=change.agent_confidence,
                reviewer=reviewer,
                review_task_id=task.id,
            ),
            agent_run_id=run_id,
            round_no=round_no,
            at=now,
        )
        # Before ``update_line`` below: the detector reads the confidence off
        # the event, but its fallback reads ``quote_line.field_confidence``, and
        # the rescore a few lines down replaces that with the *reviewer's*
        # certainty. Checked here, the fallback still sees the agent's.
        alerts.check_correction(session, correction_event)
        corrected.setdefault(change.line_id, set()).add(change.field)

    quotes = QuoteRepository(clock)
    matches = _match_scores(_events(session, quote.id))
    required = frozenset(settings.confidence.required_fields)
    for line_id, fields in corrected.items():
        line = by_line[line_id]
        written = {name: _new_value(changes, line_id, name) for name in sorted(fields)}
        quotes.update_line(session, line_id, **written)
        # After the write, never before: ``_rescore`` reads the row to tell a
        # corrected field from a cleared one, and a cleared field has no score.
        overall, per_field = _rescore(line, sorted(fields), matches=matches, required=required)
        quotes.update_line(session, line_id, confidence=overall, field_confidence=per_field)

    at = _evaluation_instant(session, quote.id, now)
    report = _reevaluate(session, quote, settings=settings, at=at, corrected=corrected)
    unrepresentable = _supersedes_everything(session, quote.id, report)
    emitter.risk_eval(
        session,
        quote_id=quote.id,
        payload=RiskEvalPayload(
            findings=[_snapshot(finding) for finding in report],
            blocking=len(report.blocking()),
            advisory=len(report.advisory()),
            rule_codes=sorted({finding.rule_code for finding in report}),
            evaluated_at_virtual=at,
            trigger="reviewer correction",
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )

    # "record what changed" (plan.md Prompt 33 item 2) on the task itself, so a
    # reviewer returning to an open task reads its history where the task is
    # rather than by joining the trace. Reassigned rather than mutated in place:
    # the column is plain JSONB and SQLAlchemy does not track edits inside it.
    summary = [
        {
            "line_no": change.line_no,
            "field": change.field,
            "from": _traced(change.agent_value),
            "to": _traced(change.corrected_value),
            "agent_confidence": (
                None if change.agent_confidence is None else str(change.agent_confidence)
            ),
            "match_tier": change.match_tier,
            "at_virtual": now.isoformat(),
            "reviewer": reviewer,
        }
        for change in changes
    ]
    task.payload = {**(task.payload or {}), "corrections": [*_prior(task), *summary]}
    session.flush()

    reentry, applied = _maybe_reenter(
        session,
        quote,
        task,
        clock=clock,
        settings=settings,
        reviewer=reviewer,
        trigger="correction",
    )
    applied.changes = list(changes)
    applied.unrepresentable_clear = unrepresentable

    emitter.action(
        session,
        quote_id=quote.id,
        payload=ActionPayload(
            action="CORRECT",
            quote_status=quote.status.value,
            run_state=_run_state(session, quote.id),
            detail=_jsonable(
                {
                    "review_task_id": task.id,
                    "reviewer": reviewer,
                    "corrections": summary,
                    "reentered": reentry.entered,
                    "reentry_reason": reentry.reason,
                    "evaluation_cleared_but_unrepresentable": unrepresentable,
                    "loop_action": reentry.action,
                    "task_status": task.status,
                    "outstanding_after": applied.outstanding,
                }
            ),
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )
    session.commit()

    # plan.md Prompt 39 item 2 / spec §9.3 step 5. The correction is durable
    # and, if the loop re-entered, the task is RESOLVED — which is the whole of
    # the queue's ready condition (eval/append_golden.py). The append itself
    # happens out of process: a web handler must not write to a committed file.
    # This hook is the eager trigger and is optional by construction; its
    # absence is not an error. The RESOLVED guard is deliberately duplicated
    # here even though drain() enforces it — a hook that fired on a PENDING task
    # would be a caller with a reason to disagree, and this is the site where
    # the guard is legible.
    if GOLDEN_APPEND_HOOK is not None and task.status == ReviewStatus.RESOLVED.value:
        GOLDEN_APPEND_HOOK(session, task.id)

    return _result(
        request,
        task=task,
        quote=quote,
        heading=f"{len(changes)} field{'' if len(changes) == 1 else 's'} corrected",
        applied=applied,
        reentry=reentry,
    )


def _new_value(changes: Sequence[FieldChange], line_id: UUID, field_name: str) -> Any:  # noqa: ANN401
    for change in changes:
        if change.line_id == line_id and change.field == field_name:
            return change.corrected_value
    raise KeyError(field_name)  # pragma: no cover - built from the same list


def _prior(task: ReviewTask) -> list[Any]:
    existing = (task.payload or {}).get("corrections")
    return list(existing) if isinstance(existing, list) else []


def _run_state(session: Session, quote_id: UUID) -> str:
    run = AgentRunRepository().get(session, quote_id)
    return "NONE" if run is None else run.state


# ---------------------------------------------------------------------------
# POST /review/{task_id}/override
# ---------------------------------------------------------------------------


@router.post("/review/{task_id}/override", response_class=HTMLResponse)
async def override(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> HTMLResponse:
    """Set aside one advisory finding. **An override is never silent.**

    Two refusals, both of them the point of the endpoint:

    *No reason, no override.* Spec §9.2 makes the free text mandatory, and the
    reason is not paperwork — the override is the one place a person overrules
    the risk engine, and an unexplained one is indistinguishable in the trace
    from a mis-click.

    *A blocking finding is not overridable here.* Spec §8.1 fixes which five
    rules block; blocking means the quotation stops regardless of completeness
    or confidence. A reviewer who believes a blocking finding is wrong rejects
    or abandons the quotation, which are decisions with names on them — they do
    not quietly clear the rule and let the agent accept.

    The override is expressed as a **fresh evaluation that omits the finding**,
    stamped after the one it supersedes, so nothing is edited or deleted and the
    superseded row stays readable. One case that cannot express itself that way
    is documented in :func:`_supersedes_everything` and reported as this wave's
    integration seam: an evaluation with *no* findings writes no rows, and the
    reader takes the newest instant that has some.
    """
    task = _task(session, task_id)
    quote = _quote_of(session, task)
    form = await _posted(request)
    reason = form.get("reason", "").strip()
    try:
        _pending(task)
        if not reason:
            raise _ReviewerError(
                "an override needs a reason: a free-text explanation is mandatory, because "
                "an override with no reason is indistinguishable from a mistake"
            )
        rule_code = form.get("rule_code", "").strip()
        if not rule_code:
            raise _ReviewerError("an override names the rule_code it sets aside")
        targets = _override_targets(session, quote.id, rule_code, form.get("line_no", "").strip())
    except _ReviewerError as exc:
        return _rejected(request, task, quote, exc)

    reviewer = _reviewer(form)
    now = clock.now()
    at = _evaluation_instant(session, quote.id, now)
    overridden = {row.id for row in targets}
    surviving = [
        _as_finding(row) for row in _latest_rows(session, quote.id) if row.id not in overridden
    ]
    # The rules are **not** re-run. Re-running them would reproduce the very
    # finding the reviewer set aside; ``risk_finding`` is append-only, so the
    # override is expressed as a fresh evaluation that omits it and the
    # superseded rows stay on the record.
    report = RiskReport(tuple(surviving))
    persist_risk(report, session, quote_id=quote.id, evaluated_at_virtual=at)
    session.flush()
    unrepresentable = _supersedes_everything(session, quote.id, report)

    emitter = EventEmitter(clock)
    run_id, round_no = _run_ids(session, quote.id)
    emitter.action(
        session,
        quote_id=quote.id,
        payload=ActionPayload(
            action="OVERRIDE",
            quote_status=quote.status.value,
            run_state=_run_state(session, quote.id),
            detail=_jsonable(
                {
                    "review_task_id": task.id,
                    "reviewer": reviewer,
                    "reason": reason,
                    "rule_code": rule_code,
                    "severity": str(Severity.ADVISORY),
                    "finding_ids": sorted(str(row.id) for row in targets),
                    "observed_values": [row.observed_value for row in targets],
                    "superseded_at_virtual": at,
                    "evaluation_cleared_but_unrepresentable": unrepresentable,
                }
            ),
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )
    emitter.risk_eval(
        session,
        quote_id=quote.id,
        payload=RiskEvalPayload(
            findings=[_snapshot(finding) for finding in report],
            blocking=len(report.blocking()),
            advisory=len(report.advisory()),
            rule_codes=sorted({finding.rule_code for finding in report}),
            evaluated_at_virtual=at,
            trigger=f"reviewer override of {rule_code}",
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )

    task.payload = {
        **(task.payload or {}),
        "overrides": [
            *_prior_key(task, "overrides"),
            {
                "rule_code": rule_code,
                "reason": reason,
                "reviewer": reviewer,
                "at_virtual": now.isoformat(),
                "finding_ids": sorted(str(row.id) for row in targets),
            },
        ],
    }
    session.flush()

    # Resolved whether or not the loop can be re-entered: the reviewer looked at
    # this finding and decided about it, which is what closes the task. Whether
    # the quotation can move on is a separate question the next lines ask.
    _resolve(task, at=now, by=reviewer)
    reentry, applied = _maybe_reenter(
        session, quote, task, clock=clock, settings=settings, reviewer=reviewer, trigger="override"
    )
    applied.unrepresentable_clear = unrepresentable
    session.commit()
    return _result(
        request,
        task=task,
        quote=quote,
        heading=f"{rule_code} overridden",
        applied=applied,
        reentry=reentry,
        note=f"reason on the record: {reason}",
    )


def _override_targets(
    session: Session, quote_id: UUID, rule_code: str, line_ref: str
) -> list[RiskFindingRow]:
    rows = [row for row in _latest_rows(session, quote_id) if row.rule_code == rule_code]
    if line_ref:
        try:
            wanted = int(line_ref)
        except ValueError as exc:
            raise _ReviewerError(f"{line_ref!r} is not a line number") from exc
        by_line = {
            line.id: line.line_no
            for line in session.execute(
                select(QuoteLine).where(QuoteLine.quote_id == quote_id)
            ).scalars()
        }
        rows = [
            row for row in rows if row.line_id is not None and by_line.get(row.line_id) == wanted
        ]
    if not rows:
        raise _ReviewerError(
            f"no current finding of rule {rule_code!r} on this quotation; only the findings "
            "of the most recent evaluation can be overridden"
        )
    blocking = [row for row in rows if Severity(row.severity) is Severity.BLOCKING]
    if blocking:
        raise _ReviewerError(
            f"{rule_code} is a BLOCKING finding and cannot be overridden. Spec §8.1 makes "
            "blocking mean the quotation stops regardless of completeness or confidence; "
            "reject or abandon the quotation instead."
        )
    return rows


def _prior_key(task: ReviewTask, key: str) -> list[Any]:
    existing = (task.payload or {}).get(key)
    return list(existing) if isinstance(existing, list) else []


# ---------------------------------------------------------------------------
# POST /review/{task_id}/escalate  and  /dismiss
# ---------------------------------------------------------------------------


@router.post("/review/{task_id}/escalate", response_class=HTMLResponse)
async def escalate(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> HTMLResponse:
    """Force-escalate: the reviewer stops the loop rather than letting it continue.

    The task stays **open** — a force-escalation is not a resolution, it is a
    refusal to let the agent try again — and the run is parked with no wake, so
    spec §4.7's sweep never picks the quotation up. The quotation is moved to
    ``IN_REVIEW`` when spec §3.4 draws an edge there and left where it is when it
    does not, which is stated on the result page rather than papered over.
    """
    task = _task(session, task_id)
    quote = _quote_of(session, task)
    form = await _posted(request)
    try:
        _pending(task)
    except _ReviewerError as exc:
        return _rejected(request, task, quote, exc)

    reviewer = _reviewer(form)
    reason = form.get("reason", "").strip()
    now = clock.now()
    moved = "already IN_REVIEW"
    if quote.status is not QuoteStatus.IN_REVIEW:
        # Asked of the graph rather than attempted and caught: an
        # ``InvalidTransition`` here would have to be rolled back, and rolling
        # back is not something a route should do to make a message nicer.
        if can_transition(quote.status, QuoteStatus.IN_REVIEW):
            QuoteRepository(clock).transition(
                session,
                quote.id,
                QuoteStatus.IN_REVIEW,
                reason=reason or "reviewer force-escalated",
                payload={"action": "FORCE_ESCALATE", "review_task_id": task.id},
            )
            moved = f"moved to {QuoteStatus.IN_REVIEW.value}"
        else:
            moved = (
                f"left at {quote.status.value}: spec §3.4 draws no edge from there to "
                f"{QuoteStatus.IN_REVIEW.value}"
            )

    runs = AgentRunRepository()
    if runs.get(session, quote.id) is not None:
        runs.set_state(session, quote.id, "ESCALATED")
        runs.set_last_action(session, quote.id, "REVIEW:FORCE_ESCALATE")
        # NULL: an escalated run waits for a person, not for a clock.
        runs.set_next_wake(session, quote.id, None)

    run_id, round_no = _run_ids(session, quote.id)
    EventEmitter(clock).action(
        session,
        quote_id=quote.id,
        payload=ActionPayload(
            action="FORCE_ESCALATE",
            quote_status=quote.status.value,
            run_state=_run_state(session, quote.id),
            detail=_jsonable(
                {
                    "review_task_id": task.id,
                    "reviewer": reviewer,
                    "reason": reason or None,
                    "task_status": task.status,
                    "quote_moved": moved,
                }
            ),
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )
    session.commit()
    return _result(
        request,
        task=task,
        quote=quote,
        heading="force-escalated",
        applied=_state_of(session, quote, settings),
        reentry=Reentry(False, "a force-escalation stops the loop; it does not re-enter it"),
        note=f"The task stays open. Quotation {moved}. The run is parked with no next wake.",
    )


@router.post("/review/{task_id}/dismiss", response_class=HTMLResponse)
async def dismiss(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> HTMLResponse:
    """Close the task without changing the quotation.

    ``DISMISSED`` and not ``RESOLVED``: spec §9.1 gives the column three values
    and the difference between them is whether anything was done. A dismissal
    says the reviewer looked and there was nothing to correct — so the quotation
    keeps its status and the run keeps its state, and the queue loses a row it
    would otherwise show forever.
    """
    task = _task(session, task_id)
    quote = _quote_of(session, task)
    form = await _posted(request)
    try:
        _pending(task)
    except _ReviewerError as exc:
        return _rejected(request, task, quote, exc)

    reviewer = _reviewer(form)
    reason = form.get("reason", "").strip()
    now = clock.now()
    task.status = ReviewStatus.DISMISSED.value
    task.resolved_at_virtual = now
    task.resolved_by = reviewer
    session.flush()

    run_id, round_no = _run_ids(session, quote.id)
    EventEmitter(clock).action(
        session,
        quote_id=quote.id,
        payload=ActionPayload(
            action="DISMISS",
            quote_status=quote.status.value,
            run_state=_run_state(session, quote.id),
            detail=_jsonable(
                {
                    "review_task_id": task.id,
                    "reviewer": reviewer,
                    "reason": reason or None,
                    "reason_code": task.reason_code,
                }
            ),
        ),
        agent_run_id=run_id,
        round_no=round_no,
        at=now,
    )
    session.commit()
    return _result(
        request,
        task=task,
        quote=quote,
        heading="dismissed",
        applied=_state_of(session, quote, settings),
        reentry=Reentry(False, "a dismissal changes nothing about the quotation"),
        note="The task has left the queue. The quotation and its run are untouched.",
    )

"""The reviewer interface — spec §9.2, plan.md Prompt 32.

**This UI is deliberately ugly and that is a requirement, not an apology.** Spec
§9.2: *"this UI must stay ugly. The reviewer is judged on whether corrections
flow back into the eval set, not on visual design."* Server-rendered Jinja2, no
JavaScript build step, no CSS framework, one stylesheet. Every decision below
that looks unsophisticated was taken on purpose; the effort went into the three
panes being correct and legible instead.

Two views:

``GET /review``
    The queue. Open (``PENDING``) review tasks, newest first on the **virtual**
    clock, filterable by reason code.

``GET /review/{task_id}``
    The working view — source, extraction and reasoning side by side, so a
    reviewer can judge a value against the text it came from without leaving the
    page.

Three things this module has to degrade honestly rather than silently, because
in each case the database cannot answer what spec §9.2 asks for:

**Spans are not persisted.** Seam I3's :class:`~titrate.domain.schemas.ExtractedLine`
carries ``source_spans``, but ``quote_line`` has no column for them
(``domain/repositories.py`` says so where it drops them), and no event type
records them either. So :func:`resolve_spans` takes captured spans where they
exist — it reads any event payload carrying ``source_spans``, which is what a
future persistence seam would write — and otherwise *locates* the value in the
raw text by exact, boundary-anchored substring search. Located spans are
labelled ``located`` in the markup and in the legend, never mixed in with
``captured`` ones, and every present field for which neither worked is listed
under the pane by name. A reviewer is told which fields are unhighlighted; they
never have to infer it from an absence of colour.

**There is no quote reference.** Spec §9.2 asks for a "quote ref" column and
``quote`` has no such column (seam I3's ``QuoteDocument.quote_ref`` is not
persisted). The queue shows the source document's own name from ``source_uri``,
with the quote's short id beside it, which is what a reviewer can actually match
against a filesystem or an inbox.

**No ``MODEL_CALL`` event is ever written.** ``QuoteEventType`` declares the
member and nothing in ``src/`` emits one (seam I8, Wave 6 report §8). The calls
themselves are not lost, though: ``enrichment/pipeline.py`` serialises every one
of them into the ``STATE_CHANGE`` payload it writes at ``EXTRACTED``, so
:func:`_calls_in` finds them **by shape** — an object carrying the keys
:func:`~titrate.infra.llm.base.model_call_to_dict` writes is a model call
wherever a payload nests it. That also means a ``MODEL_CALL`` event is rendered
correctly the day the emitter lands, with no edit here. Drafting is the
exception and is labelled as one: its cost lives on ``approval_task.cost_usd``
and covers the whole draft including guard-rejected attempts (spec §10.2), which
the row says out loud rather than letting it read as a single call.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.domain.events_model import QuoteEvent
from titrate.domain.models import Quote, QuoteLine, Supplier
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS
from titrate.domain.schemas import ExtractedLine
from titrate.domain.task_models import ApprovalTask, ReviewStatus, ReviewTask
from titrate.infra.clock import Clock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session

__all__ = [
    "ALREADY_CLAIMED",
    "NOT_IN_TEXT",
    "TOO_SHORT",
    "FieldCell",
    "FieldSpan",
    "LineFields",
    "LinePane",
    "QueueRow",
    "Segment",
    "TraceRound",
    "UnlocatedField",
    "highlight",
    "render_age",
    "resolve_spans",
    "router",
]

_HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = _HERE.parent / "templates"
STATIC_DIR = _HERE.parent / "static"
STYLESHEET = STATIC_DIR / "titrate.css"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["review"])

# The three collaborators every view needs, as ``Annotated`` aliases rather than
# defaulted ``Depends(...)`` arguments: the call-in-a-default form trips ruff's
# B008, and these read better at four call sites anyway. All three are existing
# seams — a test overrides them with ``dependency_overrides`` rather than
# patching a module global.
SessionDep = Annotated[Session, Depends(get_session)]
ClockDep = Annotated[Clock, Depends(get_clock)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

# The extracted fields, in spec §3.3's declaration order rather than
# alphabetically: a reviewer reads a line item the way the document states it,
# product first and commercial terms after. Derived from seam I3 and from the
# columns that actually persist, so a field added to either shows up here
# without an edit.
FIELD_ORDER: tuple[str, ...] = tuple(
    name for name in ExtractedLine.model_fields if name in EXTRACTED_LINE_COLUMNS
)

# A located span has to sit on a token boundary. Without the first half,
# ``pack_size`` 100 highlights the first three characters of a quantity of 1000
# and the reviewer is shown confident, wrong provenance. The second half extends
# that through a decimal point in *both* directions — 1.23 must not match inside
# 1.2345, and 2345 must not match its tail — without making a value at the end of
# a sentence unmatchable, which excluding "." outright would do to "CIF.".
_START_BOUNDARY = r"(?<![0-9A-Za-z])(?<![0-9][.,])"
_END_BOUNDARY = r"(?![0-9A-Za-z])(?![.,][0-9])"

# Shorter than this and a "located" span is noise: a single character matches
# somewhere in every document.
_MIN_LOCATABLE = 2

#: What the middle pane's form posts to. plan.md Prompt 33 implements it; until
#: then the template says so beside the button rather than offering a control
#: that looks live and is not.
CORRECT_ENDPOINT = "/review/{task_id}/correct"


# ---------------------------------------------------------------------------
# left pane — the source document and its spans
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class LineFields:
    """One line's extracted values, free of the ORM.

    :func:`resolve_spans` is the one piece of real computation in this module and
    it is kept testable without a database: hand it these and a string.
    """

    line_no: int
    values: Mapping[str, str]


@dataclass(frozen=True, slots=True)
class FieldSpan:
    """Where a field's value sits in the source text, and how we know."""

    line_no: int
    field: str
    start: int
    end: int
    #: ``captured`` — recorded by the extractor at the time it read the value.
    #: ``located`` — found here by exact search *after the fact*. The distinction
    #: is load-bearing: a located span is evidence that the string is in the
    #: document, not evidence that the extractor read it from there.
    origin: str

    @property
    def label(self) -> str:
        return f"line {self.line_no} · {self.field} ({self.origin})"


@dataclass(frozen=True, slots=True)
class UnlocatedField:
    """A field with a value and no span. Rendered under the pane, by name.

    ``reason`` distinguishes the three ways this happens, because they mean
    different things to a reviewer. A value that is *not in the document* is a
    possible extraction error worth looking at; a value whose only occurrence is
    already inside another field's highlight is not — the text is right there,
    it simply cannot be underlined twice. Collapsing the two into "no span"
    would send a reviewer hunting for a problem that is not there.
    """

    line_no: int
    field: str
    value: str
    reason: str

    @property
    def label(self) -> str:
        return f"line {self.line_no} · {self.field} = {self.value}"


#: The three ways a present field ends up with no highlight.
NOT_IN_TEXT = "the value does not appear verbatim in this document"
ALREADY_CLAIMED = "its only occurrence lies inside the span of another field"
TOO_SHORT = "too short to locate unambiguously"


@dataclass(frozen=True, slots=True)
class Segment:
    """A run of source text, highlighted or not."""

    text: str
    span: FieldSpan | None


def resolve_spans(
    raw_text: str,
    lines: Sequence[LineFields],
    captured: Mapping[int, Mapping[str, tuple[int, int]]] | None = None,
) -> tuple[tuple[FieldSpan, ...], tuple[UnlocatedField, ...]]:
    """Spans to highlight, and the fields that could not be given one.

    ``captured`` is ``{line_no: {field: (start, end)}}`` as the extractor saw it.
    Nothing persists that today (see the module docstring), so in practice every
    span here is ``located`` — but the argument exists so that the day spans are
    persisted this function needs no change, and so that the two origins can
    never be conflated in the meantime.

    Overlaps are resolved by taking the longest span at the earliest offset and
    dropping anything that intersects it. Two highlights over the same characters
    cannot both be rendered, and silently nesting them would mislabel one.
    """
    captured = captured or {}
    spans: list[FieldSpan] = []
    unlocated: list[UnlocatedField] = []
    # Claimed regions, so two lines quoting the same value do not both point at
    # its first occurrence.
    taken: list[tuple[int, int]] = []

    for line in lines:
        line_captured = captured.get(line.line_no, {})
        for field in FIELD_ORDER:
            value = line.values.get(field)
            if not value:
                continue
            span = line_captured.get(field)
            if span is not None:
                start, end = span
                if 0 <= start <= end <= len(raw_text):
                    spans.append(FieldSpan(line.line_no, field, start, end, "captured"))
                    taken.append((start, end))
                    continue
                # A captured span that does not fit the document is worse than no
                # span: it would highlight the wrong characters with the higher
                # of the two credibilities. Fall through to locating it.
            found, occurrences = _locate(raw_text, value, taken)
            if found is None:
                unlocated.append(
                    UnlocatedField(
                        line.line_no,
                        field,
                        value,
                        _why_not(value, occurrences),
                    )
                )
                continue
            spans.append(FieldSpan(line.line_no, field, found[0], found[1], "located"))
            taken.append(found)

    ordered = _without_overlaps(spans)
    dropped = {(s.line_no, s.field) for s in spans} - {(s.line_no, s.field) for s in ordered}
    for line in lines:
        for field in FIELD_ORDER:
            if (line.line_no, field) in dropped:
                unlocated.append(
                    UnlocatedField(line.line_no, field, line.values[field], ALREADY_CLAIMED)
                )
    return ordered, tuple(unlocated)


def _why_not(value: str, occurrences: int) -> str:
    if len(value) < _MIN_LOCATABLE:
        return TOO_SHORT
    return ALREADY_CLAIMED if occurrences else NOT_IN_TEXT


def _locate(
    raw_text: str, value: str, taken: Sequence[tuple[int, int]]
) -> tuple[tuple[int, int] | None, int]:
    """The first boundary-anchored occurrence not already claimed, and how many there are.

    The count is what lets the caller tell "this value is not in the document"
    from "this value is in the document, under another field's highlight" — two
    facts a reviewer reacts to completely differently.
    """
    if len(value) < _MIN_LOCATABLE:
        return None, 0
    pattern = re.compile(_START_BOUNDARY + re.escape(value) + _END_BOUNDARY, re.IGNORECASE)
    matches = list(pattern.finditer(raw_text))
    for match in matches:
        window = (match.start(), match.end())
        if not any(_overlaps(window, claim) for claim in taken):
            return window, len(matches)
    return None, len(matches)


def _overlaps(left: tuple[int, int], right: tuple[int, int]) -> bool:
    return left[0] < right[1] and right[0] < left[1]


def _without_overlaps(spans: Iterable[FieldSpan]) -> tuple[FieldSpan, ...]:
    ordered = sorted(spans, key=lambda s: (s.start, -(s.end - s.start), s.field))
    kept: list[FieldSpan] = []
    for span in ordered:
        if kept and span.start < kept[-1].end:
            continue
        kept.append(span)
    return tuple(kept)


def highlight(raw_text: str, spans: Sequence[FieldSpan]) -> tuple[Segment, ...]:
    """Split ``raw_text`` into plain and highlighted segments.

    Returns data rather than markup so that Jinja's autoescaping is what renders
    the document. Building ``<mark>`` tags here would mean escaping the source
    text by hand, and a supplier quotation containing ``<`` is not a hypothetical.
    """
    segments: list[Segment] = []
    cursor = 0
    for span in sorted(spans, key=lambda s: s.start):
        if span.start > cursor:
            segments.append(Segment(raw_text[cursor : span.start], None))
        segments.append(Segment(raw_text[span.start : span.end], span))
        cursor = span.end
    if cursor < len(raw_text):
        segments.append(Segment(raw_text[cursor:], None))
    return tuple(segments)


# ---------------------------------------------------------------------------
# middle pane — the editable table
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class FieldCell:
    """One editable field: its value, its confidence and its provenance tier."""

    field: str
    value: str
    confidence: str
    tier: str
    #: Below ``settings.confidence.auto_accept_min`` **or never scored**. NULL is
    #: not confident: spec §7.4 routes an unscored line to review exactly as it
    #: routes a badly scored one, and a blank cell that read as "fine" would be
    #: the opposite of what the policy did.
    low_confidence: bool
    #: Named by the review task's own ``flagged_fields``.
    flagged: bool
    input_name: str

    @property
    def css_class(self) -> str:
        classes = ["cell"]
        if self.low_confidence:
            classes.append("low-confidence")
        if self.flagged:
            classes.append("flagged")
        if not self.value:
            classes.append("missing")
        return " ".join(classes)


@dataclass(frozen=True, slots=True)
class LinePane:
    """One quote line as the middle pane shows it."""

    line_id: UUID
    line_no: int
    product_text: str
    tier: str
    confidence: str
    cells: tuple[FieldCell, ...]


def _build_line_pane(
    line: QuoteLine, *, flagged: Mapping[str, list[str]], auto_accept_min: Decimal
) -> LinePane:
    scores = line.field_confidence or {}
    line_score = _as_decimal(line.confidence)
    flagged_here = set(flagged.get(str(line.line_no), ()))
    cells = []
    for field in FIELD_ORDER:
        score = _as_decimal(scores.get(field))
        # Falling back to the line's own score is right — spec §7.3 scores a
        # field where it can and the line elsewhere — but the cell says which of
        # the two it is showing. A per-field number that is really the line's
        # would tell a reviewer this field was measured when it was not.
        rendered = f"{score:.3f}" if score is not None else "—"
        if score is None and line_score is not None:
            score = line_score
            rendered = f"{line_score:.3f} (line)"
        cells.append(
            FieldCell(
                field=field,
                value=_render_value(getattr(line, field, None)),
                confidence=rendered,
                tier=line.match_tier or "—",
                low_confidence=score is None or score < auto_accept_min,
                flagged=field in flagged_here,
                input_name=f"line.{line.id}.{field}",
            )
        )
    return LinePane(
        line_id=line.id,
        line_no=line.line_no,
        product_text=line.product_text or "(no product text extracted)",
        tier=line.match_tier or "—",
        confidence="—" if line.confidence is None else f"{Decimal(line.confidence):.3f}",
        cells=tuple(cells),
    )


# ---------------------------------------------------------------------------
# right pane — findings, verbatim, and the trace
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Finding:
    """A ``risk_finding`` row, unabridged.

    Spec §8: *"an operations person must be told exactly which rule fired and on
    what value"*. Every column of the row reaches the template; nothing here
    summarises, reformats or rounds one.
    """

    rule_code: str
    severity: str
    observed_value: str
    expected_bound: str
    message: str
    line_no: str
    created_at_virtual: datetime


@dataclass(frozen=True, slots=True)
class TraceEntry:
    """One ``quote_event``, with its payload shown as it is stored."""

    event_type: str
    action: str
    reason: str
    at_virtual: datetime
    at_real: datetime
    payload: str
    #: The model calls this event's payload carries, so a reviewer reading round
    #: 2 sees what round 2 cost without scrolling to a separate table.
    calls: tuple[ModelCallRow, ...]


@dataclass(frozen=True, slots=True)
class TraceRound:
    """The events of one round, in the order they were written."""

    round_no: int | None
    entries: tuple[TraceEntry, ...]

    @property
    def label(self) -> str:
        return "before round 1" if self.round_no is None else f"round {self.round_no}"


@dataclass(frozen=True, slots=True)
class ModelCallRow:
    """One model call, with its tokens and its cost, as persisted."""

    purpose: str
    model_id: str
    round_no: str
    tokens: str
    cost_usd: str
    source: str


def _round_of(payload: Mapping[str, Any]) -> int | None:
    """The round an event states, or ``None`` if it states none.

    Three places state one, and they are the three the executor writes:
    ``DECISION`` carries the policy's state snapshot, ``ACTION`` carries the
    round it chased for in its detail, and ``MERGE`` carries the reply's own
    round number. ``STATE_CHANGE`` and ``ESCALATION`` state no round at all,
    which is why :func:`_group_rounds` carries the last one forward rather than
    inventing a bucket per event.
    """
    for path in (("state", "round_no"), ("detail", "round_no"), ("reply", "round_no")):
        cursor: Any = payload
        for key in path:
            cursor = cursor.get(key) if isinstance(cursor, Mapping) else None
        if isinstance(cursor, int):
            return cursor
    direct = payload.get("round_no")
    return direct if isinstance(direct, int) else None


def _group_rounds(events: Sequence[QuoteEvent]) -> tuple[TraceRound, ...]:
    """Events in write order, bucketed by the round in force when each was written.

    Events are read in ``created_at_real`` order, which is why the column uses
    ``clock_timestamp()`` — several events of one round share a transaction and a
    transaction-start timestamp would lose their order (``events_model`` says so
    at the column). Rounds appear in the order the run produced them.
    """
    if not events:
        return ()
    buckets: list[TraceRound] = []
    entries: list[TraceEntry] = []
    current: int | None = None
    started = False
    for event in events:
        stated = _round_of(event.payload or {})
        if started and stated is not None and stated != current:
            buckets.append(TraceRound(current, tuple(entries)))
            entries = []
        if stated is not None:
            current = stated
        started = True
        entries.append(_trace_entry(event))
    if entries or not buckets:
        buckets.append(TraceRound(current, tuple(entries)))
    return tuple(buckets)


def _trace_entry(event: QuoteEvent) -> TraceEntry:
    payload = event.payload or {}
    return TraceEntry(
        event_type=event.event_type,
        action=str(payload.get("action") or "—"),
        reason=str(payload.get("reason") or payload.get("reason_code") or "—"),
        at_virtual=event.created_at_virtual,
        at_real=event.created_at_real,
        payload=json.dumps(payload, indent=2, sort_keys=True, default=str),
        calls=_calls_in(event),
    )


# The keys :func:`titrate.infra.llm.base.model_call_to_dict` writes. A payload
# object carrying all of them is a serialised ``ModelCall`` wherever it sits, and
# that shape is what makes the calls findable without this module knowing the
# layout of every payload that embeds one.
_CALL_SHAPE = frozenset({"prompt_tokens", "completion_tokens", "cost_usd", "purpose", "model_id"})


def _calls_in(event: QuoteEvent) -> tuple[ModelCallRow, ...]:
    """Every serialised ``ModelCall`` anywhere in one event's payload.

    Spec §9.2 asks the right pane for "every model call with tokens and cost".
    No ``MODEL_CALL`` event is ever written (seam I8, module docstring), but the
    calls themselves *are* persisted: ``enrichment/pipeline.py`` puts extraction,
    repair, adjudication and consensus calls into the ``STATE_CHANGE`` payload it
    writes at ``EXTRACTED``, nested under ``detail`` and at several depths.

    Found by **shape** rather than by path, for two reasons. A path list would
    have to know every payload layout that embeds a call and would silently stop
    finding one the day a layout changed — and this way, a ``MODEL_CALL`` event
    is read correctly the day the emitter lands, with no edit here.
    """
    found: list[Mapping[str, Any]] = []
    _collect_calls(event.payload or {}, found)
    round_no = _round_of(event.payload or {})
    source = f"{event.event_type} event payload"
    return tuple(_call_row(call, round_no=round_no, source=source) for call in found)


def _collect_calls(node: Any, found: list[Mapping[str, Any]]) -> None:  # noqa: ANN401
    if isinstance(node, Mapping):
        if set(node) >= _CALL_SHAPE:
            found.append(node)
            return
        for value in node.values():
            _collect_calls(value, found)
        return
    if isinstance(node, list | tuple):
        for value in node:
            _collect_calls(value, found)


def _call_row(call: Mapping[str, Any], *, round_no: int | None, source: str) -> ModelCallRow:
    cached = call.get("cache_read_tokens") or 0
    written = call.get("cache_creation_tokens") or 0
    tokens = f"{call.get('prompt_tokens')} in / {call.get('completion_tokens')} out"
    if cached or written:
        tokens += f" ({cached} cache read, {written} cache write)"
    return ModelCallRow(
        purpose=str(call.get("purpose") or "—"),
        model_id=str(call.get("model_id") or "—"),
        round_no="—" if round_no is None else str(round_no),
        tokens=tokens,
        # Verbatim: the recorded cost is a string precisely so that no float ever
        # touches it (infra/llm/base.py says so at the key).
        cost_usd=str(call.get("cost_usd")),
        source=source,
    )


def _model_calls(
    rounds: Sequence[TraceRound], approvals: Sequence[ApprovalTask]
) -> tuple[tuple[ModelCallRow, ...], str]:
    """Every call in the trace, plus the drafting costs only ``approval_task`` holds.

    Drafting is the one purpose whose calls are not in an event: the ``ACTION``
    payload for a ``CHASE`` names the approval task and not the calls behind it.
    ``approval_task.cost_usd`` is the cost of the **whole** draft, discarded
    guard-rejected attempts included — deliberate, per spec §10.2 — so the row
    says so rather than letting it read as one call.
    """
    rows = [call for round_ in rounds for entry in round_.entries for call in entry.calls]
    for task in sorted(approvals, key=lambda t: t.round_no):
        rows.append(
            ModelCallRow(
                purpose="drafting",
                model_id="—",
                round_no=str(task.round_no),
                tokens="not recorded — no MODEL_CALL event is written (seam I8)",
                cost_usd="—" if task.cost_usd is None else f"{Decimal(task.cost_usd):.6f}",
                source="approval_task.cost_usd (whole draft, rejected attempts included)",
            )
        )
    note = (
        "Calls are read out of the event payloads that carry them. There is no "
        "MODEL_CALL event in this database — QuoteEventType declares the member "
        "and nothing writes one yet (seam I8) — so a call made by a stage that "
        "records nothing would not appear here at all."
    )
    return tuple(rows), note


def _total_cost(rows: Sequence[ModelCallRow]) -> str:
    """The sum of what could be summed, and a count of what could not."""
    total = Decimal("0")
    unknown = 0
    for row in rows:
        amount = _as_decimal(row.cost_usd)
        if amount is None:
            unknown += 1
            continue
        total += amount
    rendered = f"{total:.6f}"
    return rendered if not unknown else f"{rendered} (+{unknown} with no recorded cost)"


# ---------------------------------------------------------------------------
# shared rendering helpers
# ---------------------------------------------------------------------------


def render_age(delta: timedelta) -> str:
    """A virtual age, in the units a reviewer thinks in.

    Spec §6: the business timeline is the **virtual** one, so this is measured
    against the injected :class:`~titrate.infra.clock.Clock` and not against wall
    time. A negative age is reported as such rather than as ``0``: it means the
    request's clock is behind the queue — a real state of affairs when a
    ``SystemClock`` serves a demo whose quotations live in simulated time — and
    silently clamping it would make a stale clock invisible.
    """
    if delta < timedelta(0):
        return "clock is behind this task"
    days = delta.days
    hours, remainder = divmod(delta.seconds, 3600)
    minutes = remainder // 60
    if days:
        return f"{days}d {hours}h"
    if hours:
        return f"{hours}h {minutes}m"
    return f"{minutes}m"


def _render_value(value: Any) -> str:  # noqa: ANN401 - column values are genuinely open
    if value is None:
        return ""
    if isinstance(value, Decimal):
        # normalize() then a plain str, so 500.00 reads as 500 and 1.2345 keeps
        # every digit. A float here would round money in the display.
        normalised = value.normalize()
        return f"{normalised:f}"
    return str(value)


def _as_decimal(value: Any) -> Decimal | None:  # noqa: ANN401 - JSONB scores are open
    if value is None:
        return None
    try:
        return Decimal(str(value))
    except (ArithmeticError, ValueError):
        return None


def _quote_ref(quote: Quote) -> str:
    """The best handle this schema has on a quotation. See the module docstring."""
    name = quote.source_uri.rstrip("/").rsplit("/", 1)[-1]
    return name or str(quote.id)[:8]


def _flagged_fields(task: ReviewTask) -> dict[str, list[str]]:
    flagged = (task.payload or {}).get("flagged_fields")
    if not isinstance(flagged, Mapping):
        return {}
    return {str(key): [str(name) for name in value] for key, value in flagged.items()}


def _flagged_count(task: ReviewTask) -> int:
    return sum(len(names) for names in _flagged_fields(task).values())


def _captured_spans(events: Sequence[QuoteEvent]) -> dict[int, dict[str, tuple[int, int]]]:
    """Spans an event recorded, if any event ever does.

    Nothing writes these today — ``quote_line`` has no column for them and the
    extraction event carries provenance *tiers* rather than offsets. Found by
    shape, like the model calls: any object stating a ``line_no`` and a
    ``source_spans`` map is one, wherever a payload nests it. Reading them costs
    one walk over rows this view has already fetched, and means the left pane
    starts showing captured spans the day extraction persists them rather than
    needing this file edited at the same time.
    """
    captured: dict[int, dict[str, tuple[int, int]]] = {}
    for event in events:
        _collect_spans(event.payload or {}, captured)
    return captured


def _collect_spans(  # noqa: ANN401 - payloads are genuinely open
    node: Any, captured: dict[int, dict[str, tuple[int, int]]]
) -> None:
    if isinstance(node, Mapping):
        spans = node.get("source_spans")
        line_no = node.get("line_no")
        if isinstance(spans, Mapping) and isinstance(line_no, int):
            for field, span in spans.items():
                if isinstance(span, list | tuple) and len(span) == 2:
                    captured.setdefault(line_no, {})[str(field)] = (int(span[0]), int(span[1]))
            return
        for value in node.values():
            _collect_spans(value, captured)
        return
    if isinstance(node, list | tuple):
        for value in node:
            _collect_spans(value, captured)


# ---------------------------------------------------------------------------
# views
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QueueRow:
    """One row of ``GET /review``."""

    task_id: UUID
    quote_ref: str
    quote_short_id: str
    supplier: str
    reason_code: str
    age: str
    created_at_virtual: datetime
    flagged_field_count: int


@router.get("/static/titrate.css", include_in_schema=False)
async def stylesheet() -> FileResponse:
    """The one stylesheet, served by the router that needs it.

    Serving it from here rather than mounting ``StaticFiles`` in ``main.py`` keeps
    the wiring this feature needs to exactly one line — ``include_router`` — in a
    file this task does not own (AGENT_CONTRACT §6).
    """
    return FileResponse(STYLESHEET, media_type="text/css")


@router.get("/review", response_class=HTMLResponse)
async def review_list(
    request: Request,
    session: SessionDep,
    clock: ClockDep,
    reason_code: Annotated[str | None, Query()] = None,
) -> HTMLResponse:
    """Open review tasks, newest first on the virtual clock, filterable by reason."""
    stmt = (
        select(ReviewTask, Quote, Supplier)
        .join(Quote, Quote.id == ReviewTask.quote_id)
        .join(Supplier, Supplier.id == Quote.supplier_id)
        .where(ReviewTask.status == ReviewStatus.PENDING.value)
        .order_by(ReviewTask.created_at_virtual.desc(), ReviewTask.created_at.desc())
    )
    if reason_code:
        stmt = stmt.where(ReviewTask.reason_code == reason_code)

    now = clock.now()
    rows = [
        QueueRow(
            task_id=task.id,
            quote_ref=_quote_ref(quote),
            quote_short_id=str(quote.id)[:8],
            supplier=supplier.name,
            reason_code=task.reason_code,
            age=render_age(now - task.created_at_virtual),
            created_at_virtual=task.created_at_virtual,
            flagged_field_count=_flagged_count(task),
        )
        for task, quote, supplier in session.execute(stmt).all()
    ]

    # Every reason with an open task, not just the ones surviving the filter —
    # a filter that hid its own way back would be a trap.
    reasons = list(
        session.execute(
            select(ReviewTask.reason_code)
            .where(ReviewTask.status == ReviewStatus.PENDING.value)
            .distinct()
            .order_by(ReviewTask.reason_code)
        ).scalars()
    )
    return templates.TemplateResponse(
        request,
        "review_list.html",
        {"rows": rows, "reasons": reasons, "reason_code": reason_code, "now_virtual": now},
    )


@router.get("/review/{task_id}", response_class=HTMLResponse)
async def review_detail(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> HTMLResponse:
    """The three-pane working view of spec §9.2."""
    task = session.get(ReviewTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"no review task {task_id}")
    quote = session.get(Quote, task.quote_id)
    if quote is None:  # pragma: no cover - review_task.quote_id is a CASCADE FK
        raise HTTPException(status_code=404, detail=f"no quote {task.quote_id}")
    supplier = session.get(Supplier, quote.supplier_id)

    lines = list(
        session.execute(
            select(QuoteLine).where(QuoteLine.quote_id == quote.id).order_by(QuoteLine.line_no)
        ).scalars()
    )
    events = list(
        session.execute(
            select(QuoteEvent)
            .where(QuoteEvent.quote_id == quote.id)
            .order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        ).scalars()
    )
    findings = list(
        session.execute(
            select(RiskFindingRow)
            .where(RiskFindingRow.quote_id == quote.id)
            .order_by(RiskFindingRow.created_at_virtual, RiskFindingRow.rule_code)
        ).scalars()
    )
    approvals = list(
        session.execute(select(ApprovalTask).where(ApprovalTask.quote_id == quote.id)).scalars()
    )

    raw_text = quote.raw_text or ""
    line_fields = [
        LineFields(
            line_no=line.line_no,
            values={
                field: _render_value(getattr(line, field, None))
                for field in FIELD_ORDER
                if getattr(line, field, None) is not None
            },
        )
        for line in lines
    ]
    spans, unlocated = resolve_spans(raw_text, line_fields, _captured_spans(events))

    flagged = _flagged_fields(task)
    panes = [
        _build_line_pane(line, flagged=flagged, auto_accept_min=settings.confidence.auto_accept_min)
        for line in lines
    ]

    line_no_by_id = {line.id: line.line_no for line in lines}
    rounds = _group_rounds(events)
    calls, calls_note = _model_calls(rounds, approvals)
    context = {
        "task": task,
        "quote": quote,
        "quote_ref": _quote_ref(quote),
        "supplier": supplier,
        "age": render_age(clock.now() - task.created_at_virtual),
        "segments": highlight(raw_text, spans),
        "spans": spans,
        "unlocated": unlocated,
        "has_captured_spans": any(span.origin == "captured" for span in spans),
        "lines": panes,
        "auto_accept_min": f"{settings.confidence.auto_accept_min:.3f}",
        "findings": [
            Finding(
                rule_code=row.rule_code,
                severity=row.severity,
                observed_value=row.observed_value,
                expected_bound=row.expected_bound,
                message=row.message,
                line_no=(
                    "quote-level"
                    if row.line_id is None
                    else f"line {line_no_by_id.get(row.line_id, '?')}"
                ),
                created_at_virtual=row.created_at_virtual,
            )
            for row in findings
        ],
        "rounds": rounds,
        "model_calls": calls,
        "model_calls_note": calls_note,
        "model_calls_total": _total_cost(calls),
        "correct_action": CORRECT_ENDPOINT.format(task_id=task.id),
        "payload_json": json.dumps(task.payload or {}, indent=2, sort_keys=True, default=str),
    }
    return templates.TemplateResponse(request, "review_detail.html", context)

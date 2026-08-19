"""Spec §10.2 — the ten metrics, computed from the trace and nothing else.

**Every function here is pure over a sequence of
:class:`~titrate.telemetry.trace.TracedEvent`.** No session, no repository, no
counter incremented at a call site. That is the whole design and it is the
reason the module is worth having: a metric maintained beside the system it
measures drifts from it silently — the moment one code path forgets to
increment, the number stays plausible and stops being true. A metric *derived*
from the append-only trace cannot drift, because the trace is the same evidence
the review UI renders and the audit test (plan.md Prompt 35) holds to account.
If a number here is wrong, the trace is wrong, and something else fails first.

Two consequences follow, and both are deliberate.

**A metric with no evidence reports "no evidence", never zero.** Every rate is a
:class:`Rate` — a numerator, a denominator, and ``None`` when the denominator is
empty. A confidently-wrong rate rendering ``0.0%`` because nothing was ever
recorded looks exactly like a system that is never confidently wrong, and spec
§10.3 says that failure — silent, plausible wrongness — is the one this project
exists to instrument. So the dashboard prints ``—`` and says how many
observations it had.

**Where the trace does not yet carry a fact, the metric says so rather than
inventing it.** Three of the ten read a compatibility path today, each marked
``COMPAT`` at the code that does it: model-call costs fall back to the
``ModelCall`` objects ``enrichment/pipeline.py`` nests in its ``STATE_CHANGE``
payload for quotations that predate ``MODEL_CALL`` rows; risk rule codes fall
back to the ``ASSESSED`` transition payload and to ``DECISION`` state snapshots,
because ``RISK_EVAL`` still has no writer anywhere in ``src/``; and approval
decisions are read by shape from whatever event Prompt 34's approvals UI writes.
Each fallback is per quotation and is counted, so the dashboard can state how
many quotations it reconstructed rather than measured.

**Ground truth for extraction accuracy is the reviewer.** Spec §10.2 scores
extraction "against ground truth on the held-out set", and that comparison needs
the extracted *values*, which the trace does not carry — no event records what a
field's value was, only its provenance, its confidence and, when a reviewer
changed it, both sides of the change. The held-out comparison therefore stays in
``eval/`` where the golden documents live (plan.md Prompt 38). What this module
computes is the production half of the same question: on quotations a reviewer
adjudicated, which fields did they let stand and which did they correct. That is
ground truth "where available" in the only sense a running system has.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Final, Literal
from uuid import UUID

from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEventType
from titrate.telemetry.trace import TracedEvent

__all__ = [
    "APPROVAL_DECISION_SHAPE",
    "MODEL_CALL_SHAPE",
    "ApprovalEdits",
    "ConfidentlyWrong",
    "ConfidentlyWrongField",
    "CorrectionRecord",
    "CostPerQuote",
    "Dashboard",
    "ExtractionAccuracy",
    "FieldAccuracy",
    "LatencyClock",
    "LatencyStats",
    "PurposeCost",
    "QuoteLatency",
    "Rate",
    "RiskTriggerRates",
    "RoundsToResolution",
    "RuleTrigger",
    "TierDistribution",
    "TierShare",
    "Window",
    "abandonment_rate",
    "approval_edit_rate",
    "compute_dashboard",
    "confidently_wrong_rate",
    "corrections",
    "cost_per_quote",
    "escalation_rate",
    "field_extraction_accuracy",
    "in_window",
    "latency_percentiles",
    "match_tier_distribution",
    "mean_rounds_to_resolution",
    "quotes_seen",
    "risk_rule_trigger_rate",
]

#: Rates are carried to four places and rendered as percentages. Four, not two:
#: a confidently-wrong rate of 0.0003 is a different fact from zero, and spec
#: §10.3 fires an alert on a single occurrence.
_RATE_PLACES: Final = Decimal("0.0001")
#: Money keeps the ledger's six places (``numeric(10,6)``, AGENT_CONTRACT §3.1).
_MONEY_PLACES: Final = Decimal("0.000001")

#: The keys :func:`titrate.infra.llm.base.model_call_to_dict` writes. An object
#: carrying all of them is a serialised ``ModelCall`` wherever it is nested —
#: the same shape test the review UI's trace pane uses, and the reason a
#: quotation processed before ``MODEL_CALL`` rows existed still has a cost.
MODEL_CALL_SHAPE: Final = frozenset(
    {"prompt_tokens", "completion_tokens", "cost_usd", "purpose", "model_id"}
)

#: The shape an approval decision takes in the trace. **This is a contract with
#: plan.md Prompt 34's approvals UI**, published here because the metric cannot
#: be computed without it: an approval that is dispatched without writing one of
#: these is invisible, and an invisible approval makes the edit rate read low
#: rather than unknown. Three keys, all required — ``approval_task_id`` (which
#: task), ``decision`` (``APPROVED``/``REJECTED``), ``edited`` (whether the
#: reviewer changed the body before it went out).
APPROVAL_DECISION_SHAPE: Final = frozenset({"approval_task_id", "decision", "edited"})

_APPROVED: Final = "APPROVED"
_REJECTED: Final = "REJECTED"

#: Action names as ``orchestration/executor.ACTION_NAMES`` writes them. Spelled
#: out rather than imported: telemetry is layer 6 and the executor is layer 5,
#: so the import would run the right way — but it would also drag the ORM and
#: the whole agent core into the closure of a module whose entire point is that
#: it is a pure function over rows. ``tests/telemetry/test_metrics.py`` asserts
#: the two agree, which is the coupling made visible instead of implicit.
_ACCEPT: Final = "ACCEPT"
_CHASE: Final = "CHASE"
_ESCALATE: Final = "ESCALATE"
_ABANDON: Final = "ABANDON"
_TERMINAL_ACTIONS: Final = frozenset({_ACCEPT, _ESCALATE, _ABANDON})


# --------------------------------------------------------------- the time window


class Window(StrEnum):
    """The dashboard's time selector, measured on the **virtual** clock.

    Virtual because spec §6 says the business timeline is the simulated one: a
    five-day chase that replays in eight seconds of wall clock is five days of
    supplier patience, and a "last 24 hours" window measured on the wall clock
    would show the whole corpus every time.
    """

    LAST_24H = "24h"
    LAST_7D = "7d"
    ALL = "all"

    @property
    def delta(self) -> timedelta | None:
        """How far back the window reaches, or ``None`` for all of history."""
        match self:
            case Window.LAST_24H:
                return timedelta(hours=24)
            case Window.LAST_7D:
                return timedelta(days=7)
            case _:
                return None

    @property
    def label(self) -> str:
        match self:
            case Window.LAST_24H:
                return "last 24h (virtual)"
            case Window.LAST_7D:
                return "last 7d (virtual)"
            case _:
                return "all time"


def in_window(
    events: Iterable[TracedEvent], *, now: datetime, window: Window
) -> tuple[TracedEvent, ...]:
    """The events inside ``window``, ordered as they arrived.

    Filtering on ``created_at_virtual`` rather than on the row's wall clock, and
    keeping the caller's order rather than re-sorting: :meth:`TraceReader.events`
    already orders by ``created_at_real`` then primary key, which is the total
    order every reader downstream depends on.
    """
    delta = window.delta
    if delta is None:
        return tuple(events)
    cutoff = now - delta
    return tuple(event for event in events if event.created_at_virtual >= cutoff)


# ------------------------------------------------------------------- primitives


@dataclass(frozen=True, slots=True)
class Rate:
    """A ratio that knows the difference between zero and nothing.

    ``rate`` is ``None`` when the denominator is empty, and every renderer shows
    that as ``—``. This is the single most important line in the module: a rate
    that returned ``0`` for "no observations" would make an unmeasured system
    indistinguishable from a perfect one, which is exactly the silent failure
    spec §10.3 instruments against.
    """

    numerator: int
    denominator: int

    @property
    def rate(self) -> Decimal | None:
        if self.denominator == 0:
            return None
        return (Decimal(self.numerator) / Decimal(self.denominator)).quantize(_RATE_PLACES)

    @property
    def percent(self) -> str:
        value = self.rate
        return "—" if value is None else f"{value * 100:.2f}%"

    @property
    def measured(self) -> bool:
        return self.denominator > 0


def quotes_seen(events: Iterable[TracedEvent]) -> tuple[UUID, ...]:
    """Every quotation the stream mentions, in first-seen order.

    The denominator of "escalated ÷ received" and of "abandoned ÷ received". A
    quotation reaches the trace by being received — ``QuoteRepository.create``
    writes the row and the first transition writes the event — so appearing here
    *is* having been received.
    """
    seen: dict[UUID, None] = {}
    for event in events:
        seen.setdefault(event.quote_id, None)
    return tuple(seen)


def _by_quote(events: Iterable[TracedEvent]) -> dict[UUID, list[TracedEvent]]:
    grouped: dict[UUID, list[TracedEvent]] = {}
    for event in events:
        grouped.setdefault(event.quote_id, []).append(event)
    return grouped


def _of_type(events: Iterable[TracedEvent], event_type: QuoteEventType) -> tuple[TracedEvent, ...]:
    return tuple(event for event in events if event.event_type is event_type)


def _detail(event: TracedEvent) -> Mapping[str, Any]:
    """A transition payload's ``detail`` subtree, which is where callers' data lives."""
    detail = event.payload.get("detail")
    return detail if isinstance(detail, Mapping) else {}


def _as_decimal(value: Any) -> Decimal | None:  # noqa: ANN401 - JSONB is genuinely open
    """A JSONB scalar as a ``Decimal``, or ``None`` if it is not a number.

    ``str(value)`` before ``Decimal(...)`` on purpose: a score that reached JSONB
    as a JSON number comes back as a ``float``, and ``Decimal(0.85)`` is not
    ``Decimal("0.85")``. Everything this project writes is a string; this handles
    a row written by something that was not.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        return Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None


def _mapping(value: Any) -> Mapping[str, Any]:  # noqa: ANN401 - JSONB subtree
    return value if isinstance(value, Mapping) else {}


def _sequence(value: Any) -> Sequence[Any]:  # noqa: ANN401 - JSONB subtree
    return value if isinstance(value, list | tuple) else ()


# ------------------------------------------------- what the extraction event says


@dataclass(frozen=True, slots=True)
class _ExtractedLine:
    """One line as the ``EXTRACTED`` transition recorded it.

    ``fields`` is every field the extractor produced a value for; ``scores`` is
    the confidence of those it scored. The two are separate because a pipeline
    with no ``LineScorer`` writes the first and not the second, and a field with
    no score is not a field with a score of zero (spec §7.4 routes both to a
    human, and the review UI marks them differently).
    """

    fields: tuple[str, ...]
    scores: Mapping[str, Decimal]
    overall: Decimal | None

    def confidence_of(self, field: str) -> Decimal | None:
        """The field's own score, falling back to the line's.

        Spec §7.3 scores a field where it can and the line elsewhere, and the
        review UI's cells show the same fallback. Using only per-field scores
        here would shrink the confidently-wrong denominator to the fields that
        happened to be scored individually and inflate the rate.
        """
        return self.scores.get(field, self.overall)


def _extraction_lines(stream: Sequence[TracedEvent]) -> tuple[_ExtractedLine, ...]:
    """The per-line extraction record of one quotation, or empty.

    Read from the ``STATE_CHANGE`` into ``EXTRACTED`` that ``enrichment/pipeline``
    writes. A quotation transitions into ``EXTRACTED`` a second time when a
    supplier reply is merged, but that event carries only the merge id — so the
    **last** extraction event that actually carries provenance or confidence
    wins, which is the most recent reading of the document.
    """
    latest: tuple[_ExtractedLine, ...] = ()
    for event in stream:
        if event.event_type is not QuoteEventType.STATE_CHANGE:
            continue
        if event.payload.get("to") != QuoteStatus.EXTRACTED.value:
            continue
        detail = _detail(event)
        provenance = _sequence(_mapping(detail.get("provenance")).get("lines"))
        confidence = _mapping(detail.get("confidence"))
        scored = _sequence(confidence.get("lines")) if confidence.get("scored") else ()
        if not provenance and not scored:
            continue
        lines: list[_ExtractedLine] = []
        for index in range(max(len(provenance), len(scored))):
            line_scores = _mapping(scored[index] if index < len(scored) else None)
            fields = _mapping(line_scores.get("fields"))
            stated = _mapping(provenance[index] if index < len(provenance) else None)
            # Provenance names the fields the extractor produced a value for;
            # where it is absent the scored fields are the only inventory there
            # is. Union rather than either alone: a field can be scored without
            # provenance (the extractor did not say where it read it) and can
            # have provenance without a score (nothing scored the line).
            names = tuple(sorted(set(stated) | set(fields)))
            lines.append(
                _ExtractedLine(
                    fields=names,
                    scores={
                        field: score
                        for field, raw in fields.items()
                        if (score := _as_decimal(raw)) is not None
                    },
                    overall=_as_decimal(line_scores.get("overall")),
                )
            )
        latest = tuple(lines)
    return latest


# ---------------------------------------------------------------- the corrections


@dataclass(frozen=True, slots=True)
class CorrectionRecord:
    """One ``CORRECTION`` event, read.

    ``confidence_at_extraction`` is the field this whole module is built around.
    It is the confidence the value carried **when it was extracted**, carried on
    the event because the correction overwrites ``quote_line.field_confidence``
    on its way past: joining to the column afterwards would read the confidence
    of the *corrected* value, which is a number about the reviewer rather than
    about the agent, and the confidently-wrong rate computed from it would read
    zero forever. Spec §10.3's Alert 2 is the consumer that makes that fatal.
    """

    quote_id: UUID
    field: str
    line_no: int | None
    from_value: str | None
    to_value: str | None
    confidence_at_extraction: Decimal | None
    at_virtual: datetime


def corrections(events: Iterable[TracedEvent]) -> tuple[CorrectionRecord, ...]:
    """Every reviewer correction in the stream.

    The ``correction`` table (spec §9.1) and the ``CORRECTION`` event are written
    in the same flush by the same handler, so reading the event keeps every
    metric here a pure function of one sequence rather than of a table join —
    and keeps the numbers identical either way.
    """
    found: list[CorrectionRecord] = []
    for event in events:
        if event.event_type is not QuoteEventType.CORRECTION:
            continue
        payload = event.payload
        field = payload.get("field")
        if not isinstance(field, str):
            continue
        line_no = payload.get("line_no")
        found.append(
            CorrectionRecord(
                quote_id=event.quote_id,
                field=field,
                line_no=line_no if isinstance(line_no, int) else None,
                from_value=_text_or_none(payload.get("from_value")),
                to_value=_text_or_none(payload.get("to_value")),
                confidence_at_extraction=_as_decimal(payload.get("confidence_at_extraction")),
                at_virtual=event.created_at_virtual,
            )
        )
    return tuple(found)


def _text_or_none(value: Any) -> str | None:  # noqa: ANN401 - JSONB scalar
    return None if value is None else str(value)


# ------------------------------------------------- 1. field extraction accuracy


@dataclass(frozen=True, slots=True)
class FieldAccuracy:
    """One field's agreement with the reviewer, on quotations a reviewer judged."""

    field: str
    judged: int
    corrected: int

    @property
    def accuracy(self) -> Decimal | None:
        if self.judged == 0:
            return None
        return (Decimal(self.judged - self.corrected) / Decimal(self.judged)).quantize(_RATE_PLACES)

    @property
    def percent(self) -> str:
        value = self.accuracy
        return "—" if value is None else f"{value * 100:.2f}%"


@dataclass(frozen=True, slots=True)
class ExtractionAccuracy:
    """Spec §10.2 row 1, on the ground truth a running system actually has."""

    fields: tuple[FieldAccuracy, ...]
    quotes_with_ground_truth: int
    quotes_total: int

    @property
    def judged(self) -> int:
        return sum(field.judged for field in self.fields)

    @property
    def corrected(self) -> int:
        return sum(field.corrected for field in self.fields)

    @property
    def overall(self) -> Rate:
        """Fields left standing ÷ fields judged. A :class:`Rate`, so 0/0 is ``—``."""
        return Rate(self.judged - self.corrected, self.judged)


def field_extraction_accuracy(events: Iterable[TracedEvent]) -> ExtractionAccuracy:
    """Per field: how often the extractor's value survived review.

    **Only quotations a reviewer adjudicated are counted.** A quotation nobody
    looked at carries no ground truth, and counting its fields as correct would
    make the metric a measure of review coverage wearing accuracy's name — it
    would climb every time the agent stopped escalating. A quotation is
    adjudicated when it carries at least one ``CORRECTION`` event: the reviewer
    went through it field by field, changed the ones they changed, and left the
    rest, which is a judgement on every field they saw.

    A reviewer can also *fill in* a field the extractor left empty. That
    correction has no extracted observation behind it, so it would otherwise
    push a field's correction count above its judged count and produce a
    negative accuracy. Omissions are added to the denominator instead: a missed
    field is a wrong answer, not an absent question.
    """
    judged: Counter[str] = Counter()
    corrected: Counter[str] = Counter()
    adjudicated = 0
    grouped = _by_quote(events)
    for stream in grouped.values():
        found = corrections(stream)
        if not found:
            continue
        adjudicated += 1
        for line in _extraction_lines(stream):
            judged.update(line.fields)
        corrected.update(record.field for record in found)

    for field, count in corrected.items():
        omissions = max(0, count - judged[field])
        judged[field] += omissions

    return ExtractionAccuracy(
        fields=tuple(
            FieldAccuracy(field=field, judged=judged[field], corrected=corrected[field])
            for field in sorted(judged)
        ),
        quotes_with_ground_truth=adjudicated,
        quotes_total=len(grouped),
    )


# --------------------------------------------------- 2. match tier distribution


@dataclass(frozen=True, slots=True)
class TierShare:
    tier: str
    lines: int
    share: Decimal | None

    @property
    def percent(self) -> str:
        return "—" if self.share is None else f"{self.share * 100:.2f}%"


@dataclass(frozen=True, slots=True)
class TierDistribution:
    """Spec §10.2 row 2 — the evidence that the cost cascade is a cascade."""

    tiers: tuple[TierShare, ...]
    lines: int
    quotes: int


#: Seam I4's tiers in cascade order, cheapest first, so the table reads as the
#: cascade runs rather than alphabetically. Any tier a payload names and this
#: tuple does not is still rendered, after these.
_TIER_ORDER: Final = ("exact", "fuzzy", "embedding", "llm", "none")


def match_tier_distribution(events: Iterable[TracedEvent]) -> TierDistribution:
    """Which tier resolved each line, over every quotation in the stream.

    Read from the ``EXTRACTED`` transition payload's ``matching.tiers``, which is
    where WAVE_4_REPORT §7 put the match trace after declining to give
    ``quote_line`` one column for a several-part fact.
    """
    counts: Counter[str] = Counter()
    quotes = 0
    for stream in _by_quote(events).values():
        tiers = _tiers_of(stream)
        if not tiers:
            continue
        quotes += 1
        counts.update(tiers)
    total = sum(counts.values())
    ordered = [tier for tier in _TIER_ORDER if tier in counts]
    ordered += sorted(tier for tier in counts if tier not in _TIER_ORDER)
    return TierDistribution(
        tiers=tuple(
            TierShare(
                tier=tier,
                lines=counts[tier],
                share=(
                    None
                    if total == 0
                    else (Decimal(counts[tier]) / Decimal(total)).quantize(_RATE_PLACES)
                ),
            )
            for tier in ordered
        ),
        lines=total,
        quotes=quotes,
    )


def _tiers_of(stream: Sequence[TracedEvent]) -> tuple[str, ...]:
    latest: tuple[str, ...] = ()
    for event in stream:
        if event.event_type is not QuoteEventType.STATE_CHANGE:
            continue
        if event.payload.get("to") != QuoteStatus.EXTRACTED.value:
            continue
        tiers = _sequence(_mapping(_detail(event).get("matching")).get("tiers"))
        if tiers:
            latest = tuple(str(tier) for tier in tiers)
    return latest


# ---------------------------------------------------------- 3. escalation rate


def escalation_rate(events: Iterable[TracedEvent]) -> Rate:
    """Quotations handed to a human ÷ quotations received (spec §10.2 row 3).

    Two ways in, and both count. ``ESCALATION`` is written by the executor's
    ``ESCALATE`` branch; a transition into ``IN_REVIEW`` is written by
    ``enrichment/pipeline`` when extraction fails twice, which escalates a
    quotation that never reached the executor at all. Counting only the event
    would miss exactly the quotations the agent could not read — the ones an
    autonomy figure most needs to include.
    """
    grouped = _by_quote(events)
    escalated = sum(1 for stream in grouped.values() if _was_escalated(stream))
    return Rate(escalated, len(grouped))


def _was_escalated(stream: Sequence[TracedEvent]) -> bool:
    for event in stream:
        if event.event_type is QuoteEventType.ESCALATION:
            return True
        if (
            event.event_type is QuoteEventType.STATE_CHANGE
            and event.payload.get("to") == QuoteStatus.IN_REVIEW.value
        ):
            return True
    return False


# ---------------------------------------------------- 4. confidently-wrong rate


@dataclass(frozen=True, slots=True)
class ConfidentlyWrongField:
    """One field the agent was confident about and a reviewer changed."""

    quote_id: UUID
    line_no: int | None
    field: str
    confidence_at_extraction: Decimal
    from_value: str | None
    to_value: str | None
    at_virtual: datetime


@dataclass(frozen=True, slots=True)
class ConfidentlyWrong:
    """Spec §10.2 row 4 and §10.3's Alert 2 — the metric the layer exists for."""

    threshold: Decimal
    confident_fields: int
    occurrences: tuple[ConfidentlyWrongField, ...]
    corrections_total: int
    corrections_without_confidence: int

    @property
    def rate(self) -> Rate:
        return Rate(len(self.occurrences), self.confident_fields)


def confidently_wrong_rate(
    events: Iterable[TracedEvent], *, threshold: Decimal
) -> ConfidentlyWrong:
    """Fields scored at or above ``threshold`` that a reviewer then corrected.

    **The join is to the confidence recorded at extraction time.** Every
    occurrence is selected on ``CORRECTION.confidence_at_extraction`` — the value
    the field carried when the agent produced it — and never on the confidence
    the line holds now. Getting that backwards is not a rounding error: the
    correction handler recomputes confidence on the value it just wrote, so a
    metric joining to the current score would compare a reviewer's certainty
    against a threshold meant for the agent's, match almost nothing, and report
    a healthy zero forever. That is precisely the silent failure this metric
    exists to catch, so it is asserted directly in the tests.

    ``threshold`` is ``settings.confidence.auto_accept_min`` (0.85 by default,
    which is the number spec §10.2 writes into the metric's definition). It is a
    parameter rather than a constant because it is a config key, and a metric
    that hard-coded it would stop measuring the deployment the day someone
    raised it.

    The denominator is every extracted field whose confidence reached the
    threshold — the population that was auto-accepted without a human ever
    looking, which is what makes the ratio meaningful. Fields on quotations
    nobody reviewed stay in it deliberately: they are the ones most likely to be
    confidently wrong and never found out.
    """
    confident = 0
    for stream in _by_quote(events).values():
        for line in _extraction_lines(stream):
            for field in line.fields:
                score = line.confidence_of(field)
                if score is not None and score >= threshold:
                    confident += 1

    found = corrections(events)
    occurrences = tuple(
        ConfidentlyWrongField(
            quote_id=record.quote_id,
            line_no=record.line_no,
            field=record.field,
            confidence_at_extraction=record.confidence_at_extraction,
            from_value=record.from_value,
            to_value=record.to_value,
            at_virtual=record.at_virtual,
        )
        for record in found
        if record.confidence_at_extraction is not None
        and record.confidence_at_extraction >= threshold
    )
    return ConfidentlyWrong(
        threshold=threshold,
        confident_fields=confident,
        occurrences=occurrences,
        corrections_total=len(found),
        # A correction that never carried the extraction-time confidence cannot
        # be judged either way, and saying how many there are is the difference
        # between a rate that is low and a rate that is uninformed.
        corrections_without_confidence=sum(
            1 for record in found if record.confidence_at_extraction is None
        ),
    )


# ------------------------------------------------------ 5. rounds to resolution


@dataclass(frozen=True, slots=True)
class RoundsToResolution:
    """Spec §10.2 row 5. Both numberings, because they are different questions."""

    resolved_quotes: int
    decisions: int
    chases: int

    @property
    def mean_rounds(self) -> Decimal | None:
        """``DECISION`` events per settled quotation — every look the agent took."""
        if self.resolved_quotes == 0:
            return None
        return (Decimal(self.decisions) / Decimal(self.resolved_quotes)).quantize(Decimal("0.001"))

    @property
    def mean_chases(self) -> Decimal | None:
        """``CHASE`` actions per settled quotation — how often we wrote to a supplier."""
        if self.resolved_quotes == 0:
            return None
        return (Decimal(self.chases) / Decimal(self.resolved_quotes)).quantize(Decimal("0.001"))


def mean_rounds_to_resolution(events: Iterable[TracedEvent]) -> RoundsToResolution:
    """Mean rounds before a quotation settled, over quotations that settled.

    Only settled quotations count — one still mid-loop has a round count that is
    a progress report rather than a result, and averaging it in drags the mean
    towards whatever is in flight. Settled means an ``ACTION`` of ``ACCEPT``,
    ``ESCALATE`` or ``ABANDON``: spec §10.2 says "before ACCEPT or ESCALATE", and
    ``ABANDON`` joins them because it is equally an end.

    ``mean_rounds`` counts decisions, matching ``scripts/run_corpus.py`` and the
    committed ``eval/baselines/end_to_end.json`` exactly, so the dashboard and
    the baseline can be compared without a footnote. ``mean_chases`` is the other
    number the same report prints and is one less per chase-free quotation.
    """
    resolved = 0
    decisions = 0
    chases = 0
    for stream in _by_quote(events).values():
        actions = [
            str(event.payload.get("action", ""))
            for event in _of_type(stream, QuoteEventType.ACTION)
        ]
        if not any(action in _TERMINAL_ACTIONS for action in actions):
            continue
        resolved += 1
        decisions += len(_of_type(stream, QuoteEventType.DECISION))
        chases += sum(1 for action in actions if action == _CHASE)
    return RoundsToResolution(resolved_quotes=resolved, decisions=decisions, chases=chases)


# -------------------------------------------------------------- 6. cost per quote


@dataclass(frozen=True, slots=True)
class PurposeCost:
    purpose: str
    calls: int
    cost: Decimal
    per_quote: Decimal | None


@dataclass(frozen=True, slots=True)
class CostPerQuote:
    """Spec §10.2 row 6 — the economics, split by the tag §10.1 asks every call to carry."""

    quotes: int
    calls: int
    total: Decimal
    purposes: tuple[PurposeCost, ...]
    #: Quotations whose costs came from ``MODEL_CALL`` rows.
    traced_quotes: int
    #: Quotations whose costs were reconstructed from calls nested in other
    #: payloads, because they were processed before the tracing client was wired
    #: in. Shown on the dashboard: a total that is part measurement and part
    #: reconstruction should say which parts.
    reconstructed_quotes: int

    @property
    def per_quote(self) -> Decimal | None:
        if self.quotes == 0:
            return None
        return (self.total / Decimal(self.quotes)).quantize(_MONEY_PLACES)


def cost_per_quote(events: Iterable[TracedEvent]) -> CostPerQuote:
    """Model spend per quotation, split by purpose.

    ``MODEL_CALL`` rows are the source: their four attribution columns are what
    make this a ``GROUP BY`` rather than a JSONB scan, which is the reason spec
    §10.1 asks for the purpose tag at all.

    COMPAT: a quotation with no ``MODEL_CALL`` row at all falls back to the
    serialised ``ModelCall`` objects nested in its other payloads — extraction,
    repair, adjudication and consensus all land in the ``EXTRACTED`` transition
    payload. The fallback is per quotation and only when the traced count is
    zero, so a quotation cannot be billed twice, and the two populations are
    counted separately so the dashboard can say how much of the figure was
    measured and how much reconstructed. It disappears on its own once the
    composition root wraps its client in ``TracingLLMClient``.
    """
    per_purpose: dict[str, list[Decimal]] = {}
    traced_quotes = 0
    reconstructed_quotes = 0
    grouped = _by_quote(events)
    for stream in grouped.values():
        rows = _of_type(stream, QuoteEventType.MODEL_CALL)
        if rows:
            traced_quotes += 1
            for event in rows:
                purpose = event.purpose or _mapping(event.payload).get("purpose") or "unknown"
                per_purpose.setdefault(str(purpose), []).append(event.cost_usd or Decimal("0"))
            continue
        nested = _nested_calls(stream)
        if not nested:
            continue
        reconstructed_quotes += 1
        for purpose, cost in nested:
            per_purpose.setdefault(purpose, []).append(cost)

    quotes = len(grouped)
    purposes = tuple(
        PurposeCost(
            purpose=purpose,
            calls=len(costs),
            cost=sum(costs, Decimal("0")),
            per_quote=(
                None
                if quotes == 0
                else (sum(costs, Decimal("0")) / Decimal(quotes)).quantize(_MONEY_PLACES)
            ),
        )
        for purpose, costs in sorted(per_purpose.items())
    )
    return CostPerQuote(
        quotes=quotes,
        calls=sum(item.calls for item in purposes),
        total=sum((item.cost for item in purposes), Decimal("0")),
        purposes=purposes,
        traced_quotes=traced_quotes,
        reconstructed_quotes=reconstructed_quotes,
    )


def _nested_calls(stream: Sequence[TracedEvent]) -> tuple[tuple[str, Decimal], ...]:
    found: list[Mapping[str, Any]] = []
    for event in stream:
        _collect_shaped(event.payload, MODEL_CALL_SHAPE, found)
    return tuple(
        (str(call.get("purpose", "unknown")), _as_decimal(call.get("cost_usd")) or Decimal("0"))
        for call in found
    )


def _collect_shaped(
    node: Any,  # noqa: ANN401 - a JSONB subtree
    shape: frozenset[str],
    found: list[Mapping[str, Any]],
) -> None:
    """Every mapping in ``node`` carrying at least the keys in ``shape``.

    By shape rather than by path, the same way the review UI finds model calls:
    a path list has to know every payload layout that nests one and stops
    finding them the day a layout changes.
    """
    if isinstance(node, Mapping):
        if shape <= set(node):
            found.append(node)
            return
        for value in node.values():
            _collect_shaped(value, shape, found)
        return
    if isinstance(node, list | tuple):
        for value in node:
            _collect_shaped(value, shape, found)


# ------------------------------------------------------------------ 7. latency


#: Which of ``quote_event``'s two timestamps a latency is measured on. Spec
#: §10.1: "real time debugs the system; virtual time reconstructs the business
#: timeline", and responsiveness is a fact about the system.
LatencyClock = Literal["real", "virtual"]


@dataclass(frozen=True, slots=True)
class QuoteLatency:
    """One quotation's clock, with the supplier's share taken out."""

    quote_id: UUID
    elapsed_ms: int
    supplier_wait_ms: int

    @property
    def working_ms(self) -> int:
        return max(self.elapsed_ms - self.supplier_wait_ms, 0)


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Spec §10.2 row 7 — responsiveness, which is ours to control."""

    quotes: int
    p50_ms: int | None
    p95_ms: int | None
    total_wait_ms: int
    clock: LatencyClock
    per_quote: tuple[QuoteLatency, ...]


def latency_percentiles(
    events: Iterable[TracedEvent], *, clock: LatencyClock = "real"
) -> LatencyStats:
    """p50 / p95 end-to-end per quotation, **excluding supplier wait**.

    The exclusion is structural rather than a subtraction of round gaps. Every
    interval during which the quotation's status was ``AWAITING_SUPPLIER`` is
    removed, and those intervals are read from the ``STATE_CHANGE`` chain — the
    transition into ``AWAITING_SUPPLIER`` opens one and the next transition out
    of it closes it. A quotation still waiting when the stream ends has its wait
    closed at its last event, so time spent waiting is never counted as time
    spent working, even mid-flight. What is left is the agent's own elapsed
    time: extraction, matching, risk, the decision, the draft.

    **Measured on the real clock by default, and the reason is a measurement
    rather than a preference.** The virtual clock does not advance while the
    agent works — ``DemoDriver`` moves it to the next scheduled wake and every
    event of a round is stamped with the same instant — so on a real run a
    virtual reading of this metric is *structurally* zero for every quotation:
    elapsed equals wait, exactly, and the p50 and p95 are both 0. That is not a
    measurement of responsiveness, it is an artefact of how time is simulated.
    The real clock measures what the system actually took, which is what spec
    §10.2 calls responsiveness and what §10.1 says real time is for. In
    production the two agree about the supplier: a supplier who takes two days
    takes two days of both clocks, and both readings exclude it.

    ``clock="virtual"`` is kept because the business timeline is a legitimate
    question — how long a quotation was open, net of the supplier — and because
    a metric that silently picked one clock would be one nobody could check.

    Percentiles are nearest-rank on the sorted values (``ceil(p·n)``), which is
    exact for small n and hand-checkable — an interpolating percentile over nine
    quotations invents a number none of them had.
    """
    latencies: list[QuoteLatency] = []
    for quote_id, stream in _by_quote(events).items():
        ordered = sorted(stream, key=lambda event: _stamp(event, clock))
        last = _stamp(ordered[-1], clock)
        latencies.append(
            QuoteLatency(
                quote_id=quote_id,
                elapsed_ms=_ms(last - _stamp(ordered[0], clock)),
                supplier_wait_ms=_supplier_wait_ms(ordered, last, clock),
            )
        )
    working = sorted(item.working_ms for item in latencies)
    return LatencyStats(
        quotes=len(latencies),
        p50_ms=_percentile(working, Decimal("0.50")),
        p95_ms=_percentile(working, Decimal("0.95")),
        total_wait_ms=sum(item.supplier_wait_ms for item in latencies),
        clock=clock,
        per_quote=tuple(latencies),
    )


def _stamp(event: TracedEvent, clock: LatencyClock) -> datetime:
    return event.created_at_real if clock == "real" else event.created_at_virtual


def _supplier_wait_ms(ordered: Sequence[TracedEvent], last: datetime, clock: LatencyClock) -> int:
    waiting_since: datetime | None = None
    total = timedelta()
    for event in ordered:
        if event.event_type is not QuoteEventType.STATE_CHANGE:
            continue
        target = event.payload.get("to")
        if target == QuoteStatus.AWAITING_SUPPLIER.value:
            # Re-entering the status without leaving it cannot happen (spec §3.4
            # forbids a self-transition), but the guard keeps the earlier — and
            # therefore longer — wait rather than restarting the clock.
            waiting_since = waiting_since or _stamp(event, clock)
        elif waiting_since is not None:
            total += _stamp(event, clock) - waiting_since
            waiting_since = None
    if waiting_since is not None:
        total += last - waiting_since
    return _ms(total)


def _ms(delta: timedelta) -> int:
    return max(int(delta.total_seconds() * 1000), 0)


def _percentile(sorted_values: Sequence[int], fraction: Decimal) -> int | None:
    """Nearest-rank: the ``ceil(fraction · n)``-th smallest value, 1-indexed."""
    if not sorted_values:
        return None
    rank = _ceil_rank(fraction, len(sorted_values))
    return sorted_values[min(max(rank, 1), len(sorted_values)) - 1]


def _ceil_rank(fraction: Decimal, count: int) -> int:
    exact = fraction * Decimal(count)
    floor = int(exact)
    return floor if Decimal(floor) == exact else floor + 1


# ------------------------------------------------------- 8. risk trigger rate


@dataclass(frozen=True, slots=True)
class RuleTrigger:
    rule_code: str
    quotes: int
    rate: Rate


@dataclass(frozen=True, slots=True)
class RiskTriggerRates:
    """Spec §10.2 row 8 — rule calibration, per code."""

    quotes_assessed: int
    rules: tuple[RuleTrigger, ...]


def risk_rule_trigger_rate(events: Iterable[TracedEvent]) -> RiskTriggerRates:
    """How often each spec §8 rule fired, as a share of quotations assessed.

    Per quotation rather than per finding: a rule that fires on six lines of one
    quotation has found one problem, and counting it six times would make a
    long quotation look like a calibration failure.

    COMPAT: ``RISK_EVAL`` is preferred and has **no writer anywhere in ``src/``**
    yet — ``orchestration/pipeline.assess_quote`` folds the summary into the
    ``ASSESSED`` transition payload and the executor's re-evaluation writes
    nothing at all. So the sources are tried in order of directness: ``RISK_EVAL``
    events, then the ``ASSESSED`` payload's ``rule_codes``, then the risk
    findings inside ``DECISION`` state snapshots — which is the only source that
    sees a rule that started firing *after* intake. The day the emitter is wired
    in, the first source wins and the rest go quiet on their own.
    """
    fired: Counter[str] = Counter()
    assessed = 0
    for stream in _by_quote(events).values():
        codes = _rule_codes(stream)
        if codes is None:
            continue
        assessed += 1
        fired.update(codes)
    return RiskTriggerRates(
        quotes_assessed=assessed,
        rules=tuple(
            RuleTrigger(rule_code=code, quotes=count, rate=Rate(count, assessed))
            for code, count in sorted(fired.items(), key=lambda item: (-item[1], item[0]))
        ),
    )


def _rule_codes(stream: Sequence[TracedEvent]) -> frozenset[str] | None:
    """The rules that fired on one quotation, or ``None`` if it was never assessed."""
    from_risk_eval: set[str] = set()
    from_transition: set[str] = set()
    from_decisions: set[str] = set()
    assessed = False

    for event in stream:
        if event.event_type is QuoteEventType.RISK_EVAL:
            assessed = True
            from_risk_eval.update(str(code) for code in _sequence(event.payload.get("rule_codes")))
            from_risk_eval.update(
                str(finding["rule_code"])
                for finding in _sequence(event.payload.get("findings"))
                if isinstance(finding, Mapping) and "rule_code" in finding
            )
        elif (
            event.event_type is QuoteEventType.STATE_CHANGE
            and event.payload.get("to") == QuoteStatus.ASSESSED.value
        ):
            detail = _detail(event)
            if "rule_codes" in detail or "findings" in detail:
                assessed = True
                from_transition.update(str(code) for code in _sequence(detail.get("rule_codes")))
        elif event.event_type is QuoteEventType.DECISION:
            state = _mapping(event.payload.get("state"))
            if "risk_findings" in state:
                assessed = True
                from_decisions.update(
                    str(finding["rule_code"])
                    for finding in _sequence(state.get("risk_findings"))
                    if isinstance(finding, Mapping) and "rule_code" in finding
                )

    if not assessed:
        return None
    if from_risk_eval:
        return frozenset(from_risk_eval)
    return frozenset(from_transition | from_decisions)


# --------------------------------------------------------- 9. abandonment rate


def abandonment_rate(events: Iterable[TracedEvent]) -> Rate:
    """Quotations abandoned ÷ quotations received (spec §10.2 row 9).

    Read from the transition into ``ABANDONED``, not from the ``ABANDON``
    action: an abandonment that failed to move the status is not an
    abandonment, and the status graph is the fact of record (spec §3.4).
    """
    grouped = _by_quote(events)
    abandoned = sum(
        1
        for stream in grouped.values()
        if any(
            event.event_type is QuoteEventType.STATE_CHANGE
            and event.payload.get("to") == QuoteStatus.ABANDONED.value
            for event in stream
        )
    )
    return Rate(abandoned, len(grouped))


# -------------------------------------------------------- 10. approval edit rate


@dataclass(frozen=True, slots=True)
class ApprovalEdits:
    """Spec §10.2's tenth row, which plan.md Prompt 36 adds to the spec's nine.

    A reviewer editing drafts repeatedly is the best signal the drafting prompt
    will ever get (plan.md Prompt 34), and it is only a signal if the edit is
    recorded separately from the approval.
    """

    approved: int
    edited: int
    rejected: int

    @property
    def rate(self) -> Rate:
        return Rate(self.edited, self.approved)


def approval_edit_rate(events: Iterable[TracedEvent]) -> ApprovalEdits:
    """Approvals sent with an edited body ÷ approvals sent.

    COMPAT: approval decisions are found **by shape** —
    :data:`APPROVAL_DECISION_SHAPE` — anywhere in any payload, because the
    approvals UI (plan.md Prompt 34) is a parallel task and ``QuoteEventType``
    has no ``APPROVAL`` member to write into. The shape is published as this
    module's contract with that UI rather than inferred, and the metric reports
    ``approved=0`` — which every renderer shows as ``—``, not as ``0.0%`` —
    until something writes one. An edit rate of zero and an edit rate nobody has
    recorded are different facts and the dashboard must not conflate them.
    """
    approved = 0
    edited = 0
    rejected = 0
    for event in events:
        found: list[Mapping[str, Any]] = []
        _collect_shaped(event.payload, APPROVAL_DECISION_SHAPE, found)
        for decision in found:
            verdict = str(decision.get("decision", "")).upper()
            if verdict == _APPROVED:
                approved += 1
                if bool(decision.get("edited")):
                    edited += 1
            elif verdict == _REJECTED:
                rejected += 1
    return ApprovalEdits(approved=approved, edited=edited, rejected=rejected)


# ------------------------------------------------------------------ the dashboard


@dataclass(frozen=True, slots=True)
class Dashboard:
    """Every spec §10.2 metric over one window — what ``GET /metrics`` renders."""

    window: Window
    now: datetime
    events: int
    quotes: int
    extraction_accuracy: ExtractionAccuracy
    tier_distribution: TierDistribution
    escalation: Rate
    confidently_wrong: ConfidentlyWrong
    rounds: RoundsToResolution
    cost: CostPerQuote
    latency: LatencyStats
    risk: RiskTriggerRates
    abandonment: Rate
    approvals: ApprovalEdits


def compute_dashboard(
    events: Iterable[TracedEvent],
    *,
    now: datetime,
    window: Window = Window.ALL,
    auto_accept_min: Decimal,
) -> Dashboard:
    """All ten metrics, over the events inside ``window``.

    The windowing happens here rather than in the view so that the whole
    dashboard is one pure function of (events, now, window, threshold) and can
    be asserted without a database.
    """
    selected = in_window(events, now=now, window=window)
    return Dashboard(
        window=window,
        now=now,
        events=len(selected),
        quotes=len(quotes_seen(selected)),
        extraction_accuracy=field_extraction_accuracy(selected),
        tier_distribution=match_tier_distribution(selected),
        escalation=escalation_rate(selected),
        confidently_wrong=confidently_wrong_rate(selected, threshold=auto_accept_min),
        rounds=mean_rounds_to_resolution(selected),
        cost=cost_per_quote(selected),
        latency=latency_percentiles(selected),
        risk=risk_rule_trigger_rate(selected),
        abandonment=abandonment_rate(selected),
        approvals=approval_edit_rate(selected),
    )

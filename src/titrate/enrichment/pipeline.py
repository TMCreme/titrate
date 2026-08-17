"""The enrichment entrypoint: a file on disk in, a persisted ``Quote`` out.

``ingest_and_extract`` is the only place the L3 pieces meet — ingestion turns
bytes into text, extraction turns text into structure, the matching cascade turns
a product name into a catalogue identity, selective consensus reads the three
expensive fields a second time, and the repository turns all of it into rows. It
owns none of that work; it owns the *order* of it, and the two facts that order
has to preserve:

**The status change and the evidence for it are one transaction.** The caller
owns the transaction (repositories never open or commit one), so a caller that
rolls back loses the quote, its lines, its status and its event together. There
is no ordering in which a quote is left in ``EXTRACTED`` with nothing extracted.

**Status moves through** :meth:`~titrate.domain.repositories.QuoteRepository.transition`
**or it does not move.** ``Quote.status`` is read-only over a private column and
this module never touches ``_status``; an AST scan over ``src/`` enforces that.
Two destinations are possible from ``RECEIVED``:

* ``EXTRACTED`` — the ordinary path, whether or not a repair was needed.
* ``IN_REVIEW`` with reason ``EXTRACTION_FAILED`` — both attempts produced an
  extraction that would not validate. Spec §4.3 rule 2 keys on that, so the flag
  has to mean exactly "we tried twice and could not read this", never "something
  went wrong".

A supplier is *resolved*, never created. Every quote belongs to a supplier row,
and inventing one for an unrecognised address would put a quote nobody approved
into the same table as the approved ones — precisely what the
``SUPPLIER_NOT_APPROVED`` rule (spec §8.1) exists to catch.

**Matching is on by default and free by construction.** Every persisted line goes
through a :class:`~titrate.enrichment.matching.cascade.MatchingCascade`, and the
default one is ``MatchingCascade(settings=...)`` — tiers 1 and 2 only, the two
that need no collaborator and make no model call. Escalating to the embedding
and adjudication tiers means handing in a cascade built by
:func:`~titrate.enrichment.matching.cascade.build_cascade`, which is the only way
to get them (WAVE_4_REPORT §8). A default that conjured an LLM client would put a
paid call behind every ingestion, which is exactly the wiring Wave 4 declined to
do half of.

**Consensus is off by default, for the same reason and one more.** A second Opus
reading of a whole document is the most expensive optional thing in the system
(AGENT_CONTRACT §5, spec §7.3), so it happens only when a
:class:`~titrate.enrichment.extraction.consensus.ConsensusService` is handed in.
It is also skipped for a document whose extraction failed twice: paying for a
second opinion on a reading already known to be unusable is the spend §7.3 exists
to avoid. **The committed consensus fixtures cover 20 of the 90 training quotes
and no others** — the subset named in ``eval/baselines/consensus.json``, which is
what a $1.03 discretionary budget bought — so a replay run that hands this
function a ``ConsensusService`` for any other document raises ``ReplayMissError``
rather than quietly checking nothing. That is the correct failure: it says the
answer was never bought.

**Confidence is scored by an injected callable, not by an import.** Scoring lives
in ``decision/confidence.py``, which is layer 4; this module is layer 3, and
``scripts/check_layering.py`` rule 1 — the one that is *never* exempted — forbids
the import. So :class:`LineScorer` is a structural seam: the composition root
passes a closure over ``decision.confidence``, and with no scorer the pipeline
writes no confidence and says so in the event payload rather than writing a
number nobody computed. See the ``HANDOFF`` in this wave's report.

**The match trace has nowhere on the row to go, and deliberately still does not.**
``quote_line`` has no column for ``MatchResult.similarity``,
``candidates_considered`` or the per-tier :class:`MatchTrace`, and WAVE_4_REPORT
§7 ruled that it should not grow one: a ``numeric`` column would hold one number
out of the several the trace carries and leave the rest homeless. The whole trace
therefore goes into the transition event's payload, beside the extraction trace
:func:`_event_payload` already writes there — one event per quote, as before.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Protocol, runtime_checkable
from uuid import UUID

from sqlalchemy.orm import Session

from titrate.domain.enums import QuoteStatus
from titrate.domain.errors import DomainError
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.repositories import NewQuote, QuoteRepository, SupplierRepository
from titrate.domain.schemas import ExtractedLine
from titrate.enrichment.extraction.consensus import ConsensusReport, ConsensusService
from titrate.enrichment.extraction.service import ExtractionOutcome, ExtractionService
from titrate.enrichment.extraction.validation import ValidationIssue
from titrate.enrichment.ingestion.service import ingest
from titrate.enrichment.ingestion.types import RawDocument
from titrate.enrichment.matching.cascade import MatchingCascade, MatchTrace
from titrate.enrichment.matching.types import MatchResult
from titrate.infra.clock import Clock, SystemClock
from titrate.infra.config import Settings, get_settings
from titrate.infra.llm.base import LLMClient, ModelCall, model_call_to_dict
from titrate.infra.llm.factory import build_llm_client

__all__ = [
    "EXTRACTED_REASON",
    "EXTRACTION_FAILED_REASON",
    "EXTRACTION_FAILED_COLUMN",
    "Enrichment",
    "LineScore",
    "LineScorer",
    "SupplierNotIdentified",
    "ingest_and_extract",
    "resolve_supplier_id",
]

#: The transition reasons this module writes. ``EXTRACTION_FAILED`` is spelled out
#: rather than imported from ``decision.agent_types.EscalationReason``: enrichment
#: is L3 and decision is L4, so importing it would invert the dependency the
#: layering check enforces. ``tests/enrichment/test_extraction.py`` asserts the
#: two strings are equal, which is the coupling made visible instead of implicit.
EXTRACTED_REASON: Final = "extraction_succeeded"
EXTRACTION_FAILED_REASON: Final = "extraction_failed"

#: The boolean column spec §4.3 rule 2 reads. Not yet on ``quote``: adding it is a
#: model change plus a migration, and migrations are serialised through the wave
#: integrator (AGENT_CONTRACT §6), so this module writes the attribute when it
#: exists and always records the same fact in the transition event, which is
#: queryable today.
EXTRACTION_FAILED_COLUMN: Final = "extraction_failed_after_repair"

# Deliberately conservative: enough to match the addresses the corpus and real
# quotations carry, and not a general RFC 5322 parser. A false positive costs
# nothing — the address is looked up, and an unknown one is simply skipped.
_EMAIL_RE: Final = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


@runtime_checkable
class LineScore(Protocol):
    """What a scorer hands back for one line — structurally ``LineConfidence``.

    ``decision.confidence.LineConfidence`` satisfies this without knowing the
    protocol exists, which is the whole point: the two numbers this module
    persists (``quote_line.confidence`` and ``quote_line.field_confidence``) are
    named here, and nothing else about the scoring rule crosses the layer.
    """

    @property
    def overall(self) -> Decimal: ...

    def as_json(self) -> dict[str, str]: ...


class LineScorer(Protocol):
    """Score one line from its match, its provenance and its second opinion.

    Keyword-only and structural. ``provenance`` maps a field name to the
    extractor's label for it (``"verbatim"`` / ``"normalised"`` / ``"inferred"``);
    ``consensus`` maps a field name to a
    :class:`~titrate.enrichment.extraction.consensus.ConsensusOutcome` *value* —
    the plain string, not the enum, because the enum a scorer built on
    ``decision.confidence`` wants is that package's own copy of it.

    The composition root supplies this. See the module docstring for why it is a
    parameter rather than an import.
    """

    def __call__(
        self,
        *,
        match: MatchResult,
        provenance: Mapping[str, str],
        consensus: Mapping[str, str],
    ) -> LineScore: ...


@dataclass(frozen=True, slots=True)
class Enrichment:
    """What matching, consensus and scoring produced for one quote.

    Returned to nobody — :func:`ingest_and_extract` returns the ``Quote`` — and
    kept as a value anyway, because it is what :func:`_event_payload` renders and
    a test that wants the traces should not have to parse JSON back out of the
    event to get them.
    """

    traces: tuple[MatchTrace, ...]
    consensus: ConsensusReport | None
    scores: tuple[LineScore | None, ...]

    @property
    def matched(self) -> int:
        return sum(1 for trace in self.traces if trace.result.product_id is not None)

    @property
    def cost_usd(self) -> Decimal:
        matching = sum((trace.cost_usd for trace in self.traces), Decimal("0"))
        return matching + (Decimal("0") if self.consensus is None else self.consensus.cost_usd)


class SupplierNotIdentified(DomainError):  # noqa: N818 - it is a DomainError
    """No seeded supplier matches the document, and none was named by the caller.

    Raised before anything is written. Carries every address that was tried,
    because the useful next question is always "which supplier is
    quotes@somewhere.example, and why is it not in the table?".
    """

    def __init__(self, source_uri: str, *, tried: Sequence[str]) -> None:
        self.source_uri = source_uri
        self.tried = tuple(tried)
        addresses = ", ".join(self.tried) if self.tried else "no email address at all"
        super().__init__(
            f"cannot attribute {source_uri} to a supplier: {addresses} matched no supplier row. "
            f"Pass supplier_id= explicitly, or seed the supplier first."
        )


def resolve_supplier_id(
    session: Session,
    document: RawDocument,
    *,
    explicit: UUID | None = None,
    suppliers: SupplierRepository | None = None,
) -> UUID:
    """Which supplier sent this document.

    In order: the caller's ``explicit`` id; the ``From:`` header; then the first
    address in the body that matches a supplier row. The body scan is what makes
    PDFs work — a PDF has no headers, and the sender's address is printed in the
    letterhead — and it is a *lookup*, so an address belonging to nobody moves on
    to the next candidate rather than becoming a new supplier.
    """
    if explicit is not None:
        return explicit

    repository = suppliers if suppliers is not None else SupplierRepository()
    tried: list[str] = []
    for address in _candidate_addresses(document):
        tried.append(address)
        supplier = repository.get_by_email(session, address)
        if supplier is not None:
            return supplier.id
    raise SupplierNotIdentified(document.source_uri, tried=tried)


def _candidate_addresses(document: RawDocument) -> list[str]:
    """Addresses to try, header first, then body order, without duplicates."""
    candidates: list[str] = []
    sender = document.header("from")
    if sender:
        candidates.extend(_EMAIL_RE.findall(sender))
    candidates.extend(_EMAIL_RE.findall(document.text))

    seen: set[str] = set()
    ordered: list[str] = []
    for address in candidates:
        folded = address.lower()
        if folded not in seen:
            seen.add(folded)
            ordered.append(address)
    return ordered


async def ingest_and_extract(
    path: str | Path,
    session: Session,
    *,
    supplier_id: UUID | None = None,
    llm: LLMClient | None = None,
    clock: Clock | None = None,
    settings: Settings | None = None,
    quotes: QuoteRepository | None = None,
    suppliers: SupplierRepository | None = None,
    service: ExtractionService | None = None,
    cascade: MatchingCascade | None = None,
    consensus: ConsensusService | None = None,
    scorer: LineScorer | None = None,
) -> Quote:
    """Read a quotation from disk, extract it, match it, score it, persist it.

    Returns the persisted quote, flushed, with its lines attached — each carrying
    whatever catalogue identity the cascade resolved — and its status already
    moved off ``RECEIVED``. Nothing is committed: the caller owns the transaction,
    so a rollback loses the quote, its lines, their matches, their confidences,
    the status change and the event together.

    Every collaborator is injectable and every *free* default is the production
    one, so a test substitutes a fake model client without the module growing a
    mode switch. The two defaults that are not the production ones are the two
    that spend money — ``cascade`` defaults to the tiers that cannot make a call,
    and ``consensus`` defaults to not running — and both are named in the module
    docstring rather than left to be discovered from a bill.
    """
    resolved_settings = settings if settings is not None else get_settings()
    resolved_clock = clock if clock is not None else SystemClock()
    resolved_llm = llm if llm is not None else build_llm_client(resolved_settings)
    quote_repository = quotes if quotes is not None else QuoteRepository(resolved_clock)
    extraction = service if service is not None else ExtractionService(resolved_llm)
    resolved_cascade = (
        cascade if cascade is not None else MatchingCascade(settings=resolved_settings)
    )

    document = ingest(path, clock=resolved_clock)
    owner = resolve_supplier_id(session, document, explicit=supplier_id, suppliers=suppliers)

    quote = quote_repository.create(
        session,
        NewQuote(
            supplier_id=owner,
            source_type=document.source_type,
            source_uri=document.source_uri,
            raw_text=document.text,
            received_at=resolved_clock.now(),
        ),
    )

    outcome = await extraction.extract(document)
    rows = quote_repository.add_lines(session, quote.id, outcome.document.lines)
    enrichment = await _enrich_lines(
        session,
        rows,
        outcome,
        document_text=document.text,
        cascade=resolved_cascade,
        # A second opinion on an extraction that failed validation twice would be
        # a second opinion on values that are already going to a human.
        consensus=None if outcome.failed_after_repair else consensus,
        scorer=scorer,
        quotes=quote_repository,
    )

    if outcome.failed_after_repair:
        _mark_extraction_failed(quote)
        return quote_repository.transition(
            session,
            quote.id,
            QuoteStatus.IN_REVIEW,
            reason=EXTRACTION_FAILED_REASON,
            payload=_event_payload(outcome, enrichment),
        )

    return quote_repository.transition(
        session,
        quote.id,
        QuoteStatus.EXTRACTED,
        reason=EXTRACTED_REASON,
        payload=_event_payload(outcome, enrichment),
    )


async def _enrich_lines(
    session: Session,
    rows: Sequence[QuoteLine],
    outcome: ExtractionOutcome,
    *,
    document_text: str,
    cascade: MatchingCascade,
    consensus: ConsensusService | None,
    scorer: LineScorer | None,
    quotes: QuoteRepository,
) -> Enrichment:
    """Match every line, check the costly fields once, then write both.

    The order is the one WAVE_4_REPORT §8 specifies and it is not arbitrary.
    Matching first, because the match tier is an input to the line's confidence
    and because it is free. Consensus second and **once per document** — the call
    reads the whole page, so a per-line call would buy the same answer as many
    times as the quote has lines. Persisting last, in one pass, so a line's
    catalogue identity and the confidence computed *from* that identity are
    written in the same statement and cannot disagree.
    """
    traces: list[MatchTrace] = []
    for line in outcome.document.lines:
        _result, trace = await cascade.match_traced(session, line)
        traces.append(trace)

    report = None if consensus is None else await consensus.check(document_text, outcome.document)

    scores: list[LineScore | None] = []
    for index, (row, line) in enumerate(zip(rows, outcome.document.lines, strict=True)):
        result = traces[index].result
        updates: dict[str, Any] = {
            "matched_product_id": result.product_id,
            "match_tier": result.tier.value,
        }
        score = _score_line(scorer, result, outcome, report, index)
        scores.append(score)
        if score is not None:
            updates["confidence"] = score.overall
            updates["field_confidence"] = score.as_json()
        quotes.update_line(session, row.id, **updates)
        _assert_alignment(row, line)

    return Enrichment(traces=tuple(traces), consensus=report, scores=tuple(scores))


def _score_line(
    scorer: LineScorer | None,
    result: MatchResult,
    outcome: ExtractionOutcome,
    report: ConsensusReport | None,
    index: int,
) -> LineScore | None:
    if scorer is None:
        return None
    provenance = (
        dict(outcome.line_provenance[index]) if index < len(outcome.line_provenance) else {}
    )
    consensus: dict[str, str] = {}
    if report is not None and index < len(report.lines):
        consensus = {name: outcome_.value for name, outcome_ in report.lines[index].items()}
    return scorer(match=result, provenance=provenance, consensus=consensus)


def _assert_alignment(row: QuoteLine, line: ExtractedLine) -> None:
    """The persisted row and the extracted line must be the same line.

    ``add_lines`` returns its rows in the order it was given them and
    ``ConsensusReport.lines`` is positionally aligned with ``document.lines``, so
    three sequences are indexed by the same integer here. That is cheap to hold
    and silent to break — a mis-index writes one line's confidence onto another's
    price — so the invariant is checked rather than assumed.
    """
    if row.product_text != line.product_text:
        raise AssertionError(
            f"line alignment lost: row {row.line_no} carries {row.product_text!r} "
            f"but the extracted line at the same index carries {line.product_text!r}"
        )


def _mark_extraction_failed(quote: Quote) -> None:
    """Set the spec §4.3 flag on the row, once the column exists.

    Written defensively on purpose. ``quote.extraction_failed_after_repair`` is a
    new column reported to the wave integrator (AGENT_CONTRACT §6 forbids an
    agent authoring its own migration), so until that migration lands the fact
    lives only in the transition event — which
    :func:`_event_payload` always writes, on every run, whether the column is
    there or not.
    """
    if hasattr(type(quote), EXTRACTION_FAILED_COLUMN):
        setattr(quote, EXTRACTION_FAILED_COLUMN, True)


def _event_payload(outcome: ExtractionOutcome, enrichment: Enrichment) -> Mapping[str, Any]:
    """The trace for one quote: every attempt, every verdict, every cost.

    Every model call is recorded, not just the billable summary, because "how
    many calls did this quote cost" is a question spec §10.2 asks per stage and
    an aggregate cannot answer once a repair is involved.

    ``cost_usd`` is still the *extraction* cost and nothing else — it is read by
    name elsewhere, and quietly widening it to include matching and consensus
    would change a measured number without changing its name. The stage costs sit
    beside it, and ``total_cost_usd`` is their sum.
    """
    return {
        EXTRACTION_FAILED_COLUMN: outcome.failed_after_repair,
        "repaired": outcome.repaired,
        "line_count": len(outcome.document.lines),
        "calls": [_call_payload(call) for call in outcome.calls],
        "cost_usd": outcome.cost_usd,
        "matching_cost_usd": str(sum((t.cost_usd for t in enrichment.traces), Decimal("0"))),
        "consensus_cost_usd": str(
            Decimal("0") if enrichment.consensus is None else enrichment.consensus.cost_usd
        ),
        "total_cost_usd": str(Decimal(str(outcome.cost_usd)) + enrichment.cost_usd),
        "first_attempt_issues": [_issue_payload(issue) for issue in outcome.first_attempt_issues],
        "issues": [_issue_payload(issue) for issue in outcome.issues],
        "provenance": {
            "document": dict(outcome.document_provenance),
            "lines": [dict(line) for line in outcome.line_provenance],
            "gaps": [
                {"line_index": index, "field": name} for index, name in outcome.provenance_gaps
            ],
        },
        "matching": _matching_payload(enrichment),
        "consensus": _consensus_payload(enrichment.consensus),
        "confidence": _confidence_payload(enrichment.scores),
    }


def _matching_payload(enrichment: Enrichment) -> Mapping[str, Any]:
    """The per-line match traces — the only home ``similarity`` has.

    WAVE_4_REPORT §7: no column was added for ``MatchResult.similarity`` or
    ``candidates_considered``, because one ``numeric`` column would hold one
    number out of the several a trace carries. ``MatchTrace.to_dict`` is
    JSON-native and carries all of them, per tier attempted.
    """
    return {
        "matched": enrichment.matched,
        "line_count": len(enrichment.traces),
        "tiers": [trace.result.tier.value for trace in enrichment.traces],
        "traces": [trace.to_dict() for trace in enrichment.traces],
    }


def _consensus_payload(report: ConsensusReport | None) -> Mapping[str, Any]:
    """What the second reading said, or the fact that it was never asked.

    ``checked: false`` is written explicitly rather than the key being absent: a
    quote nobody spent a consensus call on and a quote whose consensus call found
    nothing to disagree with are different facts, and the review UI (spec §9.2)
    shows a reviewer the second one.
    """
    if report is None:
        return {"checked": False, "fields": [], "disagreements": [], "sources": []}
    return {
        "checked": report.checked,
        "fields": list(report.fields),
        "disagreements": [
            {"line_index": index, "field": name} for index, name in report.disagreements()
        ],
        "outcomes": [
            {name: value.value for name, value in sorted(line.items())} for line in report.lines
        ],
        "sources": [dict(sorted(line.items())) for line in report.sources],
        "call": None if report.call is None else _call_payload(report.call),
    }


def _confidence_payload(scores: Sequence[LineScore | None]) -> Mapping[str, Any]:
    """Per-line confidence, or a stated absence of it.

    ``scored: false`` names the reason. A pipeline that silently wrote no
    confidence would be indistinguishable, in the event log, from one that scored
    every line at exactly nothing.
    """
    if not scores or all(score is None for score in scores):
        return {
            "scored": False,
            "reason": "no LineScorer was injected; decision/confidence.py is layer 4",
            "lines": [],
        }
    return {
        "scored": True,
        "lines": [
            None if score is None else {"overall": str(score.overall), "fields": score.as_json()}
            for score in scores
        ],
    }


def _call_payload(call: ModelCall) -> Mapping[str, Any]:
    return model_call_to_dict(call)


def _issue_payload(issue: ValidationIssue) -> Mapping[str, Any]:
    return {
        "code": issue.code.value,
        "message": issue.message,
        "line_index": issue.line_index,
        "line_no": issue.line_no,
        "field": issue.field,
    }

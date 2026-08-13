"""The enrichment entrypoint: a file on disk in, a persisted ``Quote`` out.

``ingest_and_extract`` is the only place the three L3 pieces meet — ingestion
turns bytes into text, extraction turns text into structure, and the repository
turns structure into rows. It owns none of that work; it owns the *order* of it,
and the two facts that order has to preserve:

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
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Final
from uuid import UUID

from sqlalchemy.orm import Session

from titrate.domain.enums import QuoteStatus
from titrate.domain.errors import DomainError
from titrate.domain.models import Quote
from titrate.domain.repositories import NewQuote, QuoteRepository, SupplierRepository
from titrate.enrichment.extraction.service import ExtractionOutcome, ExtractionService
from titrate.enrichment.extraction.validation import ValidationIssue
from titrate.enrichment.ingestion.service import ingest
from titrate.enrichment.ingestion.types import RawDocument
from titrate.infra.clock import Clock, SystemClock
from titrate.infra.config import Settings, get_settings
from titrate.infra.llm.base import LLMClient, ModelCall, model_call_to_dict
from titrate.infra.llm.factory import build_llm_client

__all__ = [
    "EXTRACTED_REASON",
    "EXTRACTION_FAILED_REASON",
    "EXTRACTION_FAILED_COLUMN",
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
) -> Quote:
    """Read a quotation from disk, extract it, and persist the result.

    Returns the persisted quote, flushed, with its lines attached and its status
    already moved off ``RECEIVED``. Nothing is committed: the caller owns the
    transaction.

    Every collaborator is injectable and every default is the production one, so
    a test substitutes a fake model client without the module growing a mode
    switch.
    """
    resolved_settings = settings if settings is not None else get_settings()
    resolved_clock = clock if clock is not None else SystemClock()
    resolved_llm = llm if llm is not None else build_llm_client(resolved_settings)
    quote_repository = quotes if quotes is not None else QuoteRepository(resolved_clock)
    extraction = service if service is not None else ExtractionService(resolved_llm)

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
    quote_repository.add_lines(session, quote.id, outcome.document.lines)

    if outcome.failed_after_repair:
        _mark_extraction_failed(quote)
        return quote_repository.transition(
            session,
            quote.id,
            QuoteStatus.IN_REVIEW,
            reason=EXTRACTION_FAILED_REASON,
            payload=_event_payload(outcome),
        )

    return quote_repository.transition(
        session,
        quote.id,
        QuoteStatus.EXTRACTED,
        reason=EXTRACTED_REASON,
        payload=_event_payload(outcome),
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


def _event_payload(outcome: ExtractionOutcome) -> Mapping[str, Any]:
    """The trace for one extraction: both attempts, both verdicts, both costs.

    Every model call is recorded, not just the billable summary, because "how
    many calls did this quote cost" is a question spec §10.2 asks per stage and
    an aggregate cannot answer once a repair is involved.
    """
    return {
        EXTRACTION_FAILED_COLUMN: outcome.failed_after_repair,
        "repaired": outcome.repaired,
        "line_count": len(outcome.document.lines),
        "calls": [_call_payload(call) for call in outcome.calls],
        "cost_usd": outcome.cost_usd,
        "first_attempt_issues": [_issue_payload(issue) for issue in outcome.first_attempt_issues],
        "issues": [_issue_payload(issue) for issue in outcome.issues],
        "provenance": {
            "document": dict(outcome.document_provenance),
            "lines": [dict(line) for line in outcome.line_provenance],
            "gaps": [
                {"line_index": index, "field": name} for index, name in outcome.provenance_gaps
            ],
        },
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

"""``ExtractionService`` — model out, structure in, with exactly one repair.

The shape of this module is the LLM-at-the-boundary pattern: the model produces
structure and *code* decides whether that structure is usable. Three consequences
run through everything below.

**The model's output is never persisted as-is.** :class:`RawExtraction` is mapped
onto :class:`~titrate.domain.schemas.QuoteDocument` here, field by field, through
:mod:`titrate.domain.normalise` — the same functions that normalised the
catalogue at seed time, so a quote line and the product it should match were
put through identical code. No new normaliser is written here; where a value
cannot go through one (a price is a price), it is coerced by seam I3's own
validators and nothing else.

**A value that will not map is dropped, not guessed at, and the drop is
reported.** ``ExtractedLine`` rejects a negative price, a zero pack size, a
currency that is not ISO-4217. Rather than lose the whole line to one bad field,
the mapper removes the offending field, records an
:class:`~titrate.enrichment.extraction.validation.ValidationIssue`, and keeps the
rest. The line survives with a hole in it, and the hole is exactly the signal the
agent chases on.

**One repair, and the count is structural rather than remembered.** The flow is a
straight line — extract, validate, repair, validate, stop — with no loop and no
retry counter, because a bounded-by-arithmetic loop is one edit away from being
unbounded. A malformed document can cost at most two model calls, and
``extraction_failed_after_repair`` on the second failure is what spec §4.3 rule 2
escalates on.

Provenance is carried through the mapping and never invented. If the model
reports no provenance for a field it filled in, that gap is reported on the
outcome; it is not defaulted to ``verbatim``, because every confidence number in
Wave 4 is computed from these labels and a fabricated one would make the whole
scale a lie.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Final, Protocol, cast

from pydantic import ValidationError

from titrate.domain.normalise import (
    normalise_dosage_form,
    normalise_pack_size,
    parse_incoterm,
    parse_strength,
)
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm, QuoteDocument
from titrate.enrichment.extraction.prompts import (
    REPAIR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_extraction_prompt,
    build_repair_prompt,
)
from titrate.enrichment.extraction.schema import (
    DOCUMENT_FIELD_NAMES,
    LINE_FIELD_NAMES,
    FieldProvenance,
    Provenance,
    RawExtraction,
    RawLine,
)
from titrate.enrichment.extraction.validation import (
    IssueCode,
    ValidationIssue,
    validate_extraction,
)
from titrate.infra.llm.base import LLMClient, ModelCall

__all__ = [
    "ExtractionOutcome",
    "ExtractionService",
    "IngestedDocument",
    "MappedProvenance",
    "map_extraction",
]


class IngestedDocument(Protocol):
    """What extraction needs from ingestion — structurally, not by import.

    Matches ``titrate.enrichment.ingestion.types.RawDocument`` exactly. Declared
    as a protocol so this module depends on the *shape* of ingestion's output
    rather than on the module, which was being written in parallel with it: a
    field added there cannot break extraction, and extraction's tests can build a
    document without importing a PDF parser.
    """

    @property
    def source_type(self) -> Any: ...
    @property
    def source_uri(self) -> str: ...
    @property
    def text(self) -> str: ...
    @property
    def page_count(self) -> int | None: ...
    @property
    def headers(self) -> Mapping[str, str]: ...


#: Longest slice a claimed span may cover. A span is evidence shown to a human in
#: the review UI (spec §9.2); one that covers half the page is not evidence.
_MAX_SPAN_CHARS: Final = 200


def _nothing_extracted() -> RawExtraction:
    """An empty ``RawExtraction``, spelled out field by field.

    ``RawExtraction()`` is a validation error: nothing on the extraction schema
    carries a default, because an optional property is left out of the JSON
    schema's ``required`` list and enough of those make the schema one the
    structured-output API refuses to compile (see that module's docstring). The
    nulls therefore have to be written rather than inferred.
    """
    return RawExtraction(supplier_ref=None, quote_ref=None, currency=None, provenance=[], lines=[])


@dataclass(frozen=True, slots=True)
class ExtractionOutcome:
    """Everything one extraction produced, including what it cost and what it doubted."""

    document: QuoteDocument
    #: Provenance for ``supplier_ref`` / ``quote_ref`` / ``currency``, for the
    #: fields the document actually carries.
    document_provenance: Mapping[str, Provenance]
    #: Per-line provenance, positionally aligned with ``document.lines``.
    line_provenance: tuple[Mapping[str, Provenance], ...]
    #: The first model call. Always present — extraction always calls once.
    call: ModelCall
    #: The repair call, when validation of the first attempt failed. Never more
    #: than one; ``None`` is the ordinary case.
    repair_call: ModelCall | None = None
    #: Issues against the extraction that was kept. Empty unless the repair also
    #: failed, in which case this is why.
    issues: tuple[ValidationIssue, ...] = ()
    #: Issues that triggered the repair. Kept even after a successful repair, so
    #: the trace shows what was wrong the first time.
    first_attempt_issues: tuple[ValidationIssue, ...] = ()
    #: True when both attempts failed validation. Spec §4.3 rule 2 escalates on
    #: this, so it is a fact about this run, never a default.
    failed_after_repair: bool = False
    #: Fields the model filled in without saying where they came from, as
    #: ``(line index or None, field)``. Reported rather than defaulted.
    provenance_gaps: tuple[tuple[int | None, str], ...] = ()
    #: The model output that was kept, for the trace.
    raw: RawExtraction = field(default_factory=_nothing_extracted)

    @property
    def repaired(self) -> bool:
        """Whether the repair path ran at all."""
        return self.repair_call is not None

    @property
    def calls(self) -> tuple[ModelCall, ...]:
        """Every model call this extraction made, in order. One or two, never three."""
        return (self.call,) if self.repair_call is None else (self.call, self.repair_call)

    @property
    def cost_usd(self) -> Decimal:
        """What this extraction cost, both attempts included."""
        return sum((call.cost_usd for call in self.calls), Decimal("0"))


class ExtractionService:
    """Turns an ingested document into a validated :class:`QuoteDocument`."""

    __slots__ = ("_llm",)

    def __init__(self, llm: LLMClient) -> None:
        self._llm = llm

    async def extract(self, raw: IngestedDocument) -> ExtractionOutcome:
        """Extract ``raw``, validating and — at most once — repairing the result."""
        prompt_context = _prompt_context(raw)
        user = build_extraction_prompt(raw.text, **prompt_context)

        first = await self._llm.structured(
            system=SYSTEM_PROMPT,
            user=user,
            schema=RawExtraction,
            purpose="extraction",
        )
        first_raw = cast(RawExtraction, first.value)
        document, mapping_issues, provenance = map_extraction(first_raw, document_text=raw.text)
        issues = [*mapping_issues, *validate_extraction(document)]

        if not issues:
            return _outcome(
                document, provenance, first_raw, call=first.call, repair_call=None, issues=()
            )

        # The one repair. Not a loop, deliberately: see the module docstring.
        repair_user = build_repair_prompt(raw.text, first_raw, issues, **prompt_context)
        repair = await self._llm.structured(
            system=REPAIR_SYSTEM_PROMPT,
            user=repair_user,
            schema=RawExtraction,
            purpose="extraction_repair",
        )
        repair_raw = cast(RawExtraction, repair.value)
        repaired_doc, repair_mapping_issues, repair_provenance = map_extraction(
            repair_raw, document_text=raw.text
        )
        repair_issues = [*repair_mapping_issues, *validate_extraction(repaired_doc)]

        if not repair_issues:
            return _outcome(
                repaired_doc,
                repair_provenance,
                repair_raw,
                call=first.call,
                repair_call=repair.call,
                issues=(),
                first_attempt_issues=tuple(issues),
            )

        # Both attempts failed. The repair is kept rather than the original: it
        # saw the same document plus a list of what was wrong with the first
        # reading, so it is the better-informed of the two even when it is still
        # not good enough. The quote goes to a human either way.
        return _outcome(
            repaired_doc,
            repair_provenance,
            repair_raw,
            call=first.call,
            repair_call=repair.call,
            issues=tuple(repair_issues),
            first_attempt_issues=tuple(issues),
            failed_after_repair=True,
        )


def _prompt_context(raw: IngestedDocument) -> dict[str, Any]:
    source_type = getattr(raw.source_type, "value", raw.source_type)
    return {
        "source_type": None if source_type is None else str(source_type),
        "page_count": raw.page_count,
        "headers": raw.headers,
    }


def _outcome(
    document: QuoteDocument,
    provenance: MappedProvenance,
    raw: RawExtraction,
    *,
    call: ModelCall,
    repair_call: ModelCall | None,
    issues: tuple[ValidationIssue, ...],
    first_attempt_issues: tuple[ValidationIssue, ...] = (),
    failed_after_repair: bool = False,
) -> ExtractionOutcome:
    return ExtractionOutcome(
        document=document,
        document_provenance=provenance.document,
        line_provenance=provenance.lines,
        call=call,
        repair_call=repair_call,
        issues=issues,
        first_attempt_issues=first_attempt_issues,
        failed_after_repair=failed_after_repair,
        provenance_gaps=provenance.gaps,
        raw=raw,
    )


# --------------------------------------------------------------------- mapping


@dataclass(frozen=True, slots=True)
class MappedProvenance:
    """Provenance as it survived the mapping, plus the fields that had none."""

    document: Mapping[str, Provenance]
    lines: tuple[Mapping[str, Provenance], ...]
    gaps: tuple[tuple[int | None, str], ...]


def map_extraction(
    raw: RawExtraction, *, document_text: str
) -> tuple[QuoteDocument, list[ValidationIssue], MappedProvenance]:
    """Map the model's output onto seam I3, normalising every field.

    Returns the document, the issues raised by values that would not map, and the
    provenance that survived — a field dropped during mapping keeps no provenance,
    because there is no longer a value for it to describe.
    """
    issues: list[ValidationIssue] = []
    lines: list[ExtractedLine] = []
    line_provenance: list[Mapping[str, Provenance]] = []
    gaps: list[tuple[int | None, str]] = []

    doc_values, doc_issues = _map_document_fields(raw)
    issues.extend(doc_issues)

    for index, raw_line in enumerate(raw.lines):
        line, line_issues = _map_line(raw_line, index, document_text)
        issues.extend(line_issues)
        lines.append(line)
        present = {name for name in LINE_FIELD_NAMES if getattr(line, name, None) is not None}
        stated = _provenance_map(raw_line.provenance, allowed=LINE_FIELD_NAMES, present=present)
        line_provenance.append(stated)
        gaps.extend((index, name) for name in sorted(present - set(stated)))

    document = QuoteDocument(**doc_values, lines=lines)
    doc_present = {
        name for name in DOCUMENT_FIELD_NAMES if getattr(document, name, None) is not None
    }
    doc_provenance = _provenance_map(
        raw.provenance, allowed=DOCUMENT_FIELD_NAMES, present=doc_present
    )
    gaps.extend((None, name) for name in sorted(doc_present - set(doc_provenance)))

    return (
        document,
        issues,
        MappedProvenance(document=doc_provenance, lines=tuple(line_provenance), gaps=tuple(gaps)),
    )


def _provenance_map(
    entries: Sequence[FieldProvenance], *, allowed: frozenset[str], present: set[str]
) -> Mapping[str, Provenance]:
    """First entry per field wins.

    The model occasionally reports a field twice. Taking the first rather than the
    last is arbitrary but must be *fixed*: replay has to reconstruct the same
    mapping from the same fixture, and "whichever came last" is only stable while
    the model's output ordering is.
    """
    result: dict[str, Provenance] = {}
    for entry in entries:
        if entry.field in allowed and entry.field in present and entry.field not in result:
            result[entry.field] = entry.provenance
    return result


def _map_document_fields(raw: RawExtraction) -> tuple[dict[str, Any], list[ValidationIssue]]:
    """Document-level fields, dropping any the schema rejects."""
    candidate: dict[str, Any] = {
        "supplier_ref": raw.supplier_ref,
        "quote_ref": raw.quote_ref,
        "currency": raw.currency,
    }
    issues: list[ValidationIssue] = []
    while True:
        try:
            QuoteDocument(**candidate)
        except ValidationError as exc:
            dropped = _drop_rejected(candidate, exc, issues, line_index=None, line_no=None)
            if not dropped:
                # An error naming no field it can drop. Unreachable against the
                # current schema, and handled anyway: raising here would abort
                # the whole run, where clearing the header fields costs a repair
                # attempt and lets the pipeline finish.
                issues.append(_unattributable(exc, line_index=None, line_no=None))
                return dict.fromkeys(candidate), issues
            continue
        return candidate, issues


def _map_line(
    raw_line: RawLine, index: int, document_text: str
) -> tuple[ExtractedLine, list[ValidationIssue]]:
    """One line, through the normalisers, with unusable values dropped."""
    strength_value, strength_unit = _map_strength(raw_line)

    candidate: dict[str, Any] = {
        "line_no": raw_line.line_no,
        "product_text": raw_line.product_text,
        "inn": raw_line.inn,
        "strength_value": strength_value,
        "strength_unit": strength_unit,
        "dosage_form": _map_dosage_form(raw_line.dosage_form),
        "pack_size": normalise_pack_size(raw_line.pack_size),
        "quantity": raw_line.quantity,
        "unit_price": raw_line.unit_price,
        "currency": raw_line.currency,
        "incoterm": _map_incoterm(raw_line.incoterm),
        "lead_time_days": raw_line.lead_time_days,
        "shelf_life_months": raw_line.shelf_life_months,
    }

    issues: list[ValidationIssue] = []
    line: ExtractedLine | None = None
    while line is None:
        try:
            line = ExtractedLine(**candidate)
        except ValidationError as exc:
            dropped = _drop_rejected(
                candidate, exc, issues, line_index=index, line_no=raw_line.line_no
            )
            if not dropped:
                # See _map_document_fields: an unattributable error clears the
                # line rather than aborting the run. An empty line fails
                # validation, which is what triggers the repair.
                issues.append(_unattributable(exc, line_index=index, line_no=raw_line.line_no))
                line = ExtractedLine()

    spans = _verified_spans(raw_line, line, document_text)
    if spans:
        line = line.model_copy(update={"source_spans": spans})
    return line, issues


def _drop_rejected(
    candidate: dict[str, Any],
    exc: ValidationError,
    issues: list[ValidationIssue],
    *,
    line_index: int | None,
    line_no: int | None,
) -> bool:
    """Remove the fields this error blames, recording one issue each.

    Returns whether anything was dropped, so the caller cannot spin: each pass
    either removes at least one key or gives up.
    """
    dropped = False
    for error in exc.errors():
        location = error["loc"]
        if not location:
            continue
        name = str(location[0])
        if candidate.get(name) is None:
            continue
        issues.append(
            ValidationIssue(
                code=IssueCode.UNPARSEABLE_VALUE,
                message=(
                    f"{name} was reported as {candidate[name]!r}, which is not a usable "
                    f"value ({error['msg']}); the field was left empty"
                ),
                line_index=line_index,
                line_no=line_no,
                field=name,
            )
        )
        candidate[name] = None
        dropped = True
    return dropped


def _unattributable(
    exc: ValidationError, *, line_index: int | None, line_no: int | None
) -> ValidationIssue:
    """An error the mapper cannot pin on a field, reported rather than raised."""
    return ValidationIssue(
        code=IssueCode.UNPARSEABLE_VALUE,
        message=(
            f"the extraction could not be mapped onto the quote schema and was discarded: {exc}"
        ),
        line_index=line_index,
        line_no=line_no,
    )


def _map_strength(raw_line: RawLine) -> tuple[str | None, str | None]:
    """Canonicalise a strength through :func:`parse_strength` where it can.

    ``parse_strength`` is the function the catalogue was seeded with, so putting
    the quote's strength through it is what makes the two comparable —
    "500 MG" and "500mg" both become ``(500, "mg")``. It returns ``None`` for
    anything ambiguous (a range, two strengths, a comma that could be a decimal
    point), and in that case the model's own split is kept rather than discarded:
    an unrecognised unit is still evidence, and dropping it would turn a stated
    strength into an outstanding field the agent would chase for no reason.
    """
    value, unit = raw_line.strength_value, raw_line.strength_unit
    if value is None:
        return None, unit
    if unit is None:
        return value, None
    parsed = parse_strength(f"{value} {unit}")
    if parsed is None:
        return value, unit
    number, canonical_unit = parsed
    return str(number), canonical_unit


def _map_dosage_form(text: str | None) -> DosageForm | None:
    """``None`` when the document said nothing; ``UNKNOWN`` when it said something unreadable.

    Seam I3 keeps those apart on purpose: the first is chased for, the second is a
    normalisation gap worth measuring.
    """
    if text is None or not text.strip():
        return None
    return normalise_dosage_form(text)


def _map_incoterm(text: str | None) -> Incoterm | None:
    if text is None or not text.strip():
        return None
    return parse_incoterm(text)


def _verified_spans(
    raw_line: RawLine, line: ExtractedLine, document_text: str
) -> dict[str, tuple[int, int]]:
    """Keep only the spans that actually point at the value they claim to.

    A span is the evidence a reviewer is shown for a number (spec §9.2). A model
    counting characters is guessing, so every claim is checked against the source
    text and silently dropped when it does not hold: no span is a known unknown,
    a wrong span is a false one.
    """
    spans: dict[str, tuple[int, int]] = {}
    allowed = ExtractedLine.extracted_field_names()
    for entry in raw_line.provenance:
        if entry.span is None or entry.field not in allowed:
            continue
        value = getattr(line, entry.field, None)
        if value is None:
            continue
        start, end = entry.span.start, entry.span.end
        if start < 0 or end <= start or end > len(document_text):
            continue
        if end - start > _MAX_SPAN_CHARS:
            continue
        # Compared against what the model reported, not against the normalised
        # value: the span points into the page, where "Tabs" is what is written
        # even though the mapped value is DosageForm.TABLET.
        reported = getattr(raw_line, entry.field, None)
        if reported is None:
            continue
        if str(reported).strip().lower() not in document_text[start:end].lower():
            continue
        spans[entry.field] = (start, end)
    return spans

"""Merging a supplier reply into the quotation we already hold — spec §4.6.

A pure function. Persistence, event emission and the ``consecutive_no_progress``
counter all belong to the caller (``AgentExecutor.ingest_reply``, plan.md Prompt
29); this module decides *what changed* and answers one question the loop cannot
run without: **did that reply actually move us forward?**

Three rules do all the work, and each exists because of a specific way a supplier
thread goes wrong (spec §5.2's personas are named against them):

*   **A null field is filled.** Absence is the signal the whole chase loop runs
    on, so filling it is the only way a quotation ever completes.
*   **A populated field is never silently overwritten.** If the reply disagrees,
    both values are recorded and the line is flagged ``CONTRADICTORY_VALUE``. A
    supplier revising a price mid-thread is exactly the case a human must see,
    and a merge that took the newer value would leave no trace that it happened.
*   **Progress is measured against what was asked for, not against activity.**
    A reply supplying three fields nobody requested has made none. This is the
    load-bearing one: if activity counted, spec §4.3 rule 5 would never fire, the
    `evasive_on_price` persona would burn the full round budget, and the loop
    would look like it was working while doing nothing.

Two consequences of the rules that are decisions rather than details:

*   **The reply's ``source_spans`` are dropped.** A span is a pair of offsets into
    *one* document; a merged line's values come from two, so carrying the reply's
    spans over would point at text the merged line no longer has. The caller keeps
    ``incoming`` and can attribute provenance from it — ``MergeResult.filled``
    says exactly which fields came from the reply.
*   **A reply line with no counterpart in the quotation is reported, never
    appended.** An unquoted line has been through no extraction scoring, no
    catalogue match and no risk evaluation; adding it here would let a supplier
    introduce a commercial line that skipped every check the pipeline exists to
    run.

Pure: no I/O, no clock, no session, no settings — ``scripts/check_layering.py``
enforces it, and it is what lets the whole rule table be tested with hand-built
documents.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

from titrate.decision.agent_types import Escalate, EscalationReason, OutstandingFields
from titrate.domain.schemas import ExtractedLine, QuoteDocument

__all__ = [
    "DOCUMENT_FIELDS",
    "MERGEABLE_LINE_FIELDS",
    "Contradiction",
    "MergeResult",
    "merge_reply",
]

#: The line fields a reply can speak about — seam I3's own list, so the two cannot
#: drift. ``line_no`` is the join key and ``source_spans`` is provenance about a
#: document rather than a value; neither is merged.
MERGEABLE_LINE_FIELDS: frozenset[str] = ExtractedLine.extracted_field_names()

#: Document-level fields (spec §7: ``currency`` here is a *hint*; a line's own wins).
#: They obey the same fill/contradict rules and are never outstanding — nothing
#: chases for a document header, but "your quote said USD, your reply says EUR" is
#: still a commercial disagreement a human has to settle.
DOCUMENT_FIELDS: tuple[str, ...] = ("supplier_ref", "quote_ref", "currency")


@dataclass(frozen=True, slots=True)
class Contradiction:
    """A populated field the reply disagreed with. Both values, neither discarded.

    ``line_no`` is ``None`` for a document-level field. The pair is kept raw —
    ``Decimal``, ``StrEnum``, ``str`` — because this is the record a reviewer reads
    next to a price; :meth:`as_json` is the lossless-enough rendering for the event
    payload.
    """

    line_no: int | None
    field: str
    existing: Any
    incoming: Any

    def as_json(self) -> dict[str, Any]:
        """JSON-safe form for ``quote_event.detail`` and the review task.

        Values render through ``str``: a ``Decimal`` price has no exact float form
        and ``2.5000`` must survive as the four decimal places the supplier wrote.
        """
        return {
            "line_no": self.line_no,
            "field": self.field,
            "existing": None if self.existing is None else str(self.existing),
            "incoming": None if self.incoming is None else str(self.incoming),
        }


@dataclass(frozen=True, slots=True)
class MergeResult:
    """Everything the caller needs to persist a merge and decide what happens next."""

    #: The quotation after merging. A fresh document sharing no line object with
    #: either input — ``ExtractedLine`` is mutable, so aliasing would let a caller
    #: editing one document silently edit another.
    merged: QuoteDocument
    #: ``line_no -> fields this reply put a value into``. Lines that gained nothing
    #: are absent rather than mapped to an empty set.
    filled: Mapping[int, frozenset[str]]
    #: Document-level fields this reply put a value into.
    document_filled: frozenset[str]
    #: Disagreements, document-level first, then by line and field name — a stable
    #: order, so an event payload diffs cleanly between rounds.
    contradictions: tuple[Contradiction, ...]
    #: Whether a field that was **asked for** got filled. Not "did anything change".
    made_progress: bool
    #: The outstanding map recomputed against the merged document. Always a subset
    #: of the map passed in: fields are filled, never emptied.
    outstanding: OutstandingFields
    #: Reply lines with no counterpart in the quotation, in reply order. ``None`` is
    #: a reply line that stated no line number at all.
    unmatched_lines: tuple[int | None, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "filled", MappingProxyType(dict(self.filled)))
        object.__setattr__(self, "outstanding", MappingProxyType(dict(self.outstanding)))
        object.__setattr__(self, "document_filled", frozenset(self.document_filled))
        object.__setattr__(self, "contradictions", tuple(self.contradictions))

    @property
    def has_contradictions(self) -> bool:
        return bool(self.contradictions)

    @property
    def lines_to_escalate(self) -> frozenset[int]:
        """Lines carrying a contradiction — spec §4.6's "the line is escalated"."""
        return frozenset(c.line_no for c in self.contradictions if c.line_no is not None)

    def escalation(self) -> Escalate | None:
        """The action spec §4.6 demands, or ``None`` when the reply agreed with us.

        Returned rather than raised, and built here rather than at the call site,
        so that "a contradiction escalates" is one fact in one place. The caller
        still owns whether to act on it now or finish ingesting first.
        """
        if not self.contradictions:
            return None
        return Escalate(
            EscalationReason.CONTRADICTORY_VALUE,
            {
                "contradictions": tuple(c.as_json() for c in self.contradictions),
                "lines": tuple(sorted(self.lines_to_escalate)),
            },
        )


def merge_reply(
    existing: QuoteDocument,
    incoming: QuoteDocument,
    outstanding: OutstandingFields,
) -> MergeResult:
    """Merge a re-extracted supplier reply into the quotation we hold (spec §4.6).

    ``outstanding`` is what the last chase asked for (``line_no -> field names``),
    normally straight off the ``AgentState`` that produced that chase. It is what
    progress is measured against; it is not recomputed from a required-field
    policy here, because the policy lives in configuration and this module is pure.
    """
    existing_lines = _by_line_no(existing.lines, label="existing")
    incoming_lines = _by_line_no(incoming.lines, label="incoming")
    requested = _validate_outstanding(outstanding, known_lines=set(existing_lines))

    document_filled, contradictions = _merge_fields(
        existing, incoming, fields=DOCUMENT_FIELDS, line_no=None
    )

    filled: dict[int, frozenset[str]] = {}
    merged_lines: list[ExtractedLine] = []
    for line_no, existing_line in existing_lines.items():
        reply_line = incoming_lines.get(line_no)
        if reply_line is None:
            merged_lines.append(_rebuild(existing_line, {}))
            continue
        line_filled, line_contradictions = _merge_fields(
            existing_line, reply_line, fields=sorted(MERGEABLE_LINE_FIELDS), line_no=line_no
        )
        contradictions.extend(line_contradictions)
        if line_filled:
            filled[line_no] = frozenset(line_filled)
        merged_lines.append(
            _rebuild(existing_line, {name: getattr(reply_line, name) for name in line_filled})
        )

    header = {name: getattr(existing, name) for name in DOCUMENT_FIELDS}
    header.update({name: getattr(incoming, name) for name in document_filled})
    merged = QuoteDocument(lines=merged_lines, **header)

    # Progress is "an outstanding field was filled by this reply", which is strictly
    # stronger than "the outstanding set shrank": a caller handing in a stale map
    # would shrink it without the supplier having said anything, and that must not
    # reset the no-progress counter.
    made_progress = any(
        filled.get(line_no, frozenset()) & fields for line_no, fields in requested.items()
    )

    return MergeResult(
        merged=merged,
        filled=filled,
        document_filled=frozenset(document_filled),
        contradictions=tuple(contradictions),
        made_progress=made_progress,
        outstanding=_recompute_outstanding(requested, merged_lines),
        unmatched_lines=tuple(
            line.line_no
            for line in incoming.lines
            if line.line_no is None or line.line_no not in existing_lines
        ),
    )


# ------------------------------------------------------------------------- internals


def _merge_fields(
    existing: QuoteDocument | ExtractedLine,
    incoming: QuoteDocument | ExtractedLine,
    *,
    fields: Iterable[str],
    line_no: int | None,
) -> tuple[list[str], list[Contradiction]]:
    """Apply spec §4.6's three rules to one object's fields. Decides, never writes."""
    filled: list[str] = []
    contradictions: list[Contradiction] = []
    for name in fields:
        reply_value = getattr(incoming, name)
        if reply_value is None:
            # "Did not mention it", never "clear it". A reply that omits the price
            # must not delete the price; silence is the supplier's default state.
            continue
        held = getattr(existing, name)
        if held is None:
            filled.append(name)  # rule 1
        elif not _agree(held, reply_value):
            contradictions.append(  # rule 3 — and rule 2 by writing nothing
                Contradiction(line_no=line_no, field=name, existing=held, incoming=reply_value)
            )
    return filled, contradictions


def _agree(held: Any, reply: Any) -> bool:
    """Whether two values are the same value written two ways.

    Deliberately narrow. ``Decimal("2.50") == Decimal("2.5000")`` is the same price
    and text differing only in case is the same text, but anything less obvious is
    a contradiction — the cost of a false contradiction is a human glance, and the
    cost of a false agreement is a commercial term changing with no record.
    """
    if held == reply:
        return True
    if isinstance(held, str) and isinstance(reply, str):
        return held.casefold() == reply.casefold()
    return False


def _rebuild(line: ExtractedLine, updates: Mapping[str, Any]) -> ExtractedLine:
    """A new line carrying ``updates`` over ``line``, re-validated on the way through.

    Constructed rather than ``model_copy``-ed so a filled value meets the same
    validators the extractor's did — a negative price arriving in a reply is
    rejected here rather than persisted. Rebuilt even when nothing changed, so the
    merged document never aliases a mutable line of its input.
    """
    values = {name: getattr(line, name) for name in MERGEABLE_LINE_FIELDS}
    values.update(updates)
    return ExtractedLine(
        line_no=line.line_no,
        source_spans=dict(line.source_spans),
        **values,
    )


def _by_line_no(lines: list[ExtractedLine], *, label: str) -> dict[int, ExtractedLine]:
    """Index lines by number, in document order. A duplicate is unmergeable.

    Two lines numbered 3 give a reply about "line 3" two possible targets, and
    picking one silently is how a price lands on the wrong product. Lines with no
    number are dropped from the index: they cannot be addressed by a reply, so they
    pass through the merge untouched.
    """
    indexed: dict[int, ExtractedLine] = {}
    for line in lines:
        if line.line_no is None:
            continue
        if line.line_no in indexed:
            raise ValueError(
                f"{label} document has two lines numbered line_no {line.line_no}; "
                "a reply naming it could not be merged unambiguously"
            )
        indexed[line.line_no] = line
    return indexed


def _validate_outstanding(
    outstanding: OutstandingFields, *, known_lines: set[int]
) -> dict[int, frozenset[str]]:
    """Check the caller's map before anything is measured against it.

    An unknown field name is ``None`` on every line and so is outstanding forever;
    a line number nobody quoted can never be filled. Both make the loop chase until
    its budget runs out, and both are silent — hence the early, named failure, which
    is the idiom ``state_builder.required_line_fields`` already uses.
    """
    validated: dict[int, frozenset[str]] = {}
    for line_no, fields in outstanding.items():
        if not isinstance(line_no, int) or isinstance(line_no, bool):
            raise TypeError(f"outstanding keys are line numbers (int); got {line_no!r}")
        if isinstance(fields, str):
            raise TypeError(
                f"outstanding[{line_no}] must be a set of field names, not a bare string"
            )
        names = frozenset(fields)
        if not names:
            continue  # "outstanding on nothing" is not a state; AgentState drops it too
        if line_no not in known_lines:
            raise ValueError(
                f"outstanding names line {line_no}, which the existing document does not have"
            )
        unknown = sorted(names - MERGEABLE_LINE_FIELDS)
        if unknown:
            raise ValueError(
                f"outstanding[{line_no}] names {unknown[0]!r}, which is not a line field; "
                f"expected names from {sorted(MERGEABLE_LINE_FIELDS)}"
            )
        validated[line_no] = names
    return validated


def _recompute_outstanding(
    requested: Mapping[int, frozenset[str]], merged_lines: list[ExtractedLine]
) -> OutstandingFields:
    """spec §4.6 rule 4, read off the merged document rather than off the fill list.

    Same answer as subtracting the fills in every consistent case, and the honest
    answer when the caller's map disagreed with the rows — a field that is populated
    is not outstanding, whatever the map said. Lines left outstanding on nothing are
    dropped, matching ``AgentState``.
    """
    merged_by_no = {line.line_no: line for line in merged_lines}
    still_missing: dict[int, frozenset[str]] = {}
    for line_no, fields in requested.items():
        line = merged_by_no[line_no]
        missing = frozenset(name for name in fields if getattr(line, name) is None)
        if missing:
            still_missing[line_no] = missing
    return MappingProxyType(still_missing)

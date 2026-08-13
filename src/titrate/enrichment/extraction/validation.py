"""Structural coherence checks on an extracted document — plan.md Prompt 14.

**This module checks coherence, not completeness.** The distinction decides what
happens to a quote. A document that states no shelf life is *incomplete*: the
shelf life is null, that null lands in ``outstanding_fields``, and the agent
chases the supplier for it (spec §3.5, §4.6) — normal operation, nothing wrong.
A document whose extraction carries a price of 0.6388 and no currency anywhere is
*incoherent*: the number cannot be compared against a price band, cannot be
totalled, cannot be quoted back to a buyer. Nothing the supplier can send fixes
it, because the fault is almost certainly ours — a currency header the extractor
walked past.

That is why a validation failure escalates rather than chases, and why the checks
here are deliberately few. Every rule added to this module is a rule that can
send a perfectly good quote to a human, so each one is limited to the case where
the extraction contradicts itself or cannot be used at all:

* at least one line item;
* no line entirely empty;
* a unit price implies a currency (on the line or on the document — the merge
  layer resolves the two, so either satisfies the check);
* a strength value implies a strength unit;
* no duplicate ``line_no``;
* numeric fields hold their declared types.

The last rule looks vacuous against a pydantic-validated ``QuoteDocument`` and is
not: :meth:`~pydantic.BaseModel.model_construct` bypasses validation, and the
mapping stage in :mod:`titrate.enrichment.extraction.service` may hand back a
document whose values it could not coerce. The check earns its place by being the
one place that notices either.

Pure module: no I/O, no session, no clock, no model. ``validate_extraction`` is a
function of its argument alone, which is what lets the service call it twice —
once on the first extraction and once on the repair — and compare like with like.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from decimal import Decimal
from enum import StrEnum
from typing import Final

from titrate.domain.schemas import ExtractedLine, QuoteDocument

__all__ = [
    "INTEGER_FIELDS",
    "NUMERIC_FIELDS",
    "IssueCode",
    "ValidationIssue",
    "validate_extraction",
]

#: Fields whose declared type is ``Decimal``.
NUMERIC_FIELDS: Final[tuple[str, ...]] = ("strength_value", "unit_price")

#: Fields whose declared type is ``int``.
INTEGER_FIELDS: Final[tuple[str, ...]] = (
    "line_no",
    "pack_size",
    "quantity",
    "lead_time_days",
    "shelf_life_months",
)


class IssueCode(StrEnum):
    """What is wrong. Stable strings: they travel into the repair prompt and the trace."""

    NO_LINE_ITEMS = "NO_LINE_ITEMS"
    EMPTY_LINE = "EMPTY_LINE"
    PRICE_WITHOUT_CURRENCY = "PRICE_WITHOUT_CURRENCY"
    STRENGTH_WITHOUT_UNIT = "STRENGTH_WITHOUT_UNIT"
    DUPLICATE_LINE_NO = "DUPLICATE_LINE_NO"
    WRONG_NUMERIC_TYPE = "WRONG_NUMERIC_TYPE"
    UNPARSEABLE_VALUE = "UNPARSEABLE_VALUE"


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """One reason an extraction is not usable.

    ``line_index`` is the position in ``document.lines`` (0-based) rather than the
    printed ``line_no``, because the printed number is exactly what may be
    missing or duplicated. ``line_no`` carries the printed one when there is one,
    for a human reading the trace.
    """

    code: IssueCode
    message: str
    line_index: int | None = None
    line_no: int | None = None
    field: str | None = None

    def describe(self) -> str:
        """One line, naming the place and the problem. Goes into the repair prompt."""
        where = ""
        if self.line_index is not None:
            printed = f" (line_no {self.line_no})" if self.line_no is not None else ""
            where = f"lines[{self.line_index}]{printed}: "
        elif self.field is not None:
            where = f"{self.field}: "
        return f"{where}{self.message}"


def validate_extraction(doc: QuoteDocument) -> list[ValidationIssue]:
    """Every structural problem with ``doc``, in document order.

    Returns an empty list for a usable extraction. The list is not truncated: the
    repair gets one shot, so it is told everything at once.
    """
    issues: list[ValidationIssue] = []

    if not doc.lines:
        issues.append(
            ValidationIssue(
                code=IssueCode.NO_LINE_ITEMS,
                message=(
                    "the extraction has no line items; a quotation with nothing quoted "
                    "on it cannot be assessed"
                ),
            )
        )
        return issues

    for index, line in enumerate(doc.lines):
        issues.extend(_check_line(doc, index, line))

    issues.extend(_check_line_numbers(doc))
    return issues


def _check_line(doc: QuoteDocument, index: int, line: ExtractedLine) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []

    def issue(code: IssueCode, message: str, field: str | None = None) -> ValidationIssue:
        return ValidationIssue(
            code=code, message=message, line_index=index, line_no=line.line_no, field=field
        )

    if not line.present_fields():
        issues.append(
            issue(
                IssueCode.EMPTY_LINE,
                "the line carries no extracted value at all; it is a row that should "
                "not have been read as a line item",
            )
        )
        # Everything below is about relationships between values this line does
        # not have. Reporting them too would bury the one problem worth fixing.
        return issues

    if line.unit_price is not None and line.currency is None and doc.currency is None:
        issues.append(
            issue(
                IssueCode.PRICE_WITHOUT_CURRENCY,
                f"unit_price is {line.unit_price} but no currency is stated on the line "
                "or on the document, so the price has no unit",
                field="currency",
            )
        )

    if line.strength_value is not None and line.strength_unit is None:
        issues.append(
            issue(
                IssueCode.STRENGTH_WITHOUT_UNIT,
                f"strength_value is {line.strength_value} with no strength_unit, so the "
                "strength has no scale",
                field="strength_unit",
            )
        )

    issues.extend(_check_numeric_types(index, line))
    return issues


def _check_numeric_types(index: int, line: ExtractedLine) -> list[ValidationIssue]:
    """Guard against a document assembled without validation (``model_construct``).

    A ``float`` price that reached here would round-trip into ``numeric(14,4)``
    carrying its binary representation error, and a string quantity would compare
    against the catalogue as text. Both are silent; neither is recoverable later.
    """
    issues: list[ValidationIssue] = []
    for field in NUMERIC_FIELDS:
        value = getattr(line, field)
        if value is not None and not isinstance(value, Decimal):
            issues.append(
                ValidationIssue(
                    code=IssueCode.WRONG_NUMERIC_TYPE,
                    message=(
                        f"{field} is {type(value).__name__} {value!r}, not the declared Decimal"
                    ),
                    line_index=index,
                    line_no=line.line_no if isinstance(line.line_no, int) else None,
                    field=field,
                )
            )
    for field in INTEGER_FIELDS:
        value = getattr(line, field)
        # bool is an int in Python and is never a quantity.
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            issues.append(
                ValidationIssue(
                    code=IssueCode.WRONG_NUMERIC_TYPE,
                    message=f"{field} is {type(value).__name__} {value!r}, not the declared int",
                    line_index=index,
                    line_no=line.line_no if isinstance(line.line_no, int) else None,
                    field=field,
                )
            )
    return issues


def _check_line_numbers(doc: QuoteDocument) -> list[ValidationIssue]:
    """Duplicate printed line numbers.

    ``line_no`` is the handle back into the source document — spans, review
    highlights and supplier chases all cite it — and ``quote_line`` holds a
    unique constraint on ``(quote_id, line_no)``, so a duplicate is an
    ``IntegrityError`` at persist time rather than a bad row. Better to catch it
    here, where a repair can renumber.
    """
    numbered = [line.line_no for line in doc.lines if isinstance(line.line_no, int)]
    duplicates = {value for value, count in Counter(numbered).items() if count > 1}
    issues: list[ValidationIssue] = []
    for index, line in enumerate(doc.lines):
        if line.line_no in duplicates:
            issues.append(
                ValidationIssue(
                    code=IssueCode.DUPLICATE_LINE_NO,
                    message=(
                        f"line_no {line.line_no} appears on more than one line; line numbers "
                        "identify a line within its quote and must be distinct"
                    ),
                    line_index=index,
                    line_no=line.line_no,
                    field="line_no",
                )
            )
    return issues

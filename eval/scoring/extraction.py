"""Extraction accuracy scoring — the baseline every later change is judged against.

Three things here are load-bearing, in descending order of how badly a mistake
would hurt.

**Line alignment.** A predicted line and a truth line have nothing in common but
the product name: line numbers are frequently absent, reordered, or invented, and
a document with five rows may be extracted as four or six. So lines are matched by
normalised product-name similarity under a *greedy one-to-one* assignment —
strongest pair first, both sides then consumed. Every per-field number in the
project is computed over those pairs, so an alignment that lets two predicted
lines claim the same truth line would inflate accuracy in a way no downstream
assertion could see. Predicted lines left over are **spurious**; truth lines left
over are **missed**.

**Hallucination.** The central claim of this system is that absence is meaningful
(spec §3.3, §3.5) — a missing ``shelf_life_months`` is what the agent chases for.
A model that invents a value it was never given breaks that claim silently, so
``value-when-truth-null`` is counted and reported separately from every other kind
of error, per field and overall. It is the expensive failure; a miss is merely
work.

**Comparison.** Numbers compare within a tolerance of ``0.001``; strings compare
after normalisation through :mod:`titrate.domain.normalise`, which is the same
folding the matching cascade and the catalogue seeder use — a scorer with its own
private notion of string equality would score a match the rest of the system does
not believe in.

Ground truth is read structurally (:class:`TruthQuote`), not nominally:
``simulation.generator.GroundTruthQuote`` satisfies it as written, and so does a
record rebuilt from ``fixtures/quotes/manifest.json`` without having to fabricate
the generator-internal fields (``style``, ``index``, ``anomalies``) that scoring
never looks at.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import Enum, auto
from typing import Any, Final, Protocol

from rapidfuzz import fuzz

from titrate.domain.normalise import normalise_dosage_form, normalise_inn, parse_incoterm
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm, QuoteDocument

__all__ = [
    "DEFAULT_MIN_SIMILARITY",
    "FIELD_NAMES",
    "NUMERIC_TOLERANCE",
    "SCORED_FIELDS",
    "Comparison",
    "CorpusScore",
    "ExtractionScore",
    "FieldScore",
    "LineAlignment",
    "LinePair",
    "ScoreTotals",
    "ScoredField",
    "TruthLine",
    "TruthQuote",
    "align_lines",
    "name_similarity",
    "normalised_text",
    "score_extraction",
]


# --------------------------------------------------------------------- constants


# spec/plan: numeric fields compare with a tolerance of 0.001. Decimal, not float,
# because unit_price is Decimal all the way down and 0.1 + 0.2 must not decide
# whether an extraction was correct.
NUMERIC_TOLERANCE: Final = Decimal("0.001")

# Below this name similarity a predicted line is not considered to be *about* the
# same product as a truth line, and both sides are reported as errors (spurious /
# missed) rather than aligned. Aligning two unrelated rows would report twelve
# wrong fields where the truth is "the extractor invented a line and lost
# another", which is a different defect with a different fix.
#
# 0.75 rather than the more obvious 0.6: two *different* drugs written in the same
# house style share a great deal of text. "paracetamol 500mg tablets" against
# "ibuprofen 400mg tablets" scores 0.67 on any character-based comparator, because
# the strength pattern and the form word are common to both. A threshold under 0.7
# therefore pairs unrelated rows whenever a quote lists several tablets — which is
# most quotes. The extractor is instructed to copy product text literally, so a
# correctly-found line normally scores ~1.0 against its truth; the threshold only
# has to survive rewording, not translation.
DEFAULT_MIN_SIMILARITY: Final = 0.75


class Comparison(Enum):
    """How a field's predicted value is compared against truth."""

    TEXT = auto()
    NUMERIC = auto()
    DOSAGE_FORM = auto()
    INCOTERM = auto()


@dataclass(frozen=True)
class ScoredField:
    """One scored field: its name on :class:`ExtractedLine`, its name on truth."""

    name: str
    truth_attr: str
    comparison: Comparison


# Every extracted field on ``ExtractedLine`` except the bookkeeping ones. A test
# asserts this covers ``ExtractedLine.extracted_field_names()`` exactly, so a
# field added to the schema cannot quietly go unmeasured.
#
# ``inn`` scores against the truth's ``inn_normalised`` rather than
# ``catalogue_inn``: the extractor reads the document, and the document may name a
# brand. Both sides go through ``normalise_inn`` before comparison anyway.
SCORED_FIELDS: Final[tuple[ScoredField, ...]] = (
    ScoredField("product_text", "product_text", Comparison.TEXT),
    ScoredField("inn", "inn_normalised", Comparison.TEXT),
    ScoredField("strength_value", "strength_value", Comparison.NUMERIC),
    ScoredField("strength_unit", "strength_unit", Comparison.TEXT),
    ScoredField("dosage_form", "dosage_form", Comparison.DOSAGE_FORM),
    ScoredField("pack_size", "pack_size", Comparison.NUMERIC),
    ScoredField("quantity", "quantity", Comparison.NUMERIC),
    ScoredField("unit_price", "unit_price", Comparison.NUMERIC),
    ScoredField("currency", "currency", Comparison.TEXT),
    ScoredField("incoterm", "incoterm", Comparison.INCOTERM),
    ScoredField("lead_time_days", "lead_time_days", Comparison.NUMERIC),
    ScoredField("shelf_life_months", "shelf_life_months", Comparison.NUMERIC),
)

FIELD_NAMES: Final[tuple[str, ...]] = tuple(spec.name for spec in SCORED_FIELDS)

# The only field a supplier states once for the whole document and never repeats
# per line. ``QuoteDocument.currency`` is documented as a hint that a line's own
# value beats; for *scoring* it is inherited downward, because a document-level
# extractor is not wrong about a line's currency, it merely wrote it once. Nothing
# else is inherited: ``QuoteDocument`` carries no other line-shaped field.
_DOCUMENT_FALLBACK_FIELDS: Final[frozenset[str]] = frozenset({"currency"})


# --------------------------------------------------------------------- the truth


class TruthLine(Protocol):
    """What scoring needs from one ground-truth line.

    Read-only members: ``GroundTruthLine`` is a frozen dataclass and satisfies
    this as-is, and so does anything rebuilt from the corpus manifest.
    """

    @property
    def line_no(self) -> int | None: ...
    @property
    def product_text(self) -> str | None: ...
    @property
    def inn_normalised(self) -> str | None: ...
    @property
    def strength_value(self) -> Decimal | None: ...
    @property
    def strength_unit(self) -> str | None: ...
    @property
    def dosage_form(self) -> str | None: ...
    @property
    def pack_size(self) -> int | None: ...
    @property
    def quantity(self) -> int | None: ...
    @property
    def unit_price(self) -> Decimal | None: ...
    @property
    def currency(self) -> str | None: ...
    @property
    def incoterm(self) -> str | None: ...
    @property
    def lead_time_days(self) -> int | None: ...
    @property
    def shelf_life_months(self) -> int | None: ...


class TruthQuote(Protocol):
    """What scoring needs from one ground-truth document."""

    @property
    def lines(self) -> Sequence[TruthLine]: ...


# ---------------------------------------------------------------- normalisation


def normalised_text(value: object) -> str:
    """Fold a string the way the rest of the system folds it, for comparison.

    ``normalise_inn`` lowercases, strips accents, reduces punctuation to
    whitespace and collapses runs of space. Its split-off salt is *re-joined*
    here rather than dropped: "amoxicillin trihydrate" and "amoxicillin" are the
    same molecule to the matcher but they are not the same extraction, and a
    scorer that erased the difference would report an extractor as correct for
    losing the salt.

    Text that folds away to nothing — a bare "%" as a strength unit — falls back
    to the raw casefolded string, so two different punctuation-only values do not
    both fold to "" and compare equal.
    """
    text = str(value).strip()
    base, salt = normalise_inn(text)
    folded = f"{base} {salt}" if salt else base
    return folded or text.casefold()


def _as_decimal(value: object) -> Decimal | None:
    """Exact numeric value, or ``None`` when the value is not a number.

    Via ``str`` so a JSON float does not bring its binary representation error
    into a tolerance comparison.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):  # bool is an int; a boolean quantity is a bug
        return None
    if isinstance(value, int | float | str):
        try:
            return Decimal(str(value).strip())
        except InvalidOperation:
            return None
    return None


def _as_dosage_form(value: object) -> DosageForm:
    """Canonical dosage form. Exact member values win over the fuzzy reader."""
    if isinstance(value, DosageForm):
        return value
    text = str(value).strip()
    try:
        return DosageForm(text.lower())
    except ValueError:
        return normalise_dosage_form(text)


def _as_incoterm(value: object) -> Incoterm:
    """Canonical incoterm. Exact member values win over the fuzzy reader."""
    if isinstance(value, Incoterm):
        return value
    text = str(value).strip()
    try:
        return Incoterm(text.upper())
    except ValueError:
        return parse_incoterm(text)


def values_equal(comparison: Comparison, predicted: object, truth: object) -> bool:
    """Compare two present values. Neither side may be ``None`` — callers split
    the null cases out first, because null-vs-present is a different metric."""
    match comparison:
        case Comparison.NUMERIC:
            left, right = _as_decimal(predicted), _as_decimal(truth)
            if left is None or right is None:
                return False
            return abs(left - right) <= NUMERIC_TOLERANCE
        case Comparison.DOSAGE_FORM:
            return _as_dosage_form(predicted) is _as_dosage_form(truth)
        case Comparison.INCOTERM:
            return _as_incoterm(predicted) is _as_incoterm(truth)
        case Comparison.TEXT:
            return normalised_text(predicted) == normalised_text(truth)


# -------------------------------------------------------------------- alignment


@dataclass(frozen=True)
class LinePair:
    """One aligned (predicted, truth) line pair and the similarity that bought it."""

    predicted_index: int
    truth_index: int
    similarity: float


@dataclass(frozen=True)
class LineAlignment:
    """The one-to-one assignment, plus what fell off each side."""

    pairs: tuple[LinePair, ...]
    spurious: tuple[int, ...]
    """Indices into the predicted lines that matched no truth line."""
    missed: tuple[int, ...]
    """Indices into the truth lines that no predicted line claimed."""

    def to_dict(self) -> dict[str, Any]:
        return {
            "pairs": [
                {
                    "predicted_index": pair.predicted_index,
                    "truth_index": pair.truth_index,
                    "similarity": round(pair.similarity, 4),
                }
                for pair in self.pairs
            ],
            "spurious": list(self.spurious),
            "missed": list(self.missed),
        }


def name_similarity(left: str | None, right: str | None) -> float:
    """Normalised product-name similarity in ``[0, 1]``.

    ``token_set_ratio`` because supplier wording reorders and pads freely
    ("Paracetamol Tablets BP 500mg" against "500mg paracetamol tablets"); it is
    the same comparator the fuzzy matching tier uses (plan.md Prompt 16), so
    alignment and matching do not disagree about what "similar" means.
    """
    if not left or not right:
        return 0.0
    return float(fuzz.token_set_ratio(normalised_text(left), normalised_text(right))) / 100.0


def align_lines(
    predicted: Sequence[ExtractedLine],
    truth: Sequence[TruthLine],
    *,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> LineAlignment:
    """Greedy one-to-one assignment of predicted lines to truth lines.

    Every candidate pair is scored, sorted by descending similarity, and taken in
    that order; a pair is skipped once either side has been claimed. Ties break on
    ``(predicted_index, truth_index)`` so the result never depends on dict or sort
    stability — the same inputs always produce the same alignment.

    A second pass then pairs leftover lines by equal ``line_no``, but **only**
    where the predicted line has no product text at all. That is the one case
    worth rescuing: a row the extractor found and whose name it failed to read.
    Without it, a blank ``product_text`` would report the row as
    spurious-plus-missed and hide both the field that was actually wrong and the
    eleven that were right. It deliberately does not rescue a row that *has* a
    name and simply did not resemble anything — two differently-named rows sharing
    a line number are not evidence of the same product. The one-to-one guarantee
    holds throughout: only unclaimed lines on both sides are eligible.
    """
    scored: list[tuple[float, int, int]] = []
    for predicted_index, predicted_line in enumerate(predicted):
        for truth_index, truth_line in enumerate(truth):
            similarity = name_similarity(predicted_line.product_text, truth_line.product_text)
            if similarity >= min_similarity:
                scored.append((similarity, predicted_index, truth_index))
    scored.sort(key=lambda item: (-item[0], item[1], item[2]))

    claimed_predicted: set[int] = set()
    claimed_truth: set[int] = set()
    pairs: list[LinePair] = []
    for similarity, predicted_index, truth_index in scored:
        if predicted_index in claimed_predicted or truth_index in claimed_truth:
            continue
        claimed_predicted.add(predicted_index)
        claimed_truth.add(truth_index)
        pairs.append(LinePair(predicted_index, truth_index, similarity))

    for predicted_index, predicted_line in enumerate(predicted):
        if (
            predicted_index in claimed_predicted
            or predicted_line.line_no is None
            or predicted_line.product_text
        ):
            continue
        for truth_index, truth_line in enumerate(truth):
            if truth_index in claimed_truth or truth_line.line_no is None:
                continue
            if predicted_line.line_no == truth_line.line_no:
                claimed_predicted.add(predicted_index)
                claimed_truth.add(truth_index)
                pairs.append(LinePair(predicted_index, truth_index, 0.0))
                break

    pairs.sort(key=lambda pair: (pair.truth_index, pair.predicted_index))
    return LineAlignment(
        pairs=tuple(pairs),
        spurious=tuple(index for index in range(len(predicted)) if index not in claimed_predicted),
        missed=tuple(index for index in range(len(truth)) if index not in claimed_truth),
    )


# ----------------------------------------------------------------------- scores


def _rate(numerator: int, denominator: int) -> float | None:
    """``None``, not zero, when the denominator is empty.

    A field the corpus never states has no exact-match rate. Reporting 0.0 would
    read as total failure and reporting 1.0 as perfection; both are lies about a
    measurement that was not taken.
    """
    return None if denominator == 0 else numerator / denominator


@dataclass(frozen=True)
class FieldScore:
    """One field's tallies over the aligned line pairs.

    Invariants: ``truth_present == exact + wrong + missed`` and
    ``truth_null == hallucinated + correctly_null``.
    """

    field: str
    truth_present: int = 0
    truth_null: int = 0
    exact: int = 0
    wrong: int = 0
    missed: int = 0
    hallucinated: int = 0

    @property
    def correctly_null(self) -> int:
        return self.truth_null - self.hallucinated

    @property
    def exact_match_rate(self) -> float | None:
        return _rate(self.exact, self.truth_present)

    @property
    def miss_rate(self) -> float | None:
        """Null-when-truth-present."""
        return _rate(self.missed, self.truth_present)

    @property
    def hallucination_rate(self) -> float | None:
        """Value-when-truth-null. The expensive failure."""
        return _rate(self.hallucinated, self.truth_null)

    def __add__(self, other: FieldScore) -> FieldScore:
        if self.field != other.field:
            raise ValueError(f"cannot add scores for different fields: {self.field}, {other.field}")
        return FieldScore(
            field=self.field,
            truth_present=self.truth_present + other.truth_present,
            truth_null=self.truth_null + other.truth_null,
            exact=self.exact + other.exact,
            wrong=self.wrong + other.wrong,
            missed=self.missed + other.missed,
            hallucinated=self.hallucinated + other.hallucinated,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "field": self.field,
            "truth_present": self.truth_present,
            "truth_null": self.truth_null,
            "exact": self.exact,
            "wrong": self.wrong,
            "missed": self.missed,
            "hallucinated": self.hallucinated,
            "exact_match_rate": self.exact_match_rate,
            "miss_rate": self.miss_rate,
            "hallucination_rate": self.hallucination_rate,
        }


@dataclass(frozen=True)
class ScoreTotals:
    """Counters shared by a single-quote score and a whole-corpus score.

    ``fields`` covers the aligned pairs only, which is what "per-field metrics
    across aligned lines" means. The two loose counters carry what falls outside
    an alignment so that overall precision and recall still see it: a spurious
    line's values are false positives and a missed line's values are false
    negatives, and a metric that ignored them would reward an extractor for
    dropping every line it was unsure of.
    """

    fields: tuple[FieldScore, ...]
    truth_lines: int
    predicted_lines: int
    aligned_lines: int
    spurious_lines: int
    missed_lines: int
    spurious_values: int
    unaligned_truth_values: int

    @property
    def field_scores(self) -> Mapping[str, FieldScore]:
        return {score.field: score for score in self.fields}

    @property
    def correct_values(self) -> int:
        return sum(score.exact for score in self.fields)

    @property
    def predicted_values(self) -> int:
        return (
            sum(score.exact + score.wrong + score.hallucinated for score in self.fields)
            + self.spurious_values
        )

    @property
    def truth_values(self) -> int:
        return (
            sum(score.exact + score.wrong + score.missed for score in self.fields)
            + self.unaligned_truth_values
        )

    @property
    def hallucinated_values(self) -> int:
        return sum(score.hallucinated for score in self.fields)

    @property
    def truth_null_values(self) -> int:
        return sum(score.truth_null for score in self.fields)

    @property
    def precision(self) -> float | None:
        """Of the values the extractor asserted, how many were right."""
        return _rate(self.correct_values, self.predicted_values)

    @property
    def recall(self) -> float | None:
        """Of the values the documents actually state, how many were recovered."""
        return _rate(self.correct_values, self.truth_values)

    @property
    def f1(self) -> float | None:
        precision, recall = self.precision, self.recall
        if precision is None or recall is None or precision + recall == 0:
            return None
        return 2 * precision * recall / (precision + recall)

    @property
    def hallucination_rate(self) -> float | None:
        """Across aligned pairs: values invented where the document says nothing."""
        return _rate(self.hallucinated_values, self.truth_null_values)

    @property
    def line_precision(self) -> float | None:
        return _rate(self.aligned_lines, self.predicted_lines)

    @property
    def line_recall(self) -> float | None:
        return _rate(self.aligned_lines, self.truth_lines)

    def overall_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "hallucination_rate": self.hallucination_rate,
            "correct_values": self.correct_values,
            "predicted_values": self.predicted_values,
            "truth_values": self.truth_values,
            "hallucinated_values": self.hallucinated_values,
            "truth_null_values": self.truth_null_values,
            "truth_lines": self.truth_lines,
            "predicted_lines": self.predicted_lines,
            "aligned_lines": self.aligned_lines,
            "spurious_lines": self.spurious_lines,
            "missed_lines": self.missed_lines,
            "line_precision": self.line_precision,
            "line_recall": self.line_recall,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall_dict(),
            "fields": [score.to_dict() for score in self.fields],
        }


@dataclass(frozen=True)
class ExtractionScore(ScoreTotals):
    """One document scored against its ground truth."""

    quote_id: str | None = None
    alignment: LineAlignment = LineAlignment((), (), ())

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["quote_id"] = self.quote_id
        payload["alignment"] = self.alignment.to_dict()
        return payload

    def summary_dict(self) -> dict[str, Any]:
        """The per-quote row of a baseline: overall numbers, no field breakdown."""
        return {"quote_id": self.quote_id, **self.overall_dict()}


@dataclass(frozen=True)
class CorpusScore(ScoreTotals):
    """Many documents, summed. Rates are computed from the summed counters — a
    mean of per-quote rates would weight a one-line quote like a six-line one."""

    quotes: int = 0

    @classmethod
    def from_scores(cls, scores: Sequence[ExtractionScore]) -> CorpusScore:
        totals = {spec.name: FieldScore(field=spec.name) for spec in SCORED_FIELDS}
        for score in scores:
            for field_score in score.fields:
                totals[field_score.field] = totals[field_score.field] + field_score
        return cls(
            fields=tuple(totals[name] for name in FIELD_NAMES),
            truth_lines=sum(score.truth_lines for score in scores),
            predicted_lines=sum(score.predicted_lines for score in scores),
            aligned_lines=sum(score.aligned_lines for score in scores),
            spurious_lines=sum(score.spurious_lines for score in scores),
            missed_lines=sum(score.missed_lines for score in scores),
            spurious_values=sum(score.spurious_values for score in scores),
            unaligned_truth_values=sum(score.unaligned_truth_values for score in scores),
            quotes=len(scores),
        )

    def to_dict(self) -> dict[str, Any]:
        payload = super().to_dict()
        payload["quotes"] = self.quotes
        return payload


# ---------------------------------------------------------------------- scoring


@dataclass
class _Tally:
    truth_present: int = 0
    truth_null: int = 0
    exact: int = 0
    wrong: int = 0
    missed: int = 0
    hallucinated: int = 0


def _predicted_value(document: QuoteDocument, line: ExtractedLine, spec: ScoredField) -> Any:
    value = getattr(line, spec.name)
    if value is None and spec.name in _DOCUMENT_FALLBACK_FIELDS:
        return getattr(document, spec.name, None)
    return value


def score_extraction(
    predicted: QuoteDocument,
    truth: TruthQuote,
    *,
    quote_id: str | None = None,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> ExtractionScore:
    """Score one extracted document against the ground truth it came from.

    Lines are aligned first (see :func:`align_lines`); the per-field tallies then
    run over the aligned pairs only. Values on lines that never aligned are still
    counted — into ``spurious_values`` and ``unaligned_truth_values`` — so that
    overall precision and recall describe the whole document rather than the part
    of it the extractor happened to get roughly right.
    """
    alignment = align_lines(predicted.lines, truth.lines, min_similarity=min_similarity)
    tallies = {spec.name: _Tally() for spec in SCORED_FIELDS}

    for pair in alignment.pairs:
        predicted_line = predicted.lines[pair.predicted_index]
        truth_line = truth.lines[pair.truth_index]
        for spec in SCORED_FIELDS:
            tally = tallies[spec.name]
            predicted_value = _predicted_value(predicted, predicted_line, spec)
            truth_value = getattr(truth_line, spec.truth_attr)
            if truth_value is None:
                tally.truth_null += 1
                if predicted_value is not None:
                    tally.hallucinated += 1
                continue
            tally.truth_present += 1
            if predicted_value is None:
                tally.missed += 1
            elif values_equal(spec.comparison, predicted_value, truth_value):
                tally.exact += 1
            else:
                tally.wrong += 1

    spurious_values = sum(
        1
        for index in alignment.spurious
        for spec in SCORED_FIELDS
        if _predicted_value(predicted, predicted.lines[index], spec) is not None
    )
    unaligned_truth_values = sum(
        1
        for index in alignment.missed
        for spec in SCORED_FIELDS
        if getattr(truth.lines[index], spec.truth_attr) is not None
    )

    return ExtractionScore(
        fields=tuple(
            FieldScore(
                field=name,
                truth_present=tally.truth_present,
                truth_null=tally.truth_null,
                exact=tally.exact,
                wrong=tally.wrong,
                missed=tally.missed,
                hallucinated=tally.hallucinated,
            )
            for name, tally in ((spec.name, tallies[spec.name]) for spec in SCORED_FIELDS)
        ),
        truth_lines=len(truth.lines),
        predicted_lines=len(predicted.lines),
        aligned_lines=len(alignment.pairs),
        spurious_lines=len(alignment.spurious),
        missed_lines=len(alignment.missed),
        spurious_values=spurious_values,
        unaligned_truth_values=unaligned_truth_values,
        quote_id=quote_id,
        alignment=alignment,
    )

"""Provenance confidence scoring — spec §7.1 and §7.3, plan.md Prompt 18 (pure half).

Spec §7's central claim, and the reason this module exists at all: **confidence is
derived from how a value was obtained, never self-reported by the model.** A model
asked how sure it is will say 0.95 about a hallucinated pack size. "This string was
found verbatim in the source text at offset 412" is a fact, and a fact is the only
thing worth persisting into a number a human will act on.

So every score here is a lookup, not a judgement:

* the *match* score is a function of which cascade tier resolved the line (§7.1);
* the *field* score is a function of the provenance label the extractor reported
  for that field (§7.3);
* the *line* score is the minimum across the match and the required fields — a
  line is only as trustworthy as its weakest necessary part.

Pure: no I/O, no model call, no clock, no session, no settings object. Everything
configurable arrives as an argument, which is the same idiom ``policy.py`` uses
and the reason both are testable with hand-built objects.

Two design points that are load-bearing rather than stylistic:

**Absence is not a low score.** A field the document never stated is
``OUTSTANDING``, a distinct type — not 0.0. Returning 0.0 would make "we read it
and it is worthless" indistinguishable from "there is nothing to read", and those
two lead to opposite actions: the first escalates to a human, the second is
chased from the supplier.

**Consensus is a parameter, not a call.** The independent second extraction
(AGENT_CONTRACT §5) is impure and lives in ``enrichment/extraction/consensus.py``.
This module defines the shape it reports into and applies the arithmetic, so the
scoring rule stays testable without a client.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from decimal import ROUND_DOWN, Decimal
from enum import Enum, StrEnum
from types import MappingProxyType
from typing import Literal, Protocol, TypeAlias, runtime_checkable

from titrate.domain.schemas import ExtractedLine

__all__ = [
    "ALL_LINE_FIELDS",
    "CONFIDENCE_EXPONENT",
    "CONSENSUS_DISAGREEMENT_CONFIDENCE",
    "DEFAULT_AUTO_ACCEPT_MIN",
    "DEFAULT_REQUIRED_FIELDS",
    "EMBEDDING_BASE",
    "EXACT_SCORE",
    "FUZZY_BASE",
    "KNOWN_TIERS",
    "LLM_SCORE",
    "NONE_SCORE",
    "OPTIONAL_LINE_FIELDS",
    "OUTSTANDING",
    "PROVENANCE_SCORES",
    "SIMILARITY_WEIGHT",
    "ConsensusOutcome",
    "FieldScore",
    "LineConfidence",
    "MatchLike",
    "Outstanding",
    "Provenance",
    "field_confidence",
    "line_confidence",
    "match_confidence",
]


# --------------------------------------------------------------------------- scale

#: ``quote_line.confidence`` is ``numeric(4,3)``. Producing the value at the scale
#: the column holds means the number in a test, the number in the log and the
#: number in the database are the same one — a wider Decimal would be rounded by
#: the driver, silently, long after every assertion here had passed.
CONFIDENCE_EXPONENT = Decimal("0.001")


def _scale(value: Decimal) -> Decimal:
    """Bring a computed confidence to the persisted scale, rounding *down*.

    Toward zero, never half-up: a confidence is compared against a safety
    threshold, so rounding 0.91975 up to 0.920 would hand a line a certainty
    nobody computed. Under-reporting sends a line to a human; over-reporting
    signs a purchase order.
    """
    return value.quantize(CONFIDENCE_EXPONENT, rounding=ROUND_DOWN)


def _require_decimal(value: object, *, label: str) -> Decimal:
    # bool is an int, int is not a Decimal — anything but a Decimal is refused
    # rather than coerced. AGENT_CONTRACT §8: a float here is the whole bug class
    # this module is written to avoid.
    if type(value) is not Decimal:
        raise TypeError(f"{label} must be a Decimal, got {type(value).__name__} {value!r}")
    if not value.is_finite():
        raise ValueError(f"{label} must be finite, got {value}")
    if not Decimal(0) <= value <= Decimal(1):
        raise ValueError(f"{label} must be between 0 and 1 inclusive, got {value}")
    return value


# ------------------------------------------------------------------ §7.1 match tiers

EXACT_SCORE = Decimal("1.00")
FUZZY_BASE = Decimal("0.70")
EMBEDDING_BASE = Decimal("0.55")
SIMILARITY_WEIGHT = Decimal("0.25")
LLM_SCORE = Decimal("0.60")
NONE_SCORE = Decimal("0.00")

#: The tier vocabulary, by value. ``MatchTier`` is declared in ``domain/enums.py``
#: (layer 2) and aliased by seam I4 in ``enrichment/matching/types.py`` (layer 3);
#: ``decision/`` may import neither (AGENT_CONTRACT §1), so the tiers are matched
#: on the ``StrEnum`` *value*, which is also what the persisted column holds.
#: ``tests/decision/test_confidence.py`` pins this set against the real enum.
KNOWN_TIERS = frozenset({"exact", "fuzzy", "embedding", "llm", "none"})


@runtime_checkable
class MatchLike(Protocol):
    """Structural stand-in for seam I4's ``MatchResult``.

    Read-only and structural rather than an import: ``MatchResult`` lives in
    ``enrichment/`` (layer 3), and keeping the pure core free of it means
    ``match_confidence`` can be tested — and reused — with a two-field object.
    Any frozen dataclass with ``tier`` and ``similarity`` satisfies it, and the
    real ``MatchResult`` does so without knowing this protocol exists.
    """

    @property
    def tier(self) -> str: ...

    @property
    def similarity(self) -> float: ...


def match_confidence(result: MatchLike) -> Decimal:
    """Score a catalogue match by the tier that produced it (spec §7.1).

    ``similarity`` is read through its decimal string form: ``Decimal(0.88)`` is
    0.88000000000000000444089209850062616169452667236328125, which no spec table
    can be asserted against.
    """
    tier = str(result.tier)
    if tier not in KNOWN_TIERS:
        raise ValueError(
            f"unknown match tier {result.tier!r}; expected one of {sorted(KNOWN_TIERS)}"
        )

    similarity = _normalised_similarity(result.similarity)
    if tier == "exact":
        return _scale(EXACT_SCORE)
    if tier == "fuzzy":
        return _scale(FUZZY_BASE + SIMILARITY_WEIGHT * similarity)
    if tier == "embedding":
        return _scale(EMBEDDING_BASE + SIMILARITY_WEIGHT * similarity)
    if tier == "llm":
        return _scale(LLM_SCORE)
    return _scale(NONE_SCORE)


def _normalised_similarity(similarity: float) -> Decimal:
    """Seam I4 promises 0.0-1.0. Checked on every tier, including the ones that ignore it.

    A raw RapidFuzz score of 88.0 reaching the fuzzy branch would compute 22.70 and
    clear every threshold in the system; letting it pass unchecked through ``exact``
    would leave it travelling until it met a tier that reads it.
    """
    value = Decimal(str(similarity))
    if not value.is_finite() or not Decimal(0) <= value <= Decimal(1):
        raise ValueError(f"similarity must be normalised to 0.0-1.0, got {similarity!r}")
    return value


# ------------------------------------------------------------- §7.3 field provenance

#: Mirrors ``enrichment.extraction.schema.Provenance``. Re-declared rather than
#: imported because ``decision/`` is layer 4 and pure (AGENT_CONTRACT §1); the
#: copy is pinned against the original by a test, so a rename in the extraction
#: schema fails the build instead of silently making every real provenance
#: unrecognised.
Provenance: TypeAlias = Literal["verbatim", "normalised", "inferred"]

PROVENANCE_SCORES: Mapping[Provenance, Decimal] = MappingProxyType(
    {
        # Locatable in the source text by span: the strongest evidence available
        # short of a catalogue identity.
        "verbatim": Decimal("0.95"),
        # The document said it, written differently ("500mg" -> 500 + "mg"). The
        # 0.05 gap is the normalisation table's own fallibility, nothing more.
        "normalised": Decimal("0.90"),
        # Not literally present. The model may well be right, but the value has no
        # witness in the document, which is the one thing this scale measures.
        "inferred": Decimal("0.60"),
    }
)


class Outstanding(Enum):
    """The one value meaning "there is nothing here to be confident about".

    A single-member enum rather than ``None`` or ``0.0``: it narrows properly under
    ``is``, cannot be compared against a threshold by accident, and prints as
    itself in a traceback. ``0.0`` would be a *score* — indistinguishable from a
    value that was read and found worthless — and the two demand opposite actions.
    """

    OUTSTANDING = "outstanding"

    def __repr__(self) -> str:
        return self.name


OUTSTANDING = Outstanding.OUTSTANDING

#: What one field is worth: a score, or nothing to score.
FieldScore: TypeAlias = Decimal | Outstanding


def field_confidence(provenance: Provenance | None) -> FieldScore:
    """Score one extracted field by how it was obtained (spec §7.3).

    ``None`` means the document does not state the value — the extraction schema's
    own convention. That is not a bad score; it is the absence of one, and it comes
    back as ``OUTSTANDING`` so the caller has to decide between chasing the supplier
    and escalating to a human rather than averaging a zero into a line.
    """
    if provenance is None:
        return OUTSTANDING
    try:
        return _scale(PROVENANCE_SCORES[provenance])
    except KeyError:
        raise ValueError(
            f"unknown provenance {provenance!r}; expected one of {sorted(PROVENANCE_SCORES)}"
        ) from None


# ------------------------------------------------------------------ §7.3 consensus


class ConsensusOutcome(StrEnum):
    """What the independent second extraction had to say about one field.

    The second call is impure and lands in the next phase (AGENT_CONTRACT §5); this
    is the shape it reports into. ``StrEnum`` so it persists and renders as the
    plain word.
    """

    #: The second extraction produced the same value. Confidence is multiplied by
    #: 1.0 — corroboration is not new evidence about *how* the value was obtained,
    #: and this scale measures only that.
    AGREED = "agreed"
    #: The second extraction produced a different value. One of the two is wrong and
    #: nothing here can say which, so the field is clamped below auto_accept_min.
    DISAGREED = "disagreed"
    #: No second opinion: the call was skipped, refused, or returned null for this
    #: field. Neither corroboration nor contradiction, so the provenance score
    #: stands untouched — reading a failed call as agreement would manufacture
    #: confidence, and reading it as disagreement would punish an outage.
    UNAVAILABLE = "unavailable"


#: spec §7.3: "disagreement clamps it to 0.40, which forces escalation". The number
#: is only meaningful because it sits below ``auto_accept_min``; a test asserts that
#: relationship so moving either one alone fails the build.
CONSENSUS_DISAGREEMENT_CONFIDENCE = Decimal("0.40")


# ------------------------------------------------------------------ §3.5 field policy

#: The line vocabulary, straight from seam I3 so the two cannot drift.
ALL_LINE_FIELDS = ExtractedLine.extracted_field_names()

#: spec §3.5's default required set. The spec calls it configurable and no config
#: key exists for it yet, so ``line_confidence`` takes it as a keyword argument and
#: this constant keeps the default honest in one place — the ``policy.py`` idiom.
DEFAULT_REQUIRED_FIELDS = frozenset(
    {
        "inn",
        "strength_value",
        "strength_unit",
        "dosage_form",
        "pack_size",
        "quantity",
        "unit_price",
        "currency",
        "incoterm",
        "shelf_life_months",
    }
)

#: Everything else. ``lead_time_days`` is optional by spec §3.5's own sentence;
#: ``product_text`` is optional by omission from the same list, which matters —
#: it scores 47.19% against a narrower ground truth (WAVE_3_REPORT §8(d)), so
#: requiring it would route most of the corpus to review over a disagreement
#: about granularity rather than about the document.
OPTIONAL_LINE_FIELDS = ALL_LINE_FIELDS - DEFAULT_REQUIRED_FIELDS

#: Mirrors ``config/default.yaml`` ``confidence.auto_accept_min``. Callers holding
#: settings pass their own; this is the default the shipped config states.
DEFAULT_AUTO_ACCEPT_MIN = Decimal("0.85")


@dataclass(frozen=True, slots=True)
class LineConfidence:
    """One line's confidence, and the working that produced it.

    ``fields`` is the map persisted to ``quote_line.field_confidence`` and shown
    beside each value in the review UI. ``outstanding`` is deliberately a separate
    set rather than a zero in ``fields``: those fields have no confidence, they
    have an absence, and it is the chase path that answers them.
    """

    overall: Decimal
    match: Decimal
    fields: Mapping[str, Decimal]
    outstanding: frozenset[str]
    consensus: Mapping[str, ConsensusOutcome]

    def __post_init__(self) -> None:
        # Copy before freezing: a caller who keeps editing the dict it passed in
        # must not be able to change a score that has already been reported.
        object.__setattr__(self, "fields", MappingProxyType(dict(self.fields)))
        object.__setattr__(self, "consensus", MappingProxyType(dict(self.consensus)))
        object.__setattr__(self, "outstanding", frozenset(self.outstanding))

    def clears(self, threshold: Decimal) -> bool:
        """Whether the line may be written without review (spec §7.4).

        Inclusive at the threshold: ``auto_accept_min`` and ``review_below`` are the
        same number in the config, so a line sitting exactly on it must land in one
        bucket rather than both.
        """
        _require_decimal(threshold, label="threshold")
        return self.overall >= threshold

    def as_json(self) -> dict[str, str]:
        """The ``quote_line.field_confidence`` payload, JSON-safe and float-free.

        Decimals render as strings rather than floats: 0.95 has no exact binary
        form, and this is the number a reviewer is shown next to a price.
        """
        return {name: str(score) for name, score in sorted(self.fields.items())}


def line_confidence(
    match_conf: Decimal,
    field_confs: Mapping[str, FieldScore],
    consensus_results: Mapping[str, ConsensusOutcome] | None = None,
    *,
    required_fields: frozenset[str] = DEFAULT_REQUIRED_FIELDS,
) -> LineConfidence:
    """Combine a match score and per-field scores into one line's confidence.

    Overall is the **minimum** across the match confidence and the confidences of
    the *required* fields (spec §3.5). Not a mean: a line whose price was inferred
    while nine other fields were verbatim averages to 0.915 and auto-accepts, which
    is precisely the outcome the whole design exists to prevent.

    Optional fields are scored, persisted and shown, but never counted against the
    line — a doubtful ``lead_time_days`` is an annoyance, not a reason to stop.

    A required field that is ``OUTSTANDING`` (or simply absent from ``field_confs``)
    does not lower the score either. It has no confidence to contribute; it is
    reported in ``LineConfidence.outstanding``, and it is the chase path that
    answers it. That split is what keeps "we could not read it" and "we read it
    badly" from collapsing into the same number.

    ``consensus_results`` arrives as data (AGENT_CONTRACT §5). Agreement multiplies
    by 1.0; disagreement clamps the field to ``CONSENSUS_DISAGREEMENT_CONFIDENCE``.
    The clamp is a ``min``, never an assignment, so a disagreement can only ever
    lower a score.
    """
    _require_decimal(match_conf, label="match_conf")
    _require_fields_known(field_confs, label="field_confs")
    _require_fields_known(required_fields, label="required_fields")
    consensus = dict(consensus_results or {})
    _require_fields_known(consensus, label="consensus_results")

    scored: dict[str, Decimal] = {}
    outstanding: set[str] = set()
    for name, score in field_confs.items():
        if score is OUTSTANDING:
            outstanding.add(name)
            continue
        scored[name] = _require_decimal(score, label=f"field_confs[{name!r}]")

    # A field a caller never mentioned is a field the document never stated.
    outstanding |= required_fields - set(scored)
    outstanding &= required_fields  # an absent optional field is never chased for

    for name, outcome in consensus.items():
        if outcome is not ConsensusOutcome.DISAGREED or name not in scored:
            # A second opinion on a value the first pass never found is a discovery,
            # not a contradiction, and inventing 0.40 for it would score a field
            # that has no value to score.
            continue
        scored[name] = min(scored[name], CONSENSUS_DISAGREEMENT_CONFIDENCE)

    necessary = [match_conf, *(score for name, score in scored.items() if name in required_fields)]
    return LineConfidence(
        overall=_scale(min(necessary)),
        match=match_conf,
        fields=scored,
        outstanding=frozenset(outstanding),
        consensus=consensus,
    )


def _require_fields_known(names: object, *, label: str) -> None:
    unknown = sorted(set(names) - ALL_LINE_FIELDS)  # type: ignore[call-overload]
    if unknown:
        raise ValueError(
            f"{label} names {unknown[0]!r}, which is not a line field; "
            f"expected names from {sorted(ALL_LINE_FIELDS)}"
        )

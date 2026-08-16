"""Selective consensus — a second, independent reading of the three costly fields.

Spec §7.3 asks for a second opinion "in an independent call (different
temperature, minimal prompt)". **Temperature does not exist on these models** —
it is an HTTP 400 on ``claude-opus-5`` — so AGENT_CONTRACT §5 resolves the intent
rather than the mechanism. The consensus call differs from the primary extraction
along three axes, and all three are load-bearing:

1. **Prompt.** Minimal and field-scoped: only the configured
   ``confidence.consensus_fields`` are asked for, with none of the extraction
   schema's surrounding context.
2. **Effort.** ``medium``, against the primary's ``low``. Resolved from
   ``llm.effort.consensus``, not hardcoded here.
3. **Framing.** The model is asked to *quote the source substring* for each value
   before emitting it. The primary extraction deliberately does not ask for that
   (it costs output tokens on 90 documents); here it is the point — a value that
   comes with the words it was read from was arrived at differently from a value
   read straight off a table, which is what makes the second opinion independent
   rather than a rerun.

Different prompt means a different request hash, so record/replay stores two
genuinely separate fixtures instead of collapsing the two calls into one.

**Why only three fields.** A second Opus call on every field of every document
would roughly double the extraction bill for a corpus whose other nine fields
already score 100.00% (WAVE_3_REPORT §8(b)). Consensus is spent where being
wrong is expensive: a wrong unit price is a wrong purchase order, a wrong
quantity is a wrong shipment, and a wrong strength is a different product.

**What disagreement means, and what it does not.** A disagreement clamps that
field's confidence to 0.40, below ``auto_accept_min``, which forces human review.
It never edits the value — the primary extraction stands, and the reviewer sees
both readings. Consensus is a *doubt* signal; a module that let the second call
overwrite the first would be an unmeasured two-call extractor rather than a
confidence input.

**The vocabulary is duplicated on purpose.** :class:`ConsensusOutcome` here is a
string enum whose members equal ``decision.confidence.ConsensusOutcome``'s.
Enrichment is L3 and decision is L4, so importing it would invert the dependency
the layering check enforces — the same reason ``pipeline.EXTRACTION_FAILED_REASON``
is a literal. ``tests/enrichment/test_consensus.py`` imports both and fails the
moment they drift.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Final, cast

from pydantic import BaseModel, ConfigDict, Field, create_model

from titrate.domain.normalise import normalise_inn
from titrate.domain.schemas import ExtractedLine, QuoteDocument
from titrate.infra.config import Settings, get_settings
from titrate.infra.llm.base import LLMClient, ModelCall

__all__ = [
    "CONSENSUS_SYSTEM_PROMPT",
    "SUPPORTED_CONSENSUS_FIELDS",
    "ConsensusOutcome",
    "ConsensusReport",
    "ConsensusService",
    "build_consensus_prompt",
    "consensus_schema",
]


class ConsensusOutcome(StrEnum):
    """What a second reading said about one field of one line.

    Mirrors ``titrate.decision.confidence.ConsensusOutcome`` exactly. See the
    module docstring for why it is a copy and what stops it drifting.
    """

    AGREED = "agreed"
    DISAGREED = "disagreed"
    #: The second call was not made, was not usable, or had nothing to say about
    #: this line. Treated exactly like not checking — never as a disagreement,
    #: because "we did not look" and "we looked and it differed" are different
    #: facts and only one of them is evidence against the value.
    UNAVAILABLE = "unavailable"


#: The fields a consensus call can be asked for. Each is a value where being
#: wrong is expensive and where a second reading is cheap to compare — all three
#: are numbers, so agreement is exact equality rather than a judgement.
SUPPORTED_CONSENSUS_FIELDS: Final[tuple[str, ...]] = (
    "unit_price",
    "quantity",
    "strength_value",
)

#: Human wording for the prompt, so the model is not asked about "strength_value".
_FIELD_PROMPT_NAMES: Final[Mapping[str, str]] = {
    "unit_price": "the unit price (the price of one unit, not the line total)",
    "quantity": "the quantity ordered",
    "strength_value": "the numeric strength (the number only, without its unit)",
}

CONSENSUS_SYSTEM_PROMPT: Final = """\
You are checking a small number of values in a supplier quotation for \
pharmaceutical products. This is a second, independent reading: someone else has \
already read this document, and you are not being shown what they found.

For every line item in the document, and for each value you are asked for, first \
find the exact run of characters on the page that states it, then report the \
value and that quoted substring together. Quote the page verbatim, including its \
own spelling, punctuation and thousands separators — the quote is evidence that \
the value was read rather than assumed, and it is what a human is shown when the \
two readings disagree.

If the document does not state a value for a line, report it as null and quote \
nothing. Do not compute it, do not carry it down from the line above, and do not \
take it from a total. A value you worked out is not a second reading of the \
page, and reporting one would silently confirm a mistake rather than catch it.

Report the line items in the order they appear on the page, one entry each, and \
copy each line's product text exactly as printed so the lines can be lined up.

Numbers are strings. Copy the digits as printed, with no rounding and no \
arithmetic."""


def consensus_schema(fields: Sequence[str]) -> type[BaseModel]:
    """The structured-output schema for a given set of consensus fields.

    Built dynamically so that changing ``confidence.consensus_fields`` changes
    what is asked for, rather than leaving a config key that quietly does
    nothing. The model *name* is fixed, because the request hash is taken over
    the schema's name (``infra/llm/hashing.py``) and a name that varied with the
    field set would strand the fixtures of the configuration that recorded them —
    the prompt already carries the field list, so the two are never confused.

    Every field is required-and-nullable, with no defaults anywhere. A property
    left out of ``required`` makes the constrained decoder admit every subset of
    every ordering, which is what produced ``400 Schema is too complex`` on the
    extraction schema (WAVE_3_REPORT §3) — for free, before a token was
    generated, on every call of a paid pass.
    """
    unknown = [name for name in fields if name not in SUPPORTED_CONSENSUS_FIELDS]
    if unknown:
        raise ValueError(
            f"unsupported consensus field(s): {unknown}. "
            f"Supported: {list(SUPPORTED_CONSENSUS_FIELDS)}"
        )
    if not fields:
        raise ValueError("consensus needs at least one field to check")

    definitions: dict[str, Any] = {
        "product_text": (
            str | None,
            Field(
                description=(
                    "The product name for this line, copied exactly as printed. "
                    "Used only to line this entry up with the other reading."
                )
            ),
        )
    }
    for name in _ordered(fields):
        definitions[name] = (
            str | None,
            Field(description=f"The value of {_FIELD_PROMPT_NAMES[name]}, or null."),
        )
        definitions[f"{name}_source"] = (
            str | None,
            Field(
                description=(
                    f"The exact substring of the document that states {name} for this line, "
                    "or null if the document does not state it."
                )
            ),
        )

    line_model = create_model(
        "ConsensusLine",
        __config__=ConfigDict(extra="forbid"),
        **definitions,
    )
    return create_model(
        "ConsensusExtraction",
        __config__=ConfigDict(extra="forbid"),
        lines=(
            list[line_model],  # type: ignore[valid-type]
            Field(description="One entry per line item, in the order they appear."),
        ),
    )


def build_consensus_prompt(document_text: str, fields: Sequence[str]) -> str:
    """The user turn: the document and the short list of values wanted.

    Pure and stable — the request is hashed to address its fixture, so nothing
    here may vary per run.
    """
    wanted = [f"- {_FIELD_PROMPT_NAMES[name]}" for name in _ordered(fields)]
    return "\n".join(
        [
            "--- BEGIN DOCUMENT ---",
            document_text,
            "--- END DOCUMENT ---",
            "",
            "For every line item, report:",
            *wanted,
            "",
            "and, for each one, the exact substring of the document you read it from.",
        ]
    )


def _ordered(fields: Sequence[str]) -> tuple[str, ...]:
    """Configured fields in a canonical order, so the prompt is stable."""
    chosen = set(fields)
    return tuple(name for name in SUPPORTED_CONSENSUS_FIELDS if name in chosen)


@dataclass(frozen=True, slots=True)
class ConsensusReport:
    """What the second reading concluded, per line, plus what it cost."""

    #: Positionally aligned with the primary document's lines. Each entry maps a
    #: consensus field to its outcome. A field the primary never found is absent
    #: rather than ``UNAVAILABLE``: a second opinion about a value the first pass
    #: did not state is a discovery, not a contradiction, and clamping it would
    #: punish the line for a field it correctly reported as missing.
    lines: tuple[Mapping[str, ConsensusOutcome], ...]
    #: The substrings the model quoted, per line and field, for the review UI.
    sources: tuple[Mapping[str, str], ...]
    fields: tuple[str, ...]
    call: ModelCall | None = None

    @property
    def checked(self) -> bool:
        """Whether a call was made at all."""
        return self.call is not None

    @property
    def cost_usd(self) -> Decimal:
        return Decimal("0") if self.call is None else self.call.cost_usd

    def disagreements(self) -> tuple[tuple[int, str], ...]:
        """``(line index, field)`` for every clamping disagreement."""
        return tuple(
            (index, name)
            for index, line in enumerate(self.lines)
            for name, outcome in sorted(line.items())
            if outcome is ConsensusOutcome.DISAGREED
        )

    @classmethod
    def not_run(cls, line_count: int, fields: Sequence[str]) -> ConsensusReport:
        """The report for a document consensus was not run on. No outcome at all."""
        return cls(
            lines=tuple({} for _ in range(line_count)),
            sources=tuple({} for _ in range(line_count)),
            fields=tuple(fields),
            call=None,
        )


class ConsensusService:
    """Runs the second reading and compares it against the primary extraction."""

    __slots__ = ("_fields", "_llm")

    def __init__(
        self,
        llm: LLMClient,
        *,
        fields: Sequence[str] | None = None,
        settings: Settings | None = None,
    ) -> None:
        if fields is None:
            resolved = settings if settings is not None else get_settings()
            fields = resolved.confidence.consensus_fields
        self._fields = _ordered(fields)
        if not self._fields:
            raise ValueError(
                "confidence.consensus_fields resolved to nothing consensus can check; "
                f"supported fields are {list(SUPPORTED_CONSENSUS_FIELDS)}"
            )
        self._llm = llm

    @property
    def fields(self) -> tuple[str, ...]:
        return self._fields

    async def check(self, document_text: str, document: QuoteDocument) -> ConsensusReport:
        """Read the three fields again and report agreement per line.

        Makes no call on a document with no lines: there is nothing to check, and
        paying to be told so is exactly the spend this tier of the design exists
        to avoid.
        """
        if not document.lines:
            return ConsensusReport.not_run(0, self._fields)

        schema = consensus_schema(self._fields)
        result = await self._llm.structured(
            system=CONSENSUS_SYSTEM_PROMPT,
            user=build_consensus_prompt(document_text, self._fields),
            schema=schema,
            purpose="consensus",
        )
        second = cast("Any", result.value)
        second_lines: Sequence[Any] = list(getattr(second, "lines", ()) or ())
        pairing = _pair_lines(document.lines, second_lines)

        outcomes: list[Mapping[str, ConsensusOutcome]] = []
        sources: list[Mapping[str, str]] = []
        for index, line in enumerate(document.lines):
            counterpart = pairing.get(index)
            outcomes.append(self._compare(line, counterpart))
            sources.append(self._sources(counterpart))
        return ConsensusReport(
            lines=tuple(outcomes),
            sources=tuple(sources),
            fields=self._fields,
            call=result.call,
        )

    def _compare(self, line: ExtractedLine, other: Any) -> Mapping[str, ConsensusOutcome]:
        outcome: dict[str, ConsensusOutcome] = {}
        for name in self._fields:
            primary = getattr(line, name, None)
            if primary is None:
                # Outstanding in the primary reading: nothing to agree or disagree
                # with. Absent from the map by design — see ConsensusReport.lines.
                continue
            if other is None:
                outcome[name] = ConsensusOutcome.UNAVAILABLE
                continue
            second = _as_decimal(getattr(other, name, None))
            if second is None:
                outcome[name] = ConsensusOutcome.UNAVAILABLE
                continue
            outcome[name] = (
                ConsensusOutcome.AGREED
                if second == _as_decimal(primary)
                else ConsensusOutcome.DISAGREED
            )
        return outcome

    def _sources(self, other: Any) -> Mapping[str, str]:
        if other is None:
            return {}
        quoted: dict[str, str] = {}
        for name in self._fields:
            value = getattr(other, f"{name}_source", None)
            if isinstance(value, str) and value.strip():
                quoted[name] = value
        return quoted


def _as_decimal(value: object) -> Decimal | None:
    """Exact numeric value, or ``None`` when the value is not a number.

    Via ``str`` so a JSON float never brings its binary representation error into
    an equality comparison: ``Decimal(0.1) != Decimal("0.1")``, and a consensus
    that disagreed on that would clamp a correct price to 0.40.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    try:
        return Decimal(str(value).strip().replace(",", ""))
    except (InvalidOperation, ValueError):
        return None


def _pair_lines(primary: Sequence[ExtractedLine], second: Sequence[Any]) -> dict[int, Any]:
    """Line up the two readings.

    Position first — both readings are asked for the document's lines in the
    document's order, and on an equal count that is the alignment. Otherwise
    product text, folded through :func:`~titrate.domain.normalise.normalise_inn`
    so the same string spelled two ways still lines up, one-to-one and first
    match wins. A primary line with no counterpart is left unpaired, which reads
    as ``UNAVAILABLE`` rather than as a disagreement: a second call that returned
    four lines for a five-line quotation has told us nothing about the fifth.
    """
    if len(primary) == len(second):
        return dict(enumerate(second))

    remaining = list(enumerate(second))
    paired: dict[int, Any] = {}
    for index, line in enumerate(primary):
        key = _fold(line.product_text)
        if not key:
            continue
        for position, candidate in remaining:
            if _fold(getattr(candidate, "product_text", None)) == key:
                paired[index] = candidate
                remaining = [item for item in remaining if item[0] != position]
                break
    return paired


def _fold(text: str | None) -> str:
    base, salt = normalise_inn(text)
    folded = " ".join(part for part in (base, salt) if part)
    return folded or (text or "").strip().casefold()

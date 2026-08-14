"""``RawExtraction`` — the shape the model is constrained to emit.

This mirrors :class:`~titrate.domain.schemas.QuoteDocument` (seam I3) but is
deliberately **not** it. Three differences, each load-bearing:

*   **Every field carries provenance.** For each value the model returns, it also
    states whether the value was found ``verbatim`` in the document, ``normalised``
    from something the document said, or ``inferred``. Wave 4's confidence scoring
    multiplies by that judgement, so it has to be extracted alongside the value
    rather than reconstructed afterwards — no code downstream can tell "USD"
    read off the page from "USD" assumed because the supplier is American.
*   **Numbers arrive as strings.** ``unit_price`` of ``0.6388`` as a JSON number
    is a float by the time pydantic sees it, and ``Decimal(0.6388)`` bakes in the
    binary representation error before it ever reaches ``numeric(14,4)``.
    The model copies the digits as printed; :mod:`titrate.enrichment.extraction.service`
    turns them into ``Decimal`` exactly once. AGENT_CONTRACT §8.
*   **Enum-valued fields arrive as free text.** ``dosage_form`` and ``incoterm``
    are the supplier's own wording ("Tabs", "C&F"); the mapping onto
    :class:`~titrate.domain.schemas.DosageForm` and
    :class:`~titrate.domain.schemas.Incoterm` is
    :mod:`titrate.domain.normalise`'s job and happens in code, where it is
    testable and identical to how the catalogue was seeded. Asking the model to
    pick an enum member would move that decision somewhere unauditable.

**Schema shape is constrained by the structured-output API**, not by taste.
Free-form mappings (``dict[str, Provenance]``) compile to
``additionalProperties: {...}``, which the JSON-schema subset does not accept —
only ``additionalProperties: false``. Provenance is therefore a *list* of typed
entries whose ``field`` is a closed ``Literal``, which is both accepted and
self-validating: a name outside the set fails at parse time rather than being
silently dropped.

**No field carries a default**, and that too is the API rather than taste. A
field declared ``x: str | None = None`` is omitted from the schema's ``required``
list, and a property absent from ``required`` may appear anywhere in the object
or not at all — so the constrained decoder has to admit every subset of every
ordering. Fourteen such properties on :class:`RawLine`, nested inside an array,
overflow the provider's grammar budget and ``claude-opus-5`` answers with
``400 invalid_request_error: Schema is too complex`` before generating a token.
Dropping the defaults makes every field *required-and-nullable*, which collapses
that to one fixed sequence and compiles — measured against the live API, with
these descriptions kept verbatim, so the fix is about ``required`` and not about
trimming prose. Nothing is lost semantically: absent and ``null`` already both
meant "the document does not state it", which is what the system prompt asks
for. The cost is that the model now emits every key on every line, which is
output tokens; the alternative was a schema no call can use.
``tests/enrichment/test_extraction.py`` pins this offline, so a future field
added with a default fails there rather than on the first call of a paid pass.
"""

from __future__ import annotations

from typing import Final, Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

__all__ = [
    "DOCUMENT_FIELD_NAMES",
    "LINE_FIELD_NAMES",
    "PROVENANCE_VALUES",
    "CharSpan",
    "DocumentField",
    "FieldProvenance",
    "LineField",
    "Provenance",
    "ProvenanceField",
    "RawExtraction",
    "RawLine",
]

#: How a value came to be. The ordering is the confidence ordering: a value read
#: off the page is worth more than one rewritten, which is worth more than one
#: the model reasoned its way to. Wave 4 (spec §7.3) scores against exactly this.
Provenance = Literal["verbatim", "normalised", "inferred"]

#: Document-level fields a provenance entry may describe.
DocumentField = Literal["supplier_ref", "quote_ref", "currency"]

#: Line-level fields a provenance entry may describe. Mirrors
#: ``ExtractedLine.extracted_field_names()`` — a test pins the two together.
LineField = Literal[
    "product_text",
    "inn",
    "strength_value",
    "strength_unit",
    "dosage_form",
    "pack_size",
    "quantity",
    "unit_price",
    "currency",
    "incoterm",
    "lead_time_days",
    "shelf_life_months",
]

#: One literal covering both, so a single ``FieldProvenance`` type serves the
#: document and its lines and the model never has to learn two shapes.
ProvenanceField = Literal[DocumentField, LineField]

PROVENANCE_VALUES: Final[tuple[str, ...]] = get_args(Provenance)
DOCUMENT_FIELD_NAMES: Final[frozenset[str]] = frozenset(get_args(DocumentField))
LINE_FIELD_NAMES: Final[frozenset[str]] = frozenset(get_args(LineField))


class CharSpan(BaseModel):
    """Half-open ``[start, end)`` character offsets into the source text."""

    # Deliberately one line: pydantic copies a class docstring into the JSON
    # schema's ``description``, and the schema is sent on every single request.
    # Prose that explains the design to a reader belongs in the module docstring,
    # which is not sent anywhere. See that docstring for how spans are verified.

    model_config = ConfigDict(extra="forbid")

    start: int = Field(description="0-based index of the first character of the value.")
    end: int = Field(description="Index one past the last character of the value.")


class FieldProvenance(BaseModel):
    """Where one field's value came from."""

    model_config = ConfigDict(extra="forbid")

    field: ProvenanceField = Field(description="The field this entry describes.")
    provenance: Provenance = Field(
        description=(
            "verbatim: the value appears in the document exactly as reported. "
            "normalised: the document says this, written differently (thousands "
            "separators removed, an abbreviation expanded, a unit rewritten). "
            "inferred: the document does not state this value anywhere."
        )
    )
    span: CharSpan | None = Field(
        description=(
            "Character offsets of the value in the document, if and only if you "
            "are certain of them. Leave null otherwise — a guessed span is worse "
            "than none."
        ),
    )


class RawLine(BaseModel):
    """One quoted line item. Leave a field null when the document does not state it."""

    model_config = ConfigDict(extra="forbid")

    line_no: int | None = Field(
        description="The line's number as printed on the document, if it is numbered.",
    )
    product_text: str | None = Field(
        description="The product description exactly as written, including any misspelling.",
    )
    inn: str | None = Field(
        description=(
            "The active ingredient name, if the document states one. Do not "
            "translate a brand name into its ingredient — that is a lookup this "
            "system performs later against a catalogue."
        ),
    )
    strength_value: str | None = Field(
        description="The strength's numeric part, digits as printed, e.g. '500' or '0.5'.",
    )
    strength_unit: str | None = Field(
        description="The strength's unit as printed, e.g. 'mg', 'mg/5ml', '%', 'IU'.",
    )
    dosage_form: str | None = Field(
        description="The dosage form in the document's own words, e.g. 'Tabs', 'inj', 'cream'.",
    )
    pack_size: str | None = Field(
        description=(
            "Units per pack as printed, e.g. '30', '10 x 10', '100s'. Copy the "
            "text; do not multiply it out."
        ),
    )
    quantity: int | None = Field(
        description="The quantity ordered or offered, as an integer without separators.",
    )
    unit_price: str | None = Field(
        description="The price per unit, digits as printed, e.g. '0.6388'. No currency symbol.",
    )
    currency: str | None = Field(
        description="ISO-4217 code for this line's price, if the line or its column states one.",
    )
    incoterm: str | None = Field(
        description="The delivery term as printed, e.g. 'FOB', 'C&F', 'cost and freight'.",
    )
    lead_time_days: int | None = Field(
        description="Lead time in days. Convert weeks or months only if the document is explicit.",
    )
    shelf_life_months: int | None = Field(
        description="Remaining shelf life in months, or the stated shelf life if that is all there is.",  # noqa: E501
    )
    provenance: list[FieldProvenance] = Field(
        description=(
            "One entry for every field above that you filled in, and no entry for "
            "a field you left null."
        ),
    )


class RawExtraction(BaseModel):
    """A supplier quotation, structured. Leave a field null when the document does not state it."""

    model_config = ConfigDict(extra="forbid")

    supplier_ref: str | None = Field(
        description="The supplier's own name or reference for itself, if the document states it.",
    )
    quote_ref: str | None = Field(description="The quotation reference/number, e.g. 'CPP-26-9791'.")
    currency: str | None = Field(
        description="Document-level ISO-4217 currency code, if one is stated for the whole quote.",
    )
    provenance: list[FieldProvenance] = Field(
        description=(
            "Provenance for the three document-level fields above, one entry each "
            "for those you filled in."
        ),
    )
    lines: list[RawLine] = Field(
        description="One entry per quoted line item, in the order they appear.",
    )

"""Extraction: the prompts, the mapping, the one repair, and the pipeline.

Four kinds of test live here, and they are deliberately different in kind:

* **Prompt tests** assert on the prompts as *artefacts* — they are hashed, so an
  unstable rendering strands a fixture that cost real money to record.
* **Mapping tests** hand-build a ``RawExtraction`` and assert what code does with
  it. No model, no fixtures: this is where the normalisers and the drop-a-bad-
  field behaviour are pinned.
* **Service tests** drive :class:`ExtractionService` through a fake client that
  *raises* on a call it was not given a response for, so "makes no third call" is
  proven by construction rather than by counting afterwards.
* **Replay tests** run the committed fixtures back through the real client, so
  what is asserted is what the model actually returned for the real corpus.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.decision.agent_types import EscalationReason
from titrate.domain.enums import PersonaName, QuoteStatus, SourceType
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import QuoteLine, Supplier
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm, QuoteDocument
from titrate.enrichment.extraction.prompts import (
    REPAIR_SYSTEM_PROMPT,
    SYSTEM_PROMPT,
    build_extraction_prompt,
    build_repair_prompt,
    render_invalid_output,
)
from titrate.enrichment.extraction.schema import (
    DOCUMENT_FIELD_NAMES,
    LINE_FIELD_NAMES,
    CharSpan,
    FieldProvenance,
    RawExtraction,
    RawLine,
)
from titrate.enrichment.extraction.service import (
    ExtractionOutcome,
    ExtractionService,
    map_extraction,
)
from titrate.enrichment.extraction.validation import IssueCode, ValidationIssue
from titrate.enrichment.ingestion.service import ingest
from titrate.enrichment.ingestion.types import RawDocument
from titrate.enrichment.pipeline import (
    EXTRACTION_FAILED_COLUMN,
    EXTRACTION_FAILED_REASON,
    SupplierNotIdentified,
    ingest_and_extract,
    resolve_supplier_id,
)
from titrate.infra.clock import Clock
from titrate.infra.llm.base import Effort, ModelCall, Purpose, StructuredResult, TextResult
from titrate.infra.llm.factory import build_llm_client

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS = REPO_ROOT / "fixtures" / "quotes"
MANIFEST = json.loads((CORPUS / "manifest.json").read_text(encoding="utf-8"))
TRAIN = [quote for quote in MANIFEST["quotes"] if quote["split"] == "train"]

#: Five documents chosen to span the corpus's axes rather than to be easy: both
#: source types, all three layouts, a one-line quote and a six-line quote, and a
#: quote carrying a planted anomaly. Chosen by *shape*, from the manifest, so the
#: set cannot quietly become five copies of the same document.
REPRESENTATIVE_IDS = ("pdf-tabular-max", "pdf-prose", "email-mixed", "email-min", "anomalous")


def _representative() -> dict[str, dict[str, Any]]:
    by_shape: dict[str, dict[str, Any]] = {}
    ordered = sorted(TRAIN, key=lambda quote: quote["path"])

    def pick(name: str, predicate: Any) -> None:
        for quote in ordered:
            if quote["path"] in {chosen["path"] for chosen in by_shape.values()}:
                continue
            if predicate(quote):
                by_shape[name] = quote
                return

    pick(
        "pdf-tabular-max",
        lambda q: (
            q["source_type"] == "pdf"
            and q["layout"] == "tabular"
            and len(q["ground_truth"]["lines"]) >= 5
        ),
    )
    pick("pdf-prose", lambda q: q["source_type"] == "pdf" and q["layout"] == "prose")
    pick("email-mixed", lambda q: q["source_type"] == "email" and q["layout"] == "mixed")
    pick(
        "email-min", lambda q: q["source_type"] == "email" and len(q["ground_truth"]["lines"]) == 1
    )
    pick("anomalous", lambda q: bool(q["planted_anomalies"]))
    return by_shape


REPRESENTATIVE = _representative()


# ------------------------------------------------------------------ test doubles


def make_call(purpose: Purpose, *, cost: str = "0.0100") -> ModelCall:
    return ModelCall(
        prompt_tokens=1000,
        completion_tokens=500,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal(cost),
        latency_ms=1234,
        model_id="claude-opus-5",
        purpose=purpose,
    )


class ScriptedLLM:
    """Returns the given values in order, and refuses to be called again.

    The refusal is the point. "Never attempt more than one repair" is asserted by
    giving the service two responses and letting a third call raise, which no
    later refactor can satisfy by accident.
    """

    def __init__(self, *values: RawExtraction) -> None:
        self._values = list(values)
        self.purposes: list[Purpose] = []
        self.systems: list[str] = []
        self.users: list[str] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        assert schema is RawExtraction
        if not self._values:
            raise AssertionError(
                f"the service made an unexpected extra model call (purpose={purpose!r}); "
                f"it had already made {len(self.purposes)}"
            )
        self.purposes.append(purpose)
        self.systems.append(system)
        self.users.append(user)
        return StructuredResult(value=self._values.pop(0), call=make_call(purpose))

    async def text(
        self, *, system: str, user: str, effort: Effort = "low", purpose: Purpose
    ) -> TextResult:  # pragma: no cover - extraction never calls text()
        raise AssertionError("extraction must not use the text completion API")

    @property
    def call_count(self) -> int:
        return len(self.purposes)


def raw_document(
    text: str = "QUOTATION\n1 Amoxicillin 500 mg tablet 100 1,000 USD 0.25\n",
    *,
    headers: Mapping[str, str] | None = None,
) -> RawDocument:
    from datetime import UTC, datetime

    return RawDocument(
        source_type=SourceType.EMAIL,
        source_uri="test://quote",
        text=text,
        page_count=None,
        extracted_at=datetime(2026, 3, 2, 9, 0, tzinfo=UTC),
        headers=headers or {},
    )


def field_provenance(
    field: str, provenance: str = "verbatim", *, span: CharSpan | None = None
) -> FieldProvenance:
    """A provenance entry with every field supplied — ``span`` no longer defaults.

    Nothing on the extraction schema carries a default: an optional property is
    left out of the JSON schema's ``required`` list, and enough of those overflow
    the structured-output grammar budget (see the module docstring of
    ``enrichment/extraction/schema.py``). The absence rule the schema encodes is
    "null means not stated", so these builders spell the nulls out rather than
    letting pydantic fill them in.
    """
    return FieldProvenance(field=field, provenance=provenance, span=span)  # type: ignore[arg-type]


def raw_line(**fields: Any) -> RawLine:
    """A ``RawLine`` from partial kwargs, every unnamed field explicitly ``None``."""
    provenance = fields.pop("provenance", None)
    if provenance is None:
        provenance = [
            field_provenance(name)
            for name in fields
            if name in LINE_FIELD_NAMES and fields[name] is not None
        ]
    nulls = {name: None for name in RawLine.model_fields if name != "provenance"}
    return RawLine(**{**nulls, **fields}, provenance=provenance)


def raw_extraction(**fields: Any) -> RawExtraction:
    """A ``RawExtraction`` from partial kwargs, every unnamed field explicitly null."""
    defaults: dict[str, Any] = {
        "supplier_ref": None,
        "quote_ref": None,
        "currency": None,
        "provenance": [],
        "lines": [],
    }
    return RawExtraction(**{**defaults, **fields})


def valid_extraction() -> RawExtraction:
    return raw_extraction(
        quote_ref="Q-1",
        currency="USD",
        provenance=[field_provenance("quote_ref")],
        lines=[raw_line(line_no=1, product_text="Amoxicillin", unit_price="0.2500")],
    )


def invalid_extraction() -> RawExtraction:
    """A price with no currency anywhere — the coherence failure that triggers repair."""
    return raw_extraction(
        lines=[raw_line(line_no=1, product_text="Amoxicillin", unit_price="0.2500")]
    )


# ----------------------------------------------------------------- the prompts


class TestTheSystemPrompt:
    def test_it_forbids_inventing_a_value_and_says_why(self) -> None:
        lowered = SYSTEM_PROMPT.lower()
        assert "only what the document literally says" in lowered
        assert "the field is null" in lowered
        # The reason is stated, not just the rule: a plausible value is
        # indistinguishable from a real one downstream.
        assert "indistinguishable from a real one" in lowered

    def test_it_names_all_three_provenance_values_and_defines_each(self) -> None:
        for value in ("verbatim", "normalised", "inferred"):
            assert f"- {value} -" in SYSTEM_PROMPT

    def test_it_asks_for_provenance_on_every_field_that_is_filled_in(self) -> None:
        assert "For every field you fill in, add a provenance entry" in SYSTEM_PROMPT

    def test_it_does_not_ask_the_model_to_double_check_itself(self) -> None:
        # Self-verification scaffolding costs output tokens at opus rates and the
        # check that decides anything is validate_extraction, which is free.
        lowered = SYSTEM_PROMPT.lower()
        for phrase in ("double-check", "double check", "verify your", "re-read"):
            assert phrase not in lowered

    def test_the_repair_prompt_forbids_inventing_a_value_to_satisfy_a_check(self) -> None:
        assert "Do not resolve a problem by inventing the missing value" in REPAIR_SYSTEM_PROMPT

    def test_the_two_prompts_differ(self) -> None:
        # Same prompt, same hash, same fixture: a repair would replay the first
        # attempt's answer and validation would fail identically forever.
        assert str(SYSTEM_PROMPT) != str(REPAIR_SYSTEM_PROMPT)


class TestPromptsAreDeterministic:
    def test_the_same_document_builds_the_same_prompt(self) -> None:
        first = build_extraction_prompt("body", source_type="pdf", page_count=2)
        second = build_extraction_prompt("body", source_type="pdf", page_count=2)
        assert first == second

    def test_header_order_does_not_depend_on_the_parser(self) -> None:
        forwards = build_extraction_prompt(
            "body", headers={"from": "a@b.example", "subject": "Quote", "date": "Mon"}
        )
        backwards = build_extraction_prompt(
            "body", headers={"date": "Mon", "subject": "Quote", "from": "a@b.example"}
        )
        assert forwards == backwards

    def test_unknown_headers_are_left_out(self) -> None:
        prompt = build_extraction_prompt("body", headers={"x-mailer": "Outlook"})
        assert "Outlook" not in prompt

    def test_the_document_text_is_carried_verbatim(self) -> None:
        text = "1  MEFL/HYD 250 mg tablet   100   500,000   USD 0.6129"
        assert text in build_extraction_prompt(text)

    def test_the_rejected_extraction_serialises_stably(self) -> None:
        extraction = valid_extraction()
        assert render_invalid_output(extraction) == render_invalid_output(
            RawExtraction.model_validate(json.loads(extraction.model_dump_json()))
        )

    def test_the_repair_prompt_carries_the_document_the_output_and_every_issue(self) -> None:
        issues = [
            ValidationIssue(
                code=IssueCode.PRICE_WITHOUT_CURRENCY, message="no currency", line_index=0
            ),
            ValidationIssue(
                code=IssueCode.DUPLICATE_LINE_NO, message="line_no 1 twice", line_index=1
            ),
        ]
        prompt = build_repair_prompt("the document text", invalid_extraction(), issues)
        assert "the document text" in prompt
        assert '"unit_price": "0.2500"' in prompt
        for issue in issues:
            assert issue.describe() in prompt


class TestTheOutputSchema:
    def test_line_fields_match_seam_i3(self) -> None:
        # A field added to ExtractedLine that the model is never asked for is a
        # field that is null on every quote forever.
        assert ExtractedLine.extracted_field_names() == LINE_FIELD_NAMES

    def test_document_fields_match_seam_i3(self) -> None:
        assert set(QuoteDocument.model_fields) >= DOCUMENT_FIELD_NAMES

    def test_the_json_schema_is_within_the_structured_output_subset(self) -> None:
        # Free-form mappings compile to `additionalProperties: {...}`, which the
        # API rejects — and it would reject it at *record* time, after the money
        # for the rest of the corpus had already been spent.
        from anthropic.lib._parse._transform import transform_schema
        from pydantic import TypeAdapter

        schema = transform_schema(TypeAdapter(RawExtraction).json_schema())

        def walk(node: Any, path: str) -> None:
            if isinstance(node, dict):
                if node.get("type") == "object":
                    assert node.get("additionalProperties") is False, path
                for key, value in node.items():
                    walk(value, f"{path}/{key}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{path}/{index}")

        walk(schema, "")

    def test_every_property_is_required_so_the_grammar_stays_inside_the_complexity_budget(
        self,
    ) -> None:
        # This was `xfail(strict=True)` while the fix sat in a file Wave 3's
        # extraction agent did not own. The fix has landed — every field on
        # RawExtraction, RawLine and FieldProvenance is required-and-nullable —
        # so the marker is gone and this is now a plain regression pin.
        #
        # `claude-opus-5` answers a schema it cannot compile with
        #     400 invalid_request_error: Schema is too complex.
        # (measured, request id req_011Ce2Vgyr5ZqsAKDqupvfis), and it answers it
        # on the *first* call of a recording pass — after the account is funded
        # and before a single fixture exists.
        #
        # The cost driver is optionality, not size. A property absent from
        # `required` may appear anywhere or not at all, so the constrained
        # decoder must admit every subset of every ordering; 14 optional
        # properties on RawLine, nested inside an array, is what overflows the
        # budget. Making each field required-and-nullable collapses that to one
        # fixed sequence and the identical schema compiles — verified against
        # the live API with the field descriptions kept verbatim, so this is
        # about `required` and not about trimming prose.
        #
        # Nothing is lost semantically: every field is already `| None`, and
        # "absent" and "null" both mean "the document does not state it".
        from anthropic.lib._parse._transform import transform_schema
        from pydantic import TypeAdapter

        schema = transform_schema(TypeAdapter(RawExtraction).json_schema())

        def walk(node: Any, path: str) -> None:
            if isinstance(node, dict):
                if node.get("type") == "object" and "properties" in node:
                    optional = set(node["properties"]) - set(node.get("required", ()))
                    assert not optional, (
                        f"{path or '/'} leaves {sorted(optional)} out of `required`; "
                        "the structured-output grammar must admit every subset of "
                        "them and the API rejects the schema as too complex"
                    )
                for key, value in node.items():
                    walk(value, f"{path}/{key}")
            elif isinstance(node, list):
                for index, value in enumerate(node):
                    walk(value, f"{path}/{index}")

        walk(schema, "")

    def test_prices_and_strengths_are_strings(self) -> None:
        # A JSON number arrives as a float and Decimal(float) bakes in the
        # binary representation error before it reaches numeric(14,4).
        for name in ("unit_price", "strength_value"):
            assert "str" in str(RawLine.model_fields[name].annotation)


# ----------------------------------------------------------------- the mapping


class TestMappingAppliesTheDomainNormalisers:
    def test_dosage_form_goes_through_normalise_dosage_form(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", dosage_form="Tabs")]),
            document_text="",
        )
        assert doc.lines[0].dosage_form is DosageForm.TABLET
        assert issues == []

    def test_unreadable_dosage_form_text_becomes_unknown_not_none(self) -> None:
        # None means the document said nothing; UNKNOWN means it said something
        # we could not classify. Seam I3 keeps them apart on purpose.
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", dosage_form="vial")]),
            document_text="",
        )
        assert doc.lines[0].dosage_form is DosageForm.UNKNOWN

    def test_absent_dosage_form_stays_none(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x")]), document_text=""
        )
        assert doc.lines[0].dosage_form is None

    def test_incoterm_goes_through_parse_incoterm(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", incoterm="C&F Mombasa")]),
            document_text="",
        )
        assert doc.lines[0].incoterm is Incoterm.CFR

    def test_pack_size_goes_through_normalise_pack_size(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", pack_size="10 x 10")]),
            document_text="",
        )
        assert doc.lines[0].pack_size == 100

    def test_strength_is_canonicalised_the_way_the_catalogue_was_seeded(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(
                lines=[raw_line(product_text="x", strength_value="500", strength_unit="MG")]
            ),
            document_text="",
        )
        assert (doc.lines[0].strength_value, doc.lines[0].strength_unit) == (Decimal("500"), "mg")

    def test_a_strength_the_normaliser_refuses_keeps_the_models_own_split(self) -> None:
        # parse_strength returns None for anything ambiguous — here the scale
        # word, since "1 million IU" read as 1 IU is a 10^6 error. Discarding the
        # value would turn a stated strength into a field the agent chases for.
        doc, issues, _ = map_extraction(
            raw_extraction(
                lines=[raw_line(product_text="x", strength_value="1", strength_unit="million IU")]
            ),
            document_text="",
        )
        assert doc.lines[0].strength_value == Decimal("1")
        assert doc.lines[0].strength_unit == "million IU"
        assert issues == []

    def test_a_strength_value_that_is_not_a_number_is_dropped_and_reported(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(
                lines=[raw_line(product_text="x", strength_value="20/120", strength_unit="mg")]
            ),
            document_text="",
        )
        assert doc.lines[0].strength_value is None
        assert [issue.field for issue in issues] == ["strength_value"]

    def test_a_price_survives_as_an_exact_decimal(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(currency="USD", lines=[raw_line(product_text="x", unit_price="0.6388")]),
            document_text="",
        )
        assert doc.lines[0].unit_price == Decimal("0.6388")
        assert str(doc.lines[0].unit_price) == "0.6388"


class TestMappingDropsWhatItCannotUse:
    def test_a_negative_price_is_dropped_and_reported_and_the_line_survives(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(
                currency="USD",
                lines=[raw_line(product_text="Amoxicillin", unit_price="-1.00", quantity=1000)],
            ),
            document_text="",
        )
        assert doc.lines[0].unit_price is None
        assert doc.lines[0].quantity == 1000
        assert [issue.code for issue in issues] == [IssueCode.UNPARSEABLE_VALUE]
        assert issues[0].field == "unit_price"

    def test_a_currency_that_is_not_iso_4217_is_dropped(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", currency="PCS")]),
            document_text="",
        )
        assert doc.lines[0].currency is None
        assert [issue.field for issue in issues] == ["currency"]

    def test_two_bad_fields_on_one_line_are_both_reported(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(
                lines=[raw_line(product_text="x", currency="EURO", quantity=0, unit_price="1.0")]
            ),
            document_text="",
        )
        assert {issue.field for issue in issues} == {"currency", "quantity"}
        assert doc.lines[0].unit_price == Decimal("1.0000")

    @pytest.mark.parametrize(
        "hostile",
        [
            {"quantity": 0},
            {"pack_size": "0"},
            {"lead_time_days": -5},
            {"shelf_life_months": 0},
            {"unit_price": "not a number"},
            {"unit_price": ""},
            {"strength_value": "-1", "strength_unit": "mg"},
            {"currency": "US$"},
            {"product_text": "   "},
            {"incoterm": "DAT"},
            {"dosage_form": "🙂"},
        ],
        ids=lambda case: ",".join(case),
    )
    def test_the_mapper_never_raises_whatever_the_model_returns(
        self, hostile: dict[str, Any]
    ) -> None:
        # Anything that escapes here aborts the whole pipeline run, taking the
        # repair attempt with it. A value the schema refuses must come back as an
        # issue, which the repair can act on.
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(**{"product_text": "x", **hostile})]), document_text=""
        )
        assert len(doc.lines) == 1

    def test_a_bad_document_level_currency_is_dropped(self) -> None:
        doc, issues, _ = map_extraction(
            raw_extraction(currency="US", lines=[raw_line(product_text="x")]), document_text=""
        )
        assert doc.currency is None
        assert [issue.code for issue in issues] == [IssueCode.UNPARSEABLE_VALUE]


class TestProvenanceSurvivesTheMapping:
    def test_provenance_is_kept_for_every_field_that_has_a_value(self) -> None:
        _, _, provenance = map_extraction(
            raw_extraction(
                quote_ref="Q-1",
                provenance=[field_provenance(field="quote_ref", provenance="verbatim")],
                lines=[
                    raw_line(
                        product_text="x",
                        quantity=10,
                        provenance=[
                            field_provenance(field="product_text", provenance="verbatim"),
                            field_provenance(field="quantity", provenance="normalised"),
                        ],
                    )
                ],
            ),
            document_text="",
        )
        assert provenance.document == {"quote_ref": "verbatim"}
        assert provenance.lines[0] == {"product_text": "verbatim", "quantity": "normalised"}
        assert provenance.gaps == ()

    def test_provenance_for_a_field_the_model_left_null_is_discarded(self) -> None:
        # There is no value for it to describe, and carrying it would let a
        # confidence score be computed for a field that does not exist.
        _, _, provenance = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="x",
                        provenance=[
                            field_provenance(field="product_text", provenance="verbatim"),
                            field_provenance(field="unit_price", provenance="inferred"),
                        ],
                    )
                ]
            ),
            document_text="",
        )
        assert provenance.lines[0] == {"product_text": "verbatim"}

    def test_provenance_for_a_dropped_value_is_discarded_too(self) -> None:
        _, _, provenance = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="x",
                        currency="PCS",
                        provenance=[
                            field_provenance(field="product_text", provenance="verbatim"),
                            field_provenance(field="currency", provenance="verbatim"),
                        ],
                    )
                ]
            ),
            document_text="",
        )
        assert "currency" not in provenance.lines[0]

    def test_a_field_with_a_value_and_no_provenance_is_reported_as_a_gap(self) -> None:
        # Not defaulted to "verbatim": every Wave 4 confidence number is computed
        # from these labels, so an invented one makes the whole scale a lie.
        _, _, provenance = map_extraction(
            raw_extraction(lines=[raw_line(product_text="x", provenance=[])]), document_text=""
        )
        assert provenance.gaps == ((0, "product_text"),)
        assert provenance.lines[0] == {}

    def test_a_repeated_field_takes_the_first_entry(self) -> None:
        _, _, provenance = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="x",
                        provenance=[
                            field_provenance(field="product_text", provenance="verbatim"),
                            field_provenance(field="product_text", provenance="inferred"),
                        ],
                    )
                ]
            ),
            document_text="",
        )
        assert provenance.lines[0]["product_text"] == "verbatim"

    def test_a_line_field_reported_at_document_level_is_ignored(self) -> None:
        _, _, provenance = map_extraction(
            raw_extraction(
                quote_ref="Q-1",
                provenance=[field_provenance(field="quantity", provenance="verbatim")],
                lines=[raw_line(product_text="x")],
            ),
            document_text="",
        )
        assert "quantity" not in provenance.document


class TestSpansAreVerifiedNotTrusted:
    TEXT = "Line 1: Amoxicillin 500 mg, 1000 units at USD 0.25"

    def test_a_correct_span_is_kept(self) -> None:
        start = self.TEXT.index("Amoxicillin")
        doc, _, _ = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="Amoxicillin",
                        provenance=[
                            field_provenance(
                                field="product_text",
                                provenance="verbatim",
                                span=CharSpan(start=start, end=start + len("Amoxicillin")),
                            )
                        ],
                    )
                ]
            ),
            document_text=self.TEXT,
        )
        assert doc.lines[0].source_spans == {"product_text": (start, start + 11)}

    def test_a_span_pointing_at_the_wrong_text_is_dropped(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="Amoxicillin",
                        provenance=[
                            field_provenance(
                                field="product_text",
                                provenance="verbatim",
                                span=CharSpan(start=0, end=6),
                            )
                        ],
                    )
                ]
            ),
            document_text=self.TEXT,
        )
        assert doc.lines[0].source_spans == {}

    def test_a_span_running_past_the_end_of_the_document_is_dropped(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(
                lines=[
                    raw_line(
                        product_text="Amoxicillin",
                        provenance=[
                            field_provenance(
                                field="product_text",
                                provenance="verbatim",
                                span=CharSpan(start=0, end=10_000),
                            )
                        ],
                    )
                ]
            ),
            document_text=self.TEXT,
        )
        assert doc.lines[0].source_spans == {}

    def test_no_span_claimed_means_no_span_stored(self) -> None:
        doc, _, _ = map_extraction(
            raw_extraction(lines=[raw_line(product_text="Amoxicillin")]), document_text=self.TEXT
        )
        assert doc.lines[0].source_spans == {}


# ----------------------------------------------------------------- the service


class TestAValidExtraction:
    async def test_it_makes_one_call_and_no_repair(self) -> None:
        llm = ScriptedLLM(valid_extraction())
        outcome = await ExtractionService(llm).extract(raw_document())
        assert llm.call_count == 1
        assert llm.purposes == ["extraction"]
        assert outcome.repaired is False
        assert outcome.repair_call is None
        assert outcome.failed_after_repair is False
        assert outcome.issues == ()

    async def test_it_returns_the_document_and_its_provenance(self) -> None:
        outcome = await ExtractionService(ScriptedLLM(valid_extraction())).extract(raw_document())
        assert outcome.document.quote_ref == "Q-1"
        assert outcome.document_provenance == {"quote_ref": "verbatim"}
        assert outcome.line_provenance[0]["product_text"] == "verbatim"

    async def test_it_carries_the_model_call(self) -> None:
        outcome = await ExtractionService(ScriptedLLM(valid_extraction())).extract(raw_document())
        assert outcome.call.purpose == "extraction"
        assert outcome.calls == (outcome.call,)
        assert outcome.cost_usd == Decimal("0.0100")

    async def test_it_asks_with_the_extraction_purpose_and_prompt(self) -> None:
        llm = ScriptedLLM(valid_extraction())
        await ExtractionService(llm).extract(raw_document(text="the body"))
        assert llm.systems == [SYSTEM_PROMPT]
        assert "the body" in llm.users[0]


class TestOneRepair:
    async def test_an_invalid_extraction_triggers_exactly_one_repair_and_succeeds(self) -> None:
        llm = ScriptedLLM(invalid_extraction(), valid_extraction())
        outcome = await ExtractionService(llm).extract(raw_document())
        assert llm.call_count == 2
        assert outcome.repaired is True
        assert outcome.failed_after_repair is False
        assert outcome.issues == ()

    async def test_the_repair_call_is_traced_with_the_extraction_repair_purpose(self) -> None:
        llm = ScriptedLLM(invalid_extraction(), valid_extraction())
        outcome = await ExtractionService(llm).extract(raw_document())
        assert llm.purposes == ["extraction", "extraction_repair"]
        assert outcome.repair_call is not None
        assert outcome.repair_call.purpose == "extraction_repair"
        assert [call.purpose for call in outcome.calls] == ["extraction", "extraction_repair"]

    async def test_the_repair_is_asked_with_the_repair_prompt(self) -> None:
        llm = ScriptedLLM(invalid_extraction(), valid_extraction())
        await ExtractionService(llm).extract(raw_document())
        assert llm.systems == [SYSTEM_PROMPT, REPAIR_SYSTEM_PROMPT]

    async def test_the_repair_is_told_the_document_the_output_and_the_issues(self) -> None:
        llm = ScriptedLLM(invalid_extraction(), valid_extraction())
        await ExtractionService(llm).extract(raw_document(text="the original body"))
        repair_prompt = llm.users[1]
        assert "the original body" in repair_prompt
        assert '"unit_price": "0.2500"' in repair_prompt
        assert IssueCode.PRICE_WITHOUT_CURRENCY.value not in repair_prompt  # codes are not prose
        assert "no currency is stated" in repair_prompt

    async def test_the_repaired_document_is_the_one_returned(self) -> None:
        outcome = await ExtractionService(
            ScriptedLLM(invalid_extraction(), valid_extraction())
        ).extract(raw_document())
        assert outcome.document.currency == "USD"

    async def test_what_was_wrong_the_first_time_is_kept_after_a_successful_repair(self) -> None:
        outcome = await ExtractionService(
            ScriptedLLM(invalid_extraction(), valid_extraction())
        ).extract(raw_document())
        assert [issue.code for issue in outcome.first_attempt_issues] == [
            IssueCode.PRICE_WITHOUT_CURRENCY
        ]

    async def test_the_cost_of_both_attempts_is_reported(self) -> None:
        outcome = await ExtractionService(
            ScriptedLLM(invalid_extraction(), valid_extraction())
        ).extract(raw_document())
        assert outcome.cost_usd == Decimal("0.0200")


class TestFailingTwice:
    async def test_it_sets_the_flag_and_makes_no_third_call(self) -> None:
        # ScriptedLLM raises on a call it has no answer for, so a third attempt
        # fails this test rather than being counted after the fact.
        llm = ScriptedLLM(invalid_extraction(), invalid_extraction())
        outcome = await ExtractionService(llm).extract(raw_document())
        assert llm.call_count == 2
        assert outcome.failed_after_repair is True

    async def test_it_reports_why_the_repair_was_not_good_enough(self) -> None:
        outcome = await ExtractionService(
            ScriptedLLM(invalid_extraction(), invalid_extraction())
        ).extract(raw_document())
        assert [issue.code for issue in outcome.issues] == [IssueCode.PRICE_WITHOUT_CURRENCY]
        assert [issue.code for issue in outcome.first_attempt_issues] == [
            IssueCode.PRICE_WITHOUT_CURRENCY
        ]

    async def test_it_keeps_the_repair_rather_than_the_first_attempt(self) -> None:
        better = raw_extraction(
            lines=[raw_line(line_no=1, product_text="Amoxicillin 500mg", unit_price="0.2500")]
        )
        outcome = await ExtractionService(ScriptedLLM(invalid_extraction(), better)).extract(
            raw_document()
        )
        assert outcome.document.lines[0].product_text == "Amoxicillin 500mg"

    async def test_an_empty_extraction_fails_twice_rather_than_looping(self) -> None:
        llm = ScriptedLLM(raw_extraction(), raw_extraction())
        outcome = await ExtractionService(llm).extract(raw_document())
        assert llm.call_count == 2
        assert [issue.code for issue in outcome.issues] == [IssueCode.NO_LINE_ITEMS]

    async def test_the_flag_defaults_to_false_and_is_never_assumed(self) -> None:
        assert (
            ExtractionOutcome(
                document=QuoteDocument(),
                document_provenance={},
                line_provenance=(),
                call=make_call("extraction"),
            ).failed_after_repair
            is False
        )


# ---------------------------------------------------------------- replay tests


@pytest.fixture
def replay_llm(settings: Any) -> Any:
    """The real client stack, pinned to replay by conftest. Cannot open a socket."""
    return build_llm_client(settings)


def corpus_path(quote: Mapping[str, Any]) -> Path:
    return CORPUS / str(quote["path"])


#: Whether the corpus has been recorded. The recording could not be run: the API
#: key authenticates (``models.list`` answers) but its organisation has a zero
#: credit balance, so every inference call is refused with HTTP 400 "Your credit
#: balance is too low to access the Anthropic API" — the same wall the corpus
#: prose-rendering agent hit. These tests are therefore skipped rather than
#: deleted or weakened: they are the acceptance criteria for the recording, and
#: they run for real the moment the fixtures exist, with no edit.
FIXTURES_RECORDED = any((REPO_ROOT / "fixtures" / "llm" / "extraction").glob("*.json"))
NEEDS_FIXTURES = pytest.mark.skipif(
    not FIXTURES_RECORDED,
    reason=(
        "no extraction fixtures are committed; the recording pass could not run "
        "(the API key's organisation has no credit). Record with LLM__MODE=record "
        "over the TRAIN split, then these run unchanged."
    ),
)


@NEEDS_FIXTURES
@pytest.mark.parametrize("shape", REPRESENTATIVE_IDS)
class TestFiveRepresentativeDocuments:
    """Recorded fixtures, replayed. What is asserted here is what the model said."""

    async def test_the_line_count_matches_the_ground_truth(
        self, shape: str, replay_llm: Any
    ) -> None:
        quote = REPRESENTATIVE[shape]
        outcome = await ExtractionService(replay_llm).extract(ingest(corpus_path(quote)))
        assert len(outcome.document.lines) == len(quote["ground_truth"]["lines"])

    async def test_the_expected_fields_are_populated(self, shape: str, replay_llm: Any) -> None:
        quote = REPRESENTATIVE[shape]
        outcome = await ExtractionService(replay_llm).extract(ingest(corpus_path(quote)))
        truth = quote["ground_truth"]
        for index, expected in enumerate(truth["lines"]):
            extracted = outcome.document.lines[index]
            for name in ("quantity", "unit_price", "lead_time_days", "shelf_life_months"):
                # Absence is data in both directions: a field the document
                # states must be extracted, and a field it withholds must stay
                # null rather than being filled in with something plausible.
                assert (getattr(extracted, name) is None) == (expected.get(name) is None), (
                    f"{shape} line {index} field {name}"
                )

    async def test_provenance_is_populated_for_every_non_null_field(
        self, shape: str, replay_llm: Any
    ) -> None:
        outcome = await ExtractionService(replay_llm).extract(
            ingest(corpus_path(REPRESENTATIVE[shape]))
        )
        assert outcome.provenance_gaps == ()
        for index, line in enumerate(outcome.document.lines):
            assert set(outcome.line_provenance[index]) == line.present_fields()

    async def test_extraction_did_not_need_a_repair(self, shape: str, replay_llm: Any) -> None:
        outcome = await ExtractionService(replay_llm).extract(
            ingest(corpus_path(REPRESENTATIVE[shape]))
        )
        assert outcome.issues == ()
        assert outcome.failed_after_repair is False


class TestRecordThenReplay:
    """The recording contract, proven without spending anything.

    The corpus recording could not be run (see ``FIXTURES_RECORDED``), so what is
    checked here is the property the recording depends on: that a call made in
    ``record`` mode is served identically from the fixture afterwards, for the
    repair as well as the first attempt. If this did not hold, a funded recording
    pass would produce fixtures that replay to a different document — and the
    money would already be spent by the time anyone found out.
    """

    def _clients(self, settings: Any, fixtures: Path, inner: Any) -> tuple[Any, Any]:
        from titrate.infra.llm.recording import RecordingLLMClient
        from titrate.infra.llm.replay import ReplayLLMClient

        llm_settings = settings.llm.model_copy(deep=True)
        return (
            RecordingLLMClient(inner, settings=llm_settings, fixtures_dir=fixtures),
            ReplayLLMClient(settings=llm_settings, fixtures_dir=fixtures),
        )

    async def test_a_recorded_extraction_replays_to_the_same_document(
        self, settings: Any, tmp_path: Path
    ) -> None:
        document = raw_document(text="a document worth recording")
        recorder, replayer = self._clients(settings, tmp_path, ScriptedLLM(valid_extraction()))

        recorded = await ExtractionService(recorder).extract(document)
        replayed = await ExtractionService(replayer).extract(document)

        assert replayed.document == recorded.document
        assert replayed.document_provenance == recorded.document_provenance
        assert replayed.line_provenance == recorded.line_provenance
        assert replayed.call == recorded.call

    async def test_the_fixture_lands_under_its_purpose(self, settings: Any, tmp_path: Path) -> None:
        recorder, _ = self._clients(settings, tmp_path, ScriptedLLM(valid_extraction()))
        await ExtractionService(recorder).extract(raw_document())
        assert [path.parent.name for path in tmp_path.rglob("*.json")] == ["extraction"]

    async def test_a_repair_records_a_second_fixture_and_replays_the_same_ladder(
        self, settings: Any, tmp_path: Path
    ) -> None:
        document = raw_document(text="a document that needs repairing")
        inner = ScriptedLLM(invalid_extraction(), valid_extraction())
        recorder, replayer = self._clients(settings, tmp_path, inner)

        recorded = await ExtractionService(recorder).extract(document)
        assert inner.call_count == 2
        assert sorted(path.parent.name for path in tmp_path.rglob("*.json")) == [
            "extraction",
            "extraction_repair",
        ]

        # The scripted client is exhausted: a replay that reached for the model
        # would raise rather than quietly re-record.
        replayed = await ExtractionService(replayer).extract(document)
        assert inner.call_count == 2
        assert replayed.repaired is True
        assert replayed.document == recorded.document
        assert [call.purpose for call in replayed.calls] == ["extraction", "extraction_repair"]


class TestTheRepresentativeSetIsRepresentative:
    def test_it_covers_five_distinct_documents(self) -> None:
        assert len(REPRESENTATIVE) == len(REPRESENTATIVE_IDS)
        assert len({quote["path"] for quote in REPRESENTATIVE.values()}) == len(REPRESENTATIVE_IDS)

    def test_it_covers_both_source_types_and_all_three_layouts(self) -> None:
        quotes = list(REPRESENTATIVE.values())
        assert {quote["source_type"] for quote in quotes} == {"pdf", "email"}
        assert len({quote["layout"] for quote in quotes}) == 3

    def test_it_covers_a_planted_anomaly_and_a_range_of_line_counts(self) -> None:
        quotes = list(REPRESENTATIVE.values())
        assert any(quote["planted_anomalies"] for quote in quotes)
        counts = {len(quote["ground_truth"]["lines"]) for quote in quotes}
        assert min(counts) == 1
        assert max(counts) >= 5

    def test_every_representative_document_is_in_the_train_split(self) -> None:
        # The holdout is used once, in Wave 8, after tuning (plan.md Prompt 15).
        # Reading it here would spend the one honest measurement the project gets.
        assert all(quote["split"] == "train" for quote in REPRESENTATIVE.values())


# ---------------------------------------------------------------- the pipeline


def add_supplier(session: Session, email: str, *, name: str = "Test Pharma") -> Supplier:
    supplier = Supplier(
        name=name,
        email=email,
        country="Kenya",
        is_approved=True,
        persona=PersonaName.COOPERATIVE.value,
        persona_seed=1,
    )
    session.add(supplier)
    session.flush()
    return supplier


def quote_with(source_type: str) -> Mapping[str, Any]:
    return next(quote for quote in TRAIN if quote["source_type"] == source_type)


class TestSupplierResolution:
    def test_the_from_header_identifies_the_supplier(self, db_session: Session) -> None:
        supplier = add_supplier(db_session, "sales@bluenile-pharma.example")
        document = raw_document(headers={"from": "Blue Nile <sales@bluenile-pharma.example>"})
        assert resolve_supplier_id(db_session, document) == supplier.id

    def test_an_address_in_the_body_identifies_the_supplier_of_a_pdf(
        self, db_session: Session
    ) -> None:
        # A PDF has no headers; the sender's address is printed in the letterhead.
        quote = quote_with("pdf")
        document = ingest(corpus_path(quote))
        supplier = add_supplier(db_session, quote["ground_truth"]["supplier_email"])
        assert resolve_supplier_id(db_session, document) == supplier.id

    def test_an_explicit_id_wins_without_any_lookup(self, db_session: Session) -> None:
        given = UUID("00000000-0000-4000-8000-00000000abcd")
        document = raw_document(headers={"from": "someone@nowhere.example"})
        assert resolve_supplier_id(db_session, document, explicit=given) == given

    def test_an_unknown_address_raises_rather_than_creating_a_supplier(
        self, db_session: Session
    ) -> None:
        document = raw_document(headers={"from": "stranger@nowhere.example"})
        with pytest.raises(SupplierNotIdentified) as caught:
            resolve_supplier_id(db_session, document)
        assert "stranger@nowhere.example" in str(caught.value)
        assert db_session.execute(select(Supplier)).scalars().all() == []

    def test_an_unknown_address_is_skipped_in_favour_of_a_known_one(
        self, db_session: Session
    ) -> None:
        supplier = add_supplier(db_session, "sales@known.example")
        document = raw_document(
            text="forwarded by broker@middleman.example\ncontact sales@known.example",
        )
        assert resolve_supplier_id(db_session, document) == supplier.id


class TestThePipeline:
    async def test_it_persists_the_quote_its_lines_and_moves_it_to_extracted(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        supplier = add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(valid_extraction())

        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )

        assert quote.supplier_id == supplier.id
        assert quote.status is QuoteStatus.EXTRACTED
        assert quote.received_at == virtual_clock.now()
        lines = (
            db_session.execute(select(QuoteLine).where(QuoteLine.quote_id == quote.id))
            .scalars()
            .all()
        )
        assert [line.product_text for line in lines] == ["Amoxicillin"]
        assert lines[0].unit_price == Decimal("0.2500")

    async def test_the_raw_text_persisted_is_the_text_that_was_extracted(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        llm = ScriptedLLM(valid_extraction())
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(llm),
        )
        assert quote.raw_text in llm.users[0]

    async def test_it_transitions_exactly_once(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(valid_extraction())),
        )
        events = (
            db_session.execute(select(QuoteEvent).where(QuoteEvent.quote_id == quote.id))
            .scalars()
            .all()
        )
        assert len(events) == 1
        assert events[0].event_type == QuoteEventType.STATE_CHANGE.value
        assert events[0].payload["from"] == QuoteStatus.RECEIVED.value
        assert events[0].payload["to"] == QuoteStatus.EXTRACTED.value

    async def test_a_repaired_extraction_still_reaches_extracted(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(invalid_extraction(), valid_extraction())),
        )
        assert quote.status is QuoteStatus.EXTRACTED
        event = db_session.execute(
            select(QuoteEvent).where(QuoteEvent.quote_id == quote.id)
        ).scalar_one()
        assert event.payload["detail"]["repaired"] is True
        assert len(event.payload["detail"]["calls"]) == 2

    async def test_failing_twice_goes_to_in_review_with_the_extraction_failed_reason(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(invalid_extraction(), invalid_extraction())),
        )
        assert quote.status is QuoteStatus.IN_REVIEW
        event = db_session.execute(
            select(QuoteEvent).where(QuoteEvent.quote_id == quote.id)
        ).scalar_one()
        assert event.payload["reason"] == EXTRACTION_FAILED_REASON
        assert event.payload["detail"][EXTRACTION_FAILED_COLUMN] is True

    async def test_the_hard_failure_flag_is_written_wherever_it_can_be(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        # spec §4.3 rule 2 reads a boolean column on `quote`. Until the wave
        # integrator's migration adds it (AGENT_CONTRACT §6 forbids an agent
        # writing its own), the fact lives in the event payload — and this test
        # asserts the column too, the moment it exists.
        from titrate.domain.models import Quote

        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(invalid_extraction(), invalid_extraction())),
        )
        if hasattr(Quote, EXTRACTION_FAILED_COLUMN):
            assert getattr(quote, EXTRACTION_FAILED_COLUMN) is True
        else:
            event = db_session.execute(
                select(QuoteEvent).where(QuoteEvent.quote_id == quote.id)
            ).scalar_one()
            assert event.payload["detail"][EXTRACTION_FAILED_COLUMN] is True

    async def test_a_successful_extraction_records_no_failure(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(valid_extraction())),
        )
        event = db_session.execute(
            select(QuoteEvent).where(QuoteEvent.quote_id == quote.id)
        ).scalar_one()
        assert event.payload["detail"][EXTRACTION_FAILED_COLUMN] is False

    async def test_the_event_carries_both_the_provenance_and_the_cost(
        self, db_session: Session, virtual_clock: Clock
    ) -> None:
        quote_data = quote_with("email")
        add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
        quote = await ingest_and_extract(
            corpus_path(quote_data),
            db_session,
            clock=virtual_clock,
            service=ExtractionService(ScriptedLLM(valid_extraction())),
        )
        detail = (
            db_session.execute(select(QuoteEvent).where(QuoteEvent.quote_id == quote.id))
            .scalar_one()
            .payload["detail"]
        )
        assert detail["provenance"]["lines"][0]["product_text"] == "verbatim"
        # Decimal, never float: the ledger and the trace must agree exactly.
        assert detail["cost_usd"] == "0.0100"
        assert detail["calls"][0]["purpose"] == "extraction"

    async def test_an_unknown_supplier_leaves_nothing_behind(
        self, db_session: Session, virtual_clock: Clock, tmp_path: Path
    ) -> None:
        orphan = tmp_path / "quote.txt"
        orphan.write_text("From: nobody@nowhere.example\n\nQuotation for 1000 tablets\n")
        with pytest.raises(SupplierNotIdentified):
            await ingest_and_extract(
                orphan,
                db_session,
                clock=virtual_clock,
                service=ExtractionService(ScriptedLLM(valid_extraction())),
            )
        from titrate.domain.models import Quote

        assert db_session.execute(select(Quote)).scalars().all() == []


class TestTheReasonCodeMatchesTheDecisionLayer:
    def test_extraction_failed_is_spelled_the_way_the_policy_reads_it(self) -> None:
        # enrichment (L3) may not import decision (L4), so the string is written
        # out in pipeline.py. This test is the coupling, made visible: it imports
        # both and fails the moment they drift.
        assert EscalationReason.EXTRACTION_FAILED.value == EXTRACTION_FAILED_REASON


class TestTheSuiteNeverCallsAModel:
    def test_the_configured_client_is_the_replay_client(self, replay_llm: Any) -> None:
        assert type(replay_llm).__name__ == "ReplayLLMClient"

    async def test_a_replay_miss_raises_rather_than_falling_back_to_the_network(
        self, replay_llm: Any
    ) -> None:
        from titrate.infra.llm.errors import ReplayMissError

        with pytest.raises(ReplayMissError):
            await ExtractionService(replay_llm).extract(
                raw_document(text="a document that was never recorded")
            )


def test_the_representative_documents_are_readable() -> None:
    """Guards the fixtures themselves: a corpus file that moved fails here first."""
    for quote in REPRESENTATIVE.values():
        assert corpus_path(quote).is_file()

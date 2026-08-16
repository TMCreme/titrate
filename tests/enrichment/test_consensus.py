"""Selective consensus (plan.md Prompt 18, second half; AGENT_CONTRACT §5).

Pure of I/O apart from a scripted model client: consensus is a comparison, and
everything worth asserting about it is about *which* fields are compared, what
agreement and disagreement mean, and what happens when the second reading has
nothing to say. No fixture, no database, no network.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from titrate.decision.confidence import ConsensusOutcome as DecisionConsensusOutcome
from titrate.decision.confidence import field_confidence, line_confidence
from titrate.domain.schemas import DosageForm, ExtractedLine, QuoteDocument
from titrate.enrichment.extraction.consensus import (
    CONSENSUS_SYSTEM_PROMPT,
    SUPPORTED_CONSENSUS_FIELDS,
    ConsensusOutcome,
    ConsensusReport,
    ConsensusService,
    build_consensus_prompt,
    consensus_schema,
)
from titrate.infra.config import load_settings
from titrate.infra.llm.base import ModelCall, StructuredResult

FIELDS = ("unit_price", "quantity", "strength_value")


def line(**fields: Any) -> ExtractedLine:
    return ExtractedLine(**fields)


def document(*lines: ExtractedLine) -> QuoteDocument:
    return QuoteDocument(lines=list(lines))


def _call() -> ModelCall:
    return ModelCall(
        prompt_tokens=900,
        completion_tokens=120,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal("0.0075"),
        latency_ms=2100,
        model_id="claude-opus-5",
        purpose="consensus",
    )


class ScriptedLLM:
    """Answers with a prepared second reading; records how it was asked."""

    def __init__(self, payload: dict[str, Any] | None = None) -> None:
        self.payload = payload
        self.systems: list[str] = []
        self.users: list[str] = []
        self.purposes: list[str] = []
        self.efforts: list[Any] = []
        self.schemas: list[type[Any]] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Any = None,
        purpose: Any,
    ) -> StructuredResult[Any]:
        self.systems.append(system)
        self.users.append(user)
        self.purposes.append(str(purpose))
        self.efforts.append(effort)
        self.schemas.append(schema)
        if self.payload is None:
            raise AssertionError(f"unexpected {purpose} call")
        return StructuredResult(value=schema.model_validate(self.payload), call=_call())

    async def text(self, *, system: str, user: str, effort: Any = None, purpose: Any) -> Any:
        raise AssertionError("consensus never calls text()")


def second_reading(*entries: dict[str, Any]) -> dict[str, Any]:
    """A consensus response, with every key the schema requires spelled out."""
    lines = []
    for entry in entries:
        row: dict[str, Any] = {"product_text": entry.get("product_text")}
        for name in FIELDS:
            row[name] = entry.get(name)
            row[f"{name}_source"] = entry.get(f"{name}_source")
        lines.append(row)
    return {"lines": lines}


# ----------------------------------------------------------- the vocabulary


def test_the_outcome_vocabulary_matches_the_decision_layer_exactly() -> None:
    """L3 may not import L4, so the enum is a copy — and this is what pins it."""
    assert {member.value for member in ConsensusOutcome} == {
        member.value for member in DecisionConsensusOutcome
    }
    for member in ConsensusOutcome:
        assert DecisionConsensusOutcome(member.value).value == member.value


def test_the_configured_fields_are_the_three_expensive_ones() -> None:
    settings = load_settings()
    assert tuple(settings.confidence.consensus_fields) == FIELDS
    assert set(FIELDS) <= set(SUPPORTED_CONSENSUS_FIELDS)


# --------------------------------------------------------------- the schema


def test_the_schema_asks_for_a_value_and_its_source_for_each_field() -> None:
    schema = consensus_schema(FIELDS)
    line_schema = schema.model_fields["lines"].annotation
    properties = set(schema.model_json_schema()["$defs"]["ConsensusLine"]["properties"])
    assert properties == {"product_text", *FIELDS, *(f"{name}_source" for name in FIELDS)}
    assert line_schema is not None


def test_every_schema_property_is_required() -> None:
    """WAVE_3_REPORT §3: optional-with-default is a 400 before a token is generated."""
    payload = consensus_schema(FIELDS).model_json_schema()
    for definition in [payload, *payload.get("$defs", {}).values()]:
        if definition.get("type") == "object" and "properties" in definition:
            assert set(definition["properties"]) == set(definition.get("required", ()))


def test_the_schema_name_is_stable_across_field_sets() -> None:
    """The name is hashed into the fixture key; only the prompt should carry the fields."""
    assert consensus_schema(FIELDS).__name__ == consensus_schema(("quantity",)).__name__


def test_an_unsupported_field_is_refused_rather_than_silently_dropped() -> None:
    with pytest.raises(ValueError, match="unsupported consensus field"):
        consensus_schema(("unit_price", "incoterm"))


def test_the_field_order_is_canonical_regardless_of_configuration_order() -> None:
    assert build_consensus_prompt("doc", ("quantity", "unit_price")) == build_consensus_prompt(
        "doc", ("unit_price", "quantity")
    )


# ------------------------------------------------------- the three axes (§5)


def test_the_prompt_is_field_scoped_and_asks_for_the_source_substring() -> None:
    prompt = build_consensus_prompt("SOME DOCUMENT", FIELDS)
    assert "SOME DOCUMENT" in prompt
    assert "unit price" in prompt and "quantity" in prompt
    assert "substring" in prompt
    # Nothing about incoterms, shelf life or lead times: this call is not a
    # second extraction, it is a second reading of three numbers.
    assert "incoterm" not in prompt.lower()
    assert "shelf life" not in prompt.lower()


def test_the_framing_asks_the_model_to_locate_the_value_before_reporting_it() -> None:
    assert "find the exact run of characters" in CONSENSUS_SYSTEM_PROMPT
    assert "second, independent reading" in CONSENSUS_SYSTEM_PROMPT


async def test_the_call_is_made_at_the_consensus_purpose_and_resolves_its_own_effort() -> None:
    llm = ScriptedLLM(second_reading({"product_text": "x", "quantity": "10"}))
    service = ConsensusService(llm, fields=FIELDS)
    await service.check("doc", document(line(product_text="x", quantity=10)))
    assert llm.purposes == ["consensus"]
    # Effort is left unset so the client resolves llm.effort.consensus (medium)
    # rather than the seam's "low" default, which is what makes this call differ
    # from the primary extraction on AGENT_CONTRACT §5's second axis.
    assert llm.efforts == [None]
    assert load_settings().llm.effort["consensus"] == "medium"


def test_the_consensus_call_hashes_differently_from_the_primary_extraction() -> None:
    """AGENT_CONTRACT §5: a shared prompt would collapse the two calls into one fixture."""
    from titrate.enrichment.extraction.prompts import SYSTEM_PROMPT, build_extraction_prompt
    from titrate.infra.llm.hashing import request_hash

    document_text = "Paracetamol 500mg tablet, 100 units, USD 0.64 each"
    primary = request_hash(
        "structured",
        SYSTEM_PROMPT,
        build_extraction_prompt(document_text),
        "RawExtraction",
        "low",
        "claude-opus-5",
    )
    second = request_hash(
        "structured",
        CONSENSUS_SYSTEM_PROMPT,
        build_consensus_prompt(document_text, FIELDS),
        "ConsensusExtraction",
        "medium",
        "claude-opus-5",
    )
    assert primary != second


# ------------------------------------------------------------- comparison


async def test_agreement_on_every_field() -> None:
    llm = ScriptedLLM(
        second_reading(
            {
                "product_text": "paracetamol",
                "unit_price": "0.6388",
                "quantity": "100",
                "strength_value": "500",
            }
        )
    )
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc",
        document(
            line(
                product_text="paracetamol",
                unit_price=Decimal("0.6388"),
                quantity=100,
                strength_value=Decimal("500"),
            )
        ),
    )
    assert report.lines[0] == dict.fromkeys(FIELDS, ConsensusOutcome.AGREED)
    assert report.disagreements() == ()
    assert report.checked and report.cost_usd == Decimal("0.0075")


async def test_a_disagreement_on_unit_price_is_reported_and_clamps_the_field() -> None:
    llm = ScriptedLLM(
        second_reading({"product_text": "paracetamol", "unit_price": "6.388", "quantity": "100"})
    )
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc",
        document(line(product_text="paracetamol", unit_price=Decimal("0.6388"), quantity=100)),
    )
    assert report.lines[0]["unit_price"] is ConsensusOutcome.DISAGREED
    assert report.lines[0]["quantity"] is ConsensusOutcome.AGREED
    assert report.disagreements() == ((0, "unit_price"),)

    # And the decision layer turns that into the review-forcing score. The two
    # halves are wired here rather than assumed: the enum crossing the layer
    # boundary as a value is the whole point of the duplicated vocabulary.
    verbatim = field_confidence("verbatim")
    scored = line_confidence(
        Decimal("1.00"),
        {"unit_price": verbatim, "quantity": verbatim},
        {name: DecisionConsensusOutcome(value) for name, value in report.lines[0].items()},
    )
    assert scored.fields["unit_price"] == Decimal("0.400")
    assert scored.overall <= Decimal("0.400")
    assert scored.overall < load_settings().confidence.auto_accept_min


async def test_a_number_written_with_a_thousands_separator_still_agrees() -> None:
    llm = ScriptedLLM(second_reading({"product_text": "x", "quantity": "35,000"}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check("doc", document(line(product_text="x", quantity=35000)))
    assert report.lines[0]["quantity"] is ConsensusOutcome.AGREED


async def test_a_price_compares_exactly_and_not_as_a_float() -> None:
    """``Decimal(0.1) != Decimal("0.1")``; a float round trip here would clamp a right price."""
    llm = ScriptedLLM(second_reading({"product_text": "x", "unit_price": "0.1"}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check("doc", document(line(product_text="x", unit_price=Decimal("0.1"))))
    assert report.lines[0]["unit_price"] is ConsensusOutcome.AGREED


async def test_a_field_the_primary_never_found_is_absent_rather_than_clamped() -> None:
    """A second opinion about a value the first pass never stated is a discovery."""
    llm = ScriptedLLM(second_reading({"product_text": "x", "unit_price": "2.50"}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check("doc", document(line(product_text="x", quantity=10)))
    assert "unit_price" not in report.lines[0]
    assert report.lines[0]["quantity"] is ConsensusOutcome.UNAVAILABLE


async def test_a_null_second_reading_is_unavailable_not_a_disagreement() -> None:
    llm = ScriptedLLM(second_reading({"product_text": "x", "quantity": None}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check("doc", document(line(product_text="x", quantity=10)))
    assert report.lines[0]["quantity"] is ConsensusOutcome.UNAVAILABLE
    assert report.disagreements() == ()


async def test_a_line_the_second_reading_never_returned_is_unavailable() -> None:
    llm = ScriptedLLM(second_reading({"product_text": "aspirin", "quantity": "10"}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc",
        document(
            line(product_text="aspirin", quantity=10), line(product_text="ibuprofen", quantity=20)
        ),
    )
    assert report.lines[0]["quantity"] is ConsensusOutcome.AGREED
    assert report.lines[1]["quantity"] is ConsensusOutcome.UNAVAILABLE


async def test_lines_are_paired_by_product_text_when_the_counts_disagree() -> None:
    llm = ScriptedLLM(
        second_reading(
            {"product_text": "Ibuprofen", "quantity": "20"},
            {"product_text": "aspirin", "quantity": "99"},
            {"product_text": "extra", "quantity": "1"},
        )
    )
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc",
        document(
            line(product_text="aspirin", quantity=10), line(product_text="ibuprofen", quantity=20)
        ),
    )
    # Paired by name, not by position: aspirin disagrees, ibuprofen agrees.
    assert report.lines[0]["quantity"] is ConsensusOutcome.DISAGREED
    assert report.lines[1]["quantity"] is ConsensusOutcome.AGREED


async def test_the_quoted_source_substrings_are_kept_for_the_reviewer() -> None:
    llm = ScriptedLLM(
        second_reading(
            {
                "product_text": "x",
                "unit_price": "0.64",
                "unit_price_source": "USD 0.64 per tablet",
            }
        )
    )
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc", document(line(product_text="x", unit_price=Decimal("0.64")))
    )
    assert report.sources[0]["unit_price"] == "USD 0.64 per tablet"


# ------------------------------------------------------------ what is spent


async def test_only_the_configured_fields_are_ever_compared() -> None:
    llm = ScriptedLLM(second_reading({"product_text": "x", "quantity": "10"}))
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check(
        "doc",
        document(
            line(
                product_text="x",
                quantity=10,
                incoterm=None,
                lead_time_days=30,
                shelf_life_months=36,
                dosage_form=DosageForm.TABLET,
            )
        ),
    )
    assert set(report.lines[0]) <= set(FIELDS)
    assert "lead_time_days" not in report.lines[0]
    assert "shelf_life_months" not in report.lines[0]


async def test_a_document_with_no_lines_costs_nothing() -> None:
    llm = ScriptedLLM()  # any call raises
    service = ConsensusService(llm, fields=FIELDS)
    report = await service.check("doc", document())
    assert not report.checked
    assert report.cost_usd == Decimal("0")
    assert llm.users == []


async def test_exactly_one_call_is_made_per_document() -> None:
    """Consensus is one extra call per quote, not one per field or per line."""
    llm = ScriptedLLM(
        second_reading(
            {"product_text": "a", "quantity": "1"},
            {"product_text": "b", "quantity": "2"},
            {"product_text": "c", "quantity": "3"},
        )
    )
    service = ConsensusService(llm, fields=FIELDS)
    await service.check(
        "doc",
        document(
            line(product_text="a", quantity=1),
            line(product_text="b", quantity=2),
            line(product_text="c", quantity=3),
        ),
    )
    assert len(llm.users) == 1


def test_a_report_that_was_never_run_carries_no_outcome_at_all() -> None:
    report = ConsensusReport.not_run(3, FIELDS)
    assert not report.checked
    assert report.lines == ({}, {}, {})
    assert report.disagreements() == ()


def test_a_service_configured_with_nothing_to_check_refuses_to_exist() -> None:
    with pytest.raises(ValueError, match="at least one field|nothing consensus can check"):
        ConsensusService(ScriptedLLM(), fields=())

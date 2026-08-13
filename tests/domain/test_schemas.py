"""Seam I3 — ``QuoteDocument`` / ``ExtractedLine``.

These tests fix the two properties the rest of the build codes against: every
extracted field may be absent, and no impossible value gets past the boundary.
Hand-built objects only — no fixtures, no database, no mocks (AGENT_CONTRACT §7).
"""

from __future__ import annotations

import ast
from decimal import Decimal
from pathlib import Path

import pytest
from pydantic import ValidationError

from titrate.domain.schemas import (
    ISO_4217_CODES,
    DosageForm,
    ExtractedLine,
    Incoterm,
    QuoteDocument,
)

# spec §3.3's extracted set, restated here so a field silently disappearing from the
# schema fails loudly rather than quietly making every quote line incomplete.
SPEC_EXTRACTED_FIELDS = frozenset(
    {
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
    }
)


# ------------------------------------------------------------------------- shape


def test_extracted_line_covers_spec_3_3_exactly() -> None:
    assert ExtractedLine.extracted_field_names() == SPEC_EXTRACTED_FIELDS


def test_every_extracted_field_is_optional() -> None:
    """Absence is meaningful (spec §3.3, §3.5): it is what the agent chases for."""
    line = ExtractedLine()
    for name in SPEC_EXTRACTED_FIELDS:
        assert getattr(line, name) is None
    assert line.source_spans == {}
    assert line.present_fields() == frozenset()


def test_present_fields_reports_only_populated_extracted_fields() -> None:
    line = ExtractedLine(line_no=1, inn="paracetamol", quantity=1000, unit_price=Decimal("0.02"))
    assert line.present_fields() == {"inn", "quantity", "unit_price"}


def test_a_fully_populated_line_round_trips_through_json() -> None:
    line = ExtractedLine(
        line_no=3,
        product_text="Paracetamol 500mg Tabs 1x1000",
        inn="paracetamol",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form=DosageForm.TABLET,
        pack_size=1000,
        quantity=50,
        unit_price=Decimal("0.0123"),
        currency="USD",
        incoterm=Incoterm.CIF,
        lead_time_days=45,
        shelf_life_months=24,
        source_spans={"unit_price": (120, 126)},
    )
    restored = ExtractedLine.model_validate_json(line.model_dump_json())
    assert restored == line
    assert restored.unit_price == Decimal("0.0123")
    assert isinstance(restored.unit_price, Decimal)
    assert restored.dosage_form is DosageForm.TABLET
    assert restored.incoterm is Incoterm.CIF


def test_unknown_fields_are_rejected() -> None:
    """An extractor inventing a field is a prompt bug, and a silent one if allowed."""
    with pytest.raises(ValidationError):
        ExtractedLine(vat_rate=Decimal("0.15"))  # type: ignore[call-arg]


# ------------------------------------------------------------------------- enums


def test_both_enums_carry_an_unknown_member() -> None:
    assert Incoterm.UNKNOWN.value == "UNKNOWN"
    assert DosageForm.UNKNOWN.value == "unknown"


def test_incoterm_covers_the_eleven_terms_of_incoterms_2020() -> None:
    assert {term.value for term in Incoterm} - {"UNKNOWN"} == {
        "EXW", "FCA", "FAS", "FOB", "CFR", "CIF", "CPT", "CIP", "DAP", "DPU", "DDP",
    }  # fmt: skip


def test_dosage_form_values_are_the_persisted_lowercase_strings() -> None:
    assert DosageForm.ORAL_SOLUTION.value == "oral_solution"
    assert all(value.value.islower() for value in DosageForm)


def test_enum_fields_accept_their_wire_values() -> None:
    line = ExtractedLine(dosage_form="tablet", incoterm="FOB")  # type: ignore[arg-type]
    assert line.dosage_form is DosageForm.TABLET
    assert line.incoterm is Incoterm.FOB


def test_enum_fields_reject_anything_else() -> None:
    with pytest.raises(ValidationError):
        ExtractedLine(dosage_form="pill")  # type: ignore[arg-type]
    with pytest.raises(ValidationError):
        ExtractedLine(incoterm="FOBB")  # type: ignore[arg-type]


# ---------------------------------------------------------------------- currency


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("USD", "USD"),
        ("usd", "USD"),
        (" eur ", "EUR"),
        ("Gbp", "GBP"),
        ("kes", "KES"),
        ("ngn", "NGN"),
        ("ghs", "GHS"),
        ("inr", "INR"),
        ("zar", "ZAR"),
        ("xof", "XOF"),
        ("", None),
        (None, None),
    ],
)
def test_currency_is_normalised_to_uppercase_iso_4217(
    raw: str | None, expected: str | None
) -> None:
    assert ExtractedLine(currency=raw).currency == expected


@pytest.mark.parametrize(
    "raw", ["EURO", "US", "U", "USDD", "1SD", "$", "US$", "PCS", "XXY", "EU R"]
)
def test_currency_rejects_anything_that_is_not_an_active_iso_code(raw: str) -> None:
    """PCS is the case worth naming: a unit-of-measure column read as a currency
    column looks like a plausible three-letter code and is not one."""
    with pytest.raises(ValidationError):
        ExtractedLine(currency=raw)


def test_iso_table_holds_the_currencies_this_project_actually_quotes_in() -> None:
    assert {"USD", "EUR", "GBP", "CHF", "INR", "KES", "NGN", "GHS", "ZAR", "TZS", "UGX"} <= (
        ISO_4217_CODES
    )


# ------------------------------------------------------------------- unit_price


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (Decimal("0"), Decimal("0.0000")),
        (Decimal("12.34"), Decimal("12.3400")),
        (Decimal("0.0123"), Decimal("0.0123")),
        ("1.23456", Decimal("1.2346")),  # quantised to numeric(14,4), half-up
        ("0.00005", Decimal("0.0001")),
        (5, Decimal("5.0000")),
        ("2.5", Decimal("2.5000")),
    ],
)
def test_unit_price_is_a_four_place_decimal(raw: object, expected: Decimal) -> None:
    price = ExtractedLine(unit_price=raw).unit_price  # type: ignore[arg-type]
    assert isinstance(price, Decimal)
    assert price == expected
    assert price.as_tuple().exponent == -4


def test_unit_price_from_a_json_float_keeps_the_written_digits() -> None:
    """A JSON number arrives as a float. ``Decimal(0.1)`` would persist
    0.1000000000000000055511151231257827; going through ``str`` does not."""
    line = ExtractedLine.model_validate_json('{"unit_price": 0.1}')
    assert line.unit_price == Decimal("0.1000")


@pytest.mark.parametrize("raw", [Decimal("-0.01"), -1, "-5", float("nan"), float("inf"), True])
def test_unit_price_rejects_negative_and_non_finite_values(raw: object) -> None:
    with pytest.raises(ValidationError):
        ExtractedLine(unit_price=raw)  # type: ignore[arg-type]


def test_unit_price_of_zero_is_allowed() -> None:
    """Free-of-charge lines and samples are real; zero is not the same as missing."""
    assert ExtractedLine(unit_price=Decimal("0")).unit_price == Decimal("0.0000")


# -------------------------------------------------------------- numeric guards


@pytest.mark.parametrize("field", ["quantity", "pack_size", "shelf_life_months"])
@pytest.mark.parametrize("value", [0, -1, -1000])
def test_counts_must_be_positive(field: str, value: int) -> None:
    with pytest.raises(ValidationError):
        ExtractedLine.model_validate({field: value})


@pytest.mark.parametrize("field", ["quantity", "pack_size", "shelf_life_months"])
def test_counts_accept_one_and_none(field: str) -> None:
    assert getattr(ExtractedLine.model_validate({field: 1}), field) == 1
    assert getattr(ExtractedLine.model_validate({field: None}), field) is None


@pytest.mark.parametrize(("value", "valid"), [(0, True), (45, True), (-1, False)])
def test_lead_time_days_may_be_zero_but_not_negative(value: int, valid: bool) -> None:
    if valid:
        assert ExtractedLine(lead_time_days=value).lead_time_days == value
    else:
        with pytest.raises(ValidationError):
            ExtractedLine(lead_time_days=value)


@pytest.mark.parametrize("raw", [Decimal("0"), Decimal("-500"), "0", float("nan")])
def test_strength_value_must_be_positive(raw: object) -> None:
    with pytest.raises(ValidationError):
        ExtractedLine(strength_value=raw)  # type: ignore[arg-type]


def test_strength_value_is_a_decimal() -> None:
    line = ExtractedLine(strength_value="500")  # type: ignore[arg-type]
    assert isinstance(line.strength_value, Decimal)
    assert line.strength_value == Decimal("500")


def test_blank_text_collapses_to_absent() -> None:
    """A present-but-empty string must not masquerade as an extracted value."""
    line = ExtractedLine(product_text="   ", inn="", strength_unit="  mg  ")
    assert line.product_text is None
    assert line.inn is None
    assert line.strength_unit == "mg"


def test_assignment_is_validated_too() -> None:
    line = ExtractedLine(quantity=10)
    with pytest.raises(ValidationError):
        line.quantity = 0


# ------------------------------------------------------------------ source_spans


def test_source_spans_record_where_a_value_was_found() -> None:
    line = ExtractedLine(
        unit_price=Decimal("1.50"),
        currency="USD",
        source_spans={"unit_price": (42, 47), "currency": (48, 51)},
    )
    assert line.source_spans["unit_price"] == (42, 47)


def test_source_spans_key_must_name_an_extracted_field() -> None:
    with pytest.raises(ValidationError, match="not an extracted field"):
        ExtractedLine(source_spans={"vat": (0, 3)})


def test_source_spans_may_not_name_bookkeeping_fields() -> None:
    with pytest.raises(ValidationError):
        ExtractedLine(source_spans={"source_spans": (0, 3)})


@pytest.mark.parametrize("span", [(-1, 5), (5, 4), (-3, -1)])
def test_source_spans_must_be_ordered_and_non_negative(span: tuple[int, int]) -> None:
    with pytest.raises(ValidationError):
        ExtractedLine(source_spans={"inn": span})


def test_source_spans_allow_an_empty_span() -> None:
    assert ExtractedLine(source_spans={"inn": (7, 7)}).source_spans["inn"] == (7, 7)


def test_source_spans_survive_a_json_round_trip_as_tuples() -> None:
    line = ExtractedLine(source_spans={"inn": (0, 11)})
    restored = ExtractedLine.model_validate_json(line.model_dump_json())
    assert restored.source_spans == {"inn": (0, 11)}


# ----------------------------------------------------------------- QuoteDocument


def test_quote_document_defaults_to_an_empty_document() -> None:
    doc = QuoteDocument()
    assert doc.supplier_ref is None
    assert doc.quote_ref is None
    assert doc.currency is None
    assert doc.lines == []


def test_quote_document_carries_a_currency_hint_and_lines() -> None:
    doc = QuoteDocument(
        supplier_ref="MEDSOURCE-KE",
        quote_ref="Q-2026-0417",
        currency="usd",
        lines=[
            ExtractedLine(line_no=1, inn="amoxicillin", unit_price=Decimal("0.04")),
            ExtractedLine(line_no=2, inn="paracetamol"),
        ],
    )
    assert doc.currency == "USD"
    assert [line.line_no for line in doc.lines] == [1, 2]


def test_quote_document_validates_nested_lines() -> None:
    with pytest.raises(ValidationError):
        QuoteDocument(lines=[{"quantity": 0}])  # type: ignore[list-item]


def test_quote_document_builds_lines_from_dicts() -> None:
    doc = QuoteDocument(lines=[{"inn": "ibuprofen", "quantity": 500}])  # type: ignore[list-item]
    assert doc.lines[0] == ExtractedLine(inn="ibuprofen", quantity=500)


def test_quote_document_rejects_a_bad_currency_hint() -> None:
    with pytest.raises(ValidationError):
        QuoteDocument(currency="DOLLARS")


def test_quote_document_round_trips_through_json() -> None:
    doc = QuoteDocument(
        quote_ref="Q-1",
        currency="EUR",
        lines=[ExtractedLine(inn="metformin", unit_price=Decimal("0.0075"), quantity=10_000)],
    )
    assert QuoteDocument.model_validate_json(doc.model_dump_json()) == doc


def test_a_line_currency_may_differ_from_the_document_hint() -> None:
    """The header says one thing, the line says another. Both are kept; resolving
    them is the merge layer's decision, not the schema's."""
    doc = QuoteDocument(currency="USD", lines=[ExtractedLine(currency="EUR")])
    assert doc.currency == "USD"
    assert doc.lines[0].currency == "EUR"


# ------------------------------------------------------------------------ purity


def test_schemas_module_imports_nothing_from_infra_or_the_orm() -> None:
    """Seam I3 is the shape ``decision/`` is allowed to import. If it ever pulled in
    a session or a clock, the pure core would stop being testable without a database
    — ``scripts/check_layering.py`` also enforces this; the duplicate is cheap."""
    source = Path(__file__).resolve().parents[2] / "src" / "titrate" / "domain" / "schemas.py"
    tree = ast.parse(source.read_text(encoding="utf-8"))
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)

    assert not any(name.startswith("titrate.") for name in imported)
    assert not any("sqlalchemy" in name or "infra" in name for name in imported)

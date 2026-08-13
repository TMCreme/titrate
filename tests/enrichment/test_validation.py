"""Structural coherence, and the line where it stops.

The point of these tests is the *boundary*: an extraction missing a value the
supplier never gave is fine, and an extraction that contradicts itself is not.
Get that boundary wrong in the permissive direction and unusable quotes reach the
buyer; get it wrong in the strict direction and every incomplete quote — which is
most of them — burns a repair call and lands on a human's desk instead of being
chased. So the completeness cases below are asserted just as hard as the
coherence ones.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from titrate.domain.schemas import DosageForm, ExtractedLine, QuoteDocument
from titrate.enrichment.extraction.validation import (
    INTEGER_FIELDS,
    NUMERIC_FIELDS,
    IssueCode,
    ValidationIssue,
    validate_extraction,
)


def line(**fields: object) -> ExtractedLine:
    """A line carrying exactly what the test names, and nothing else."""
    return ExtractedLine(**fields)  # type: ignore[arg-type]


def document(*lines: ExtractedLine, **fields: object) -> QuoteDocument:
    return QuoteDocument(lines=list(lines), **fields)  # type: ignore[arg-type]


def codes(doc: QuoteDocument) -> list[IssueCode]:
    return [issue.code for issue in validate_extraction(doc)]


class TestAtLeastOneLine:
    def test_a_document_with_no_lines_is_rejected(self) -> None:
        assert codes(document()) == [IssueCode.NO_LINE_ITEMS]

    def test_no_other_issue_is_reported_alongside_it(self) -> None:
        # Nothing else can be true of a document with nothing in it, and a
        # second issue would only dilute the repair prompt.
        assert len(validate_extraction(document())) == 1

    def test_one_line_is_enough(self) -> None:
        assert codes(document(line(product_text="Paracetamol 500mg"))) == []


class TestEmptyLines:
    def test_a_line_with_no_values_at_all_is_rejected(self) -> None:
        doc = document(line(product_text="Amoxicillin"), line())
        issues = validate_extraction(doc)
        assert [issue.code for issue in issues] == [IssueCode.EMPTY_LINE]
        assert issues[0].line_index == 1

    def test_a_line_number_alone_does_not_make_a_line(self) -> None:
        # line_no is bookkeeping, not extracted data: a row that yielded only a
        # number is a row that should not have been read as a line item.
        assert codes(document(line(line_no=1))) == [IssueCode.EMPTY_LINE]

    def test_one_extracted_value_is_enough(self) -> None:
        assert codes(document(line(line_no=1, product_text="Amoxicillin"))) == []

    def test_an_empty_line_reports_nothing_else_about_that_line(self) -> None:
        # The relationship rules are all about values the line does not have.
        issues = validate_extraction(document(line()))
        assert len(issues) == 1


class TestPriceImpliesCurrency:
    def test_a_price_with_no_currency_anywhere_is_rejected(self) -> None:
        doc = document(line(product_text="Amoxicillin", unit_price="1.2500"))
        issues = validate_extraction(doc)
        assert [issue.code for issue in issues] == [IssueCode.PRICE_WITHOUT_CURRENCY]
        assert issues[0].field == "currency"

    def test_a_currency_on_the_line_satisfies_it(self) -> None:
        doc = document(line(product_text="Amoxicillin", unit_price="1.25", currency="USD"))
        assert codes(doc) == []

    def test_a_currency_on_the_document_satisfies_it(self) -> None:
        # Most quotations state the currency once, in a header, and never again.
        # Resolving the two is the merge layer's job (spec §7); demanding it on
        # every line would fail almost every real document.
        doc = document(line(product_text="Amoxicillin", unit_price="1.25"), currency="EUR")
        assert codes(doc) == []

    def test_a_currency_with_no_price_is_not_a_problem(self) -> None:
        assert codes(document(line(product_text="Amoxicillin", currency="USD"))) == []

    def test_a_zero_price_still_needs_a_currency(self) -> None:
        # 0.0000 is a real quoted price (donated stock, sample quantities) and is
        # not the same as no price. Falsy-value checks get this wrong.
        doc = document(line(product_text="Amoxicillin", unit_price="0"))
        assert codes(doc) == [IssueCode.PRICE_WITHOUT_CURRENCY]


class TestStrengthImpliesUnit:
    def test_a_strength_value_with_no_unit_is_rejected(self) -> None:
        doc = document(line(product_text="Amoxicillin", strength_value="500"))
        issues = validate_extraction(doc)
        assert [issue.code for issue in issues] == [IssueCode.STRENGTH_WITHOUT_UNIT]
        assert issues[0].field == "strength_unit"

    def test_a_strength_with_its_unit_is_accepted(self) -> None:
        doc = document(line(product_text="Amoxicillin", strength_value="500", strength_unit="mg"))
        assert codes(doc) == []

    def test_a_unit_with_no_value_is_not_a_problem(self) -> None:
        # "mg" alone carries no claim about the product; it is simply thin data.
        assert codes(document(line(product_text="Amoxicillin", strength_unit="mg"))) == []


class TestDuplicateLineNumbers:
    def test_a_repeated_line_number_is_rejected_on_every_line_that_repeats_it(self) -> None:
        doc = document(
            line(line_no=1, product_text="Amoxicillin"),
            line(line_no=1, product_text="Ibuprofen"),
        )
        issues = validate_extraction(doc)
        assert [issue.code for issue in issues] == [
            IssueCode.DUPLICATE_LINE_NO,
            IssueCode.DUPLICATE_LINE_NO,
        ]
        assert [issue.line_index for issue in issues] == [0, 1]

    def test_distinct_line_numbers_are_accepted(self) -> None:
        doc = document(
            line(line_no=1, product_text="Amoxicillin"),
            line(line_no=2, product_text="Ibuprofen"),
        )
        assert codes(doc) == []

    def test_several_unnumbered_lines_are_not_duplicates(self) -> None:
        # An unnumbered document is ordinary; the repository assigns numbers.
        doc = document(line(product_text="Amoxicillin"), line(product_text="Ibuprofen"))
        assert codes(doc) == []

    def test_the_third_repeat_is_reported_too(self) -> None:
        doc = document(*(line(line_no=7, product_text=f"drug {n}") for n in range(3)))
        assert codes(doc) == [IssueCode.DUPLICATE_LINE_NO] * 3


class TestDeclaredNumericTypes:
    """The one rule that is not vacuous only because validation can be bypassed."""

    def test_a_float_price_that_skipped_validation_is_caught(self) -> None:
        # model_construct is how a float gets this far: pydantic would have
        # coerced it. A float price persists 12.339999999999998 into
        # numeric(14,4) and is never noticed again.
        bad = ExtractedLine.model_construct(
            product_text="Amoxicillin", unit_price=1.25, currency="USD"
        )
        doc = QuoteDocument.model_construct(lines=[bad])
        issues = validate_extraction(doc)
        assert [issue.code for issue in issues] == [IssueCode.WRONG_NUMERIC_TYPE]
        assert issues[0].field == "unit_price"

    def test_a_string_quantity_that_skipped_validation_is_caught(self) -> None:
        bad = ExtractedLine.model_construct(product_text="Amoxicillin", quantity="35,000")
        doc = QuoteDocument.model_construct(lines=[bad])
        assert [issue.field for issue in validate_extraction(doc)] == ["quantity"]

    def test_a_boolean_quantity_is_caught_even_though_bool_is_an_int(self) -> None:
        bad = ExtractedLine.model_construct(product_text="Amoxicillin", quantity=True)
        doc = QuoteDocument.model_construct(lines=[bad])
        assert [issue.code for issue in validate_extraction(doc)] == [IssueCode.WRONG_NUMERIC_TYPE]

    def test_properly_validated_values_pass(self) -> None:
        doc = document(
            line(
                product_text="Amoxicillin",
                strength_value=Decimal("500"),
                strength_unit="mg",
                unit_price=Decimal("1.25"),
                currency="USD",
                quantity=1000,
                pack_size=100,
                lead_time_days=30,
                shelf_life_months=24,
            )
        )
        assert codes(doc) == []

    def test_the_checked_field_lists_match_the_schema(self) -> None:
        # A field added to seam I3 with a numeric type but not to these tuples
        # would be silently unchecked.
        declared = ExtractedLine.model_fields
        for name in NUMERIC_FIELDS:
            assert "Decimal" in str(declared[name].annotation)
        for name in INTEGER_FIELDS:
            assert "int" in str(declared[name].annotation)


class TestCompletenessIsNotChecked:
    """Absence is data. These documents are thin, not broken."""

    @pytest.mark.parametrize(
        "fields",
        [
            {"product_text": "Paracetamol 500mg tablets"},
            {"product_text": "Paracetamol", "quantity": 1000},
            {"product_text": "Paracetamol", "dosage_form": DosageForm.TABLET},
            {"inn": "paracetamol", "shelf_life_months": 36},
        ],
        ids=["name only", "no price", "no strength", "no product text"],
    )
    def test_a_line_missing_required_fields_is_still_valid(self, fields: dict[str, object]) -> None:
        # spec §3.5's required set is a policy question answered in decision/,
        # and these gaps are what the agent chases the supplier for. Flagging
        # them here would escalate to a human instead.
        assert codes(document(line(**fields))) == []

    def test_a_document_with_no_quote_reference_is_valid(self) -> None:
        assert codes(document(line(product_text="Paracetamol"))) == []


class TestTheIssuesThemselves:
    def test_an_issue_names_the_line_and_the_field_it_is_about(self) -> None:
        doc = document(
            line(product_text="Amoxicillin"),
            line(line_no=4, product_text="Ibuprofen", unit_price="1.25"),
        )
        (issue,) = validate_extraction(doc)
        described = issue.describe()
        assert "lines[1]" in described
        assert "line_no 4" in described
        assert "currency" in described

    def test_the_description_of_a_document_level_issue_has_no_line(self) -> None:
        (issue,) = validate_extraction(document())
        assert "lines[" not in issue.describe()

    def test_issues_are_frozen(self) -> None:
        issue = ValidationIssue(code=IssueCode.EMPTY_LINE, message="x")
        with pytest.raises(AttributeError):
            issue.message = "y"  # type: ignore[misc]

    def test_validation_does_not_mutate_the_document(self) -> None:
        doc = document(line(line_no=1, product_text="Amoxicillin", unit_price="1.25"))
        before = doc.model_dump_json()
        validate_extraction(doc)
        assert doc.model_dump_json() == before

    def test_validation_is_deterministic(self) -> None:
        doc = document(
            line(line_no=1, unit_price="1.25", strength_value="500"),
            line(line_no=1),
        )
        assert validate_extraction(doc) == validate_extraction(doc)

    def test_all_issues_are_reported_at_once_rather_than_the_first(self) -> None:
        # The repair gets exactly one attempt, so it is told everything.
        doc = document(
            line(line_no=1, unit_price="1.25", strength_value="500"),
            line(line_no=1, unit_price="2.50"),
        )
        assert sorted({issue.code for issue in validate_extraction(doc)}) == sorted(
            {
                IssueCode.PRICE_WITHOUT_CURRENCY,
                IssueCode.STRENGTH_WITHOUT_UNIT,
                IssueCode.DUPLICATE_LINE_NO,
            }
        )

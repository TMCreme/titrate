"""Tests for the extraction scorer.

The scorer is the instrument every later accuracy claim is read off, so these
tests assert **literal numbers computed by hand**, not "it went down when I broke
something". A scorer that is merely self-consistent would let the whole project
agree on a wrong measurement.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from eval.score_extraction import (
    DEFAULT_CORPUS_ROOT,
    HoldoutCommitRefusedError,
    IncompletePredictionsError,
    ManifestTruthQuote,
    baseline_document,
    ensure_committable,
    format_field_table,
    load_truth,
    main,
    parse_predictions,
    score_split,
    write_baseline,
)
from eval.scoring.extraction import (
    DEFAULT_MIN_SIMILARITY,
    FIELD_NAMES,
    SCORED_FIELDS,
    Comparison,
    CorpusScore,
    ExtractionScore,
    align_lines,
    name_similarity,
    normalised_text,
    score_extraction,
    values_equal,
)

from titrate.domain.enums import SourceType
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm, QuoteDocument
from titrate.simulation.generator import GroundTruthLine, GroundTruthQuote
from titrate.simulation.rendering import Layout

# --------------------------------------------------------------------- builders


def truth_line(line_no: int = 1, **overrides: Any) -> GroundTruthLine:
    """A fully-populated ground-truth line; override any field to degrade it."""
    values: dict[str, Any] = {
        "line_no": line_no,
        "product_text": "Paracetamol 500mg Tablets",
        "naming_style": "inn",
        "catalogue_inn": "paracetamol",
        "inn_normalised": "paracetamol",
        "catalogue_key": "paracetamol|500|mg|tablet",
        "strength_value": Decimal("500"),
        "strength_unit": "mg",
        "dosage_form": "tablet",
        "pack_size": 100,
        "quantity": 5000,
        "unit_price": Decimal("0.0125"),
        "currency": "USD",
        "incoterm": "FOB",
        "lead_time_days": 30,
        "shelf_life_months": 24,
        "omitted_fields": (),
    }
    values.update(overrides)
    return GroundTruthLine(**values)


def truth_quote(*lines: GroundTruthLine, **overrides: Any) -> GroundTruthQuote:
    values: dict[str, Any] = {
        "quote_id": UUID("00000000-0000-5000-8000-000000000001"),
        "index": 0,
        "quote_ref": "REF-1",
        "supplier_name": "Test Supplier Ltd",
        "supplier_email": "quotes@supplier.example",
        "supplier_country": "Kenya",
        "supplier_is_approved": True,
        "supplier_persona": "prompt",
        "source_type": SourceType.EMAIL,
        "layout": Layout.TABULAR,
        "style": 0,
        "issued_at": datetime(2026, 2, 1, 9, 0, tzinfo=UTC),
        "currency": "USD",
        "incoterm": "FOB",
        "split": "train",
        "lines": lines,
        "anomalies": (),
        "omitted_fields": (),
    }
    values.update(overrides)
    return GroundTruthQuote(**values)


def perfect_line(source: GroundTruthLine, **overrides: Any) -> ExtractedLine:
    """What a flawless extractor would return for ``source``."""
    values: dict[str, Any] = {
        "line_no": source.line_no,
        "product_text": source.product_text,
        "inn": source.inn_normalised,
        "strength_value": source.strength_value,
        "strength_unit": source.strength_unit,
        "dosage_form": None if source.dosage_form is None else DosageForm(source.dosage_form),
        "pack_size": source.pack_size,
        "quantity": source.quantity,
        "unit_price": source.unit_price,
        "currency": source.currency,
        "incoterm": None if source.incoterm is None else Incoterm(source.incoterm),
        "lead_time_days": source.lead_time_days,
        "shelf_life_months": source.shelf_life_months,
    }
    values.update(overrides)
    return ExtractedLine(**values)


def perfect_document(truth: Any) -> QuoteDocument:
    return QuoteDocument(
        quote_ref=getattr(truth, "quote_ref", None),
        currency=getattr(truth, "currency", None),
        lines=[perfect_line(line) for line in truth.lines],
    )


PARACETAMOL = truth_line(1)
AMOXICILLIN = truth_line(
    2,
    product_text="Amoxicillin 250mg Capsules",
    catalogue_inn="amoxicillin",
    inn_normalised="amoxicillin",
    catalogue_key="amoxicillin|250|mg|capsule",
    strength_value=Decimal("250"),
    dosage_form="capsule",
    pack_size=50,
    quantity=2000,
    unit_price=Decimal("0.0400"),
    lead_time_days=45,
)
IBUPROFEN = truth_line(
    3,
    product_text="Ibuprofen 400mg Tablets",
    catalogue_inn="ibuprofen",
    inn_normalised="ibuprofen",
    catalogue_key="ibuprofen|400|mg|tablet",
    strength_value=Decimal("400"),
    pack_size=30,
    quantity=1000,
    unit_price=Decimal("0.0210"),
    lead_time_days=21,
    shelf_life_months=36,
)


# ------------------------------------------------------------------- coverage


class TestScoredFields:
    def test_every_extracted_field_is_scored(self) -> None:
        """A field added to the schema and not to the scorer would be invisible:
        never right, never wrong, never missed, never hallucinated."""
        assert set(FIELD_NAMES) == set(ExtractedLine.extracted_field_names())

    def test_field_names_are_unique(self) -> None:
        assert len(set(FIELD_NAMES)) == len(FIELD_NAMES)

    def test_every_truth_attribute_exists_on_a_ground_truth_line(self) -> None:
        for spec in SCORED_FIELDS:
            assert hasattr(PARACETAMOL, spec.truth_attr), spec.truth_attr


# ------------------------------------------------------------------- perfection


class TestPerfectPrediction:
    def test_a_perfect_prediction_scores_one_across_the_board(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN, IBUPROFEN)
        score = score_extraction(perfect_document(truth), truth)

        assert score.precision == 1.0
        assert score.recall == 1.0
        assert score.f1 == 1.0
        assert score.line_precision == 1.0
        assert score.line_recall == 1.0
        assert score.spurious_lines == 0
        assert score.missed_lines == 0
        assert score.aligned_lines == 3
        for field_score in score.fields:
            assert field_score.exact_match_rate == 1.0, field_score.field
            assert field_score.miss_rate == 0.0, field_score.field
            assert field_score.wrong == 0, field_score.field
            assert field_score.hallucinated == 0, field_score.field

    def test_a_perfect_prediction_hallucinates_nothing_where_truth_is_null(self) -> None:
        truth = truth_quote(PARACETAMOL, truth_line(2, shelf_life_months=None))
        score = score_extraction(perfect_document(truth), truth)

        shelf_life = score.field_scores["shelf_life_months"]
        assert shelf_life.truth_null == 1
        assert shelf_life.hallucinated == 0
        assert shelf_life.hallucination_rate == 0.0
        assert score.hallucination_rate == 0.0
        assert score.precision == 1.0
        assert score.recall == 1.0

    def test_a_rate_with_no_denominator_is_none_rather_than_zero_or_one(self) -> None:
        truth = truth_quote(PARACETAMOL)
        score = score_extraction(perfect_document(truth), truth)

        assert score.truth_null_values == 0
        assert score.hallucination_rate is None
        assert score.field_scores["shelf_life_months"].hallucination_rate is None


# -------------------------------------------------------------- the degraded run


class TestKnownDegradedPrediction:
    """One scenario, every number computed by hand before the code was run.

    Truth: three lines — paracetamol (12 values), amoxicillin (11 values, its
    shelf life absent from the document), ibuprofen (12 values). 35 stated values.

    Prediction: the ibuprofen line perfectly, the amoxicillin line with quantity
    dropped, unit_price wrong, and a shelf life invented where the document states
    none; plus one wholly invented metformin line stating 4 values of its own and
    inheriting the document's currency, so 5 asserted values. The paracetamol line
    is not extracted at all.

    So over the two aligned pairs: 21 exact, 1 wrong (unit_price), 1 missed
    (quantity), 1 hallucinated (shelf_life_months) against 23 truth-present cells
    and 1 truth-null cell.

    precision = 21 / (21 + 1 + 1 + 5 spurious)      = 21/28 = 0.75
    recall    = 21 / (21 + 1 + 1 + 12 unaligned)    = 21/35 = 0.60
    f1        = 2 * 0.75 * 0.6 / 1.35               = 2/3
    """

    @pytest.fixture
    def score(self) -> ExtractionScore:
        truth = truth_quote(
            PARACETAMOL,
            truth_line(
                2,
                product_text=AMOXICILLIN.product_text,
                catalogue_inn="amoxicillin",
                inn_normalised="amoxicillin",
                catalogue_key=AMOXICILLIN.catalogue_key,
                strength_value=Decimal("250"),
                dosage_form="capsule",
                pack_size=50,
                quantity=2000,
                unit_price=Decimal("0.0400"),
                lead_time_days=45,
                shelf_life_months=None,
                omitted_fields=("shelf_life_months",),
            ),
            IBUPROFEN,
        )
        predicted = QuoteDocument(
            quote_ref="REF-1",
            currency="USD",
            lines=[
                perfect_line(IBUPROFEN),
                perfect_line(
                    AMOXICILLIN,
                    quantity=None,
                    unit_price=Decimal("0.0500"),
                    shelf_life_months=24,
                ),
                ExtractedLine(
                    line_no=9,
                    product_text="Metformin 850mg Tablets",
                    strength_value=Decimal("850"),
                    strength_unit="mg",
                    quantity=100,
                ),
            ],
        )
        return score_extraction(predicted, truth)

    def test_the_invented_line_is_spurious_and_the_lost_line_is_missed(
        self, score: ExtractionScore
    ) -> None:
        assert score.aligned_lines == 2
        assert score.alignment.spurious == (2,)
        assert score.alignment.missed == (0,)
        assert [(pair.predicted_index, pair.truth_index) for pair in score.alignment.pairs] == [
            (1, 1),
            (0, 2),
        ]
        assert score.spurious_values == 5
        assert score.unaligned_truth_values == 12

    def test_the_hand_computed_per_field_tallies(self, score: ExtractionScore) -> None:
        fields = score.field_scores
        for name in (
            "product_text",
            "inn",
            "strength_value",
            "strength_unit",
            "dosage_form",
            "pack_size",
            "currency",
            "incoterm",
            "lead_time_days",
        ):
            assert (fields[name].truth_present, fields[name].exact) == (2, 2), name
            assert fields[name].exact_match_rate == 1.0, name

        quantity = fields["quantity"]
        assert (quantity.truth_present, quantity.exact, quantity.missed, quantity.wrong) == (
            2,
            1,
            1,
            0,
        )
        assert quantity.exact_match_rate == 0.5
        assert quantity.miss_rate == 0.5

        price = fields["unit_price"]
        assert (price.truth_present, price.exact, price.wrong, price.missed) == (2, 1, 1, 0)
        assert price.exact_match_rate == 0.5
        assert price.miss_rate == 0.0

        shelf_life = fields["shelf_life_months"]
        assert (shelf_life.truth_present, shelf_life.exact) == (1, 1)
        assert (shelf_life.truth_null, shelf_life.hallucinated) == (1, 1)
        assert shelf_life.hallucination_rate == 1.0

    def test_the_hand_computed_overall_numbers(self, score: ExtractionScore) -> None:
        assert score.correct_values == 21
        assert score.predicted_values == 28
        assert score.truth_values == 35
        assert score.hallucinated_values == 1
        assert score.truth_null_values == 1

        assert score.precision == pytest.approx(0.75)
        assert score.recall == pytest.approx(0.6)
        assert score.f1 == pytest.approx(2 / 3)
        assert score.hallucination_rate == 1.0
        assert score.line_precision == pytest.approx(2 / 3)
        assert score.line_recall == pytest.approx(2 / 3)

    def test_a_corpus_of_two_identical_runs_sums_rather_than_averages(
        self, score: ExtractionScore
    ) -> None:
        totals = CorpusScore.from_scores([score, score])
        assert totals.quotes == 2
        assert totals.correct_values == 42
        assert totals.predicted_values == 56
        assert totals.truth_values == 70
        assert totals.precision == pytest.approx(0.75)
        assert totals.field_scores["quantity"].missed == 2
        assert set(totals.field_scores) == set(FIELD_NAMES)


# ------------------------------------------------------------------- alignment


class TestAlignment:
    def test_reordered_lines_still_align_to_the_right_truth(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN, IBUPROFEN)
        predicted = QuoteDocument(
            currency="USD",
            lines=[perfect_line(IBUPROFEN), perfect_line(PARACETAMOL), perfect_line(AMOXICILLIN)],
        )
        score = score_extraction(predicted, truth)

        assert [(pair.predicted_index, pair.truth_index) for pair in score.alignment.pairs] == [
            (1, 0),
            (2, 1),
            (0, 2),
        ]
        assert score.precision == 1.0
        assert score.recall == 1.0

    def test_fewer_predicted_lines_leaves_a_missed_truth_line(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN, IBUPROFEN)
        predicted = QuoteDocument(
            currency="USD", lines=[perfect_line(PARACETAMOL), perfect_line(IBUPROFEN)]
        )
        score = score_extraction(predicted, truth)

        assert score.alignment.missed == (1,)
        assert score.alignment.spurious == ()
        assert score.unaligned_truth_values == 12
        assert score.precision == 1.0
        assert score.recall == pytest.approx(24 / 36)
        assert score.line_recall == pytest.approx(2 / 3)
        assert score.line_precision == 1.0

    def test_more_predicted_lines_leaves_a_spurious_predicted_line(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN)
        predicted = QuoteDocument(
            currency="USD",
            lines=[
                perfect_line(PARACETAMOL),
                perfect_line(AMOXICILLIN),
                ExtractedLine(line_no=3, product_text="Metformin 850mg Tablets", quantity=10),
            ],
        )
        score = score_extraction(predicted, truth)

        assert score.alignment.spurious == (2,)
        assert score.alignment.missed == ()
        # The invented line's currency is inherited from the document header, so
        # it asserts three values, not two.
        assert score.spurious_values == 3
        assert score.recall == 1.0
        assert score.precision == pytest.approx(24 / 27)

    def test_two_predicted_lines_cannot_both_claim_one_truth_line(self) -> None:
        """The assignment is one-to-one, not best-match-per-line."""
        truth = truth_quote(PARACETAMOL, AMOXICILLIN)
        predicted = QuoteDocument(
            currency="USD",
            lines=[
                perfect_line(PARACETAMOL, line_no=1),
                perfect_line(PARACETAMOL, line_no=7, quantity=99),
            ],
        )
        alignment = align_lines(predicted.lines, truth.lines)

        assert len(alignment.pairs) == 1
        assert alignment.pairs[0].predicted_index == 0
        assert alignment.pairs[0].truth_index == 0
        assert alignment.spurious == (1,)
        assert alignment.missed == (1,)
        assert len({pair.truth_index for pair in alignment.pairs}) == len(alignment.pairs)
        assert len({pair.predicted_index for pair in alignment.pairs}) == len(alignment.pairs)

    def test_one_to_one_holds_when_every_line_names_the_same_product(self) -> None:
        truth = truth_quote(truth_line(1), truth_line(2), truth_line(3))
        predicted = QuoteDocument(
            currency="USD", lines=[perfect_line(truth_line(n)) for n in (1, 2, 3)]
        )
        alignment = align_lines(predicted.lines, truth.lines)

        assert len(alignment.pairs) == 3
        assert {pair.truth_index for pair in alignment.pairs} == {0, 1, 2}
        assert {pair.predicted_index for pair in alignment.pairs} == {0, 1, 2}
        assert alignment.spurious == ()
        assert alignment.missed == ()

    def test_unrelated_products_in_the_same_house_style_do_not_align(self) -> None:
        """ "paracetamol 500mg tablets" and "ibuprofen 400mg tablets" are 0.67
        similar on any character comparator — the shared strength pattern and form
        word, not the drug. The threshold exists for exactly this."""
        similarity = name_similarity("Paracetamol 500mg Tablets", "Ibuprofen 400mg Tablets")
        assert 0.6 < similarity < DEFAULT_MIN_SIMILARITY

        truth = truth_quote(PARACETAMOL)
        predicted = QuoteDocument(currency="USD", lines=[perfect_line(IBUPROFEN)])
        alignment = align_lines(predicted.lines, truth.lines)

        assert alignment.pairs == ()
        assert alignment.spurious == (0,)
        assert alignment.missed == (0,)

    def test_a_reworded_product_name_still_aligns(self) -> None:
        truth = truth_quote(PARACETAMOL)
        predicted = QuoteDocument(
            currency="USD",
            lines=[perfect_line(PARACETAMOL, product_text="Paracetamol Tabs BP 500mg")],
        )
        score = score_extraction(predicted, truth)

        assert score.aligned_lines == 1
        # Aligned, and the rewording is still counted as a wrong product_text.
        assert score.field_scores["product_text"].wrong == 1
        assert score.field_scores["quantity"].exact == 1

    def test_a_row_whose_name_was_not_read_falls_back_to_line_no(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN)
        predicted = QuoteDocument(
            currency="USD",
            lines=[perfect_line(PARACETAMOL), perfect_line(AMOXICILLIN, product_text=None)],
        )
        score = score_extraction(predicted, truth)

        assert score.aligned_lines == 2
        assert score.alignment.pairs[1].similarity == 0.0
        # The point of the fallback: the lost name is reported as a miss instead of
        # taking eleven correct fields down with it.
        assert score.field_scores["product_text"].missed == 1
        assert score.field_scores["quantity"].exact == 2

    def test_a_named_row_does_not_fall_back_on_line_no_alone(self) -> None:
        truth = truth_quote(PARACETAMOL)
        predicted = QuoteDocument(
            currency="USD",
            lines=[ExtractedLine(line_no=1, product_text="Metformin 850mg Tablets")],
        )
        alignment = align_lines(predicted.lines, truth.lines)

        assert alignment.pairs == ()

    def test_alignment_is_deterministic_under_repetition(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN, IBUPROFEN)
        predicted = QuoteDocument(
            currency="USD",
            lines=[perfect_line(AMOXICILLIN), perfect_line(IBUPROFEN), perfect_line(PARACETAMOL)],
        )
        first = align_lines(predicted.lines, truth.lines)
        for _ in range(5):
            assert align_lines(predicted.lines, truth.lines) == first

    def test_an_empty_prediction_misses_everything(self) -> None:
        truth = truth_quote(PARACETAMOL, AMOXICILLIN)
        score = score_extraction(QuoteDocument(), truth)

        assert score.aligned_lines == 0
        assert score.missed_lines == 2
        assert score.recall == 0.0
        assert score.precision is None
        assert score.unaligned_truth_values == 24


# ------------------------------------------------------------------ comparison


class TestValueComparison:
    @pytest.mark.parametrize(
        ("predicted", "expected"),
        [
            (Decimal("0.0125"), True),
            (Decimal("0.0135"), True),  # exactly at the 0.001 tolerance
            (Decimal("0.0136"), False),
            (0.0125, True),  # a JSON float must not fail on binary representation
            ("0.0125", True),
            (None, False),
        ],
    )
    def test_numeric_tolerance_is_one_thousandth(self, predicted: Any, expected: bool) -> None:
        if predicted is None:
            assert values_equal(Comparison.NUMERIC, "not a number", Decimal("0.0125")) is False
            return
        assert values_equal(Comparison.NUMERIC, predicted, Decimal("0.0125")) is expected

    def test_strings_compare_after_the_shared_normalisation(self) -> None:
        assert values_equal(
            Comparison.TEXT, "PARACETAMOL  500MG   TABLETS", "Paracetamol 500mg Tablets"
        )
        assert values_equal(Comparison.TEXT, "Amoxicillin Trihydrate", "amoxicillin trihydrate")

    def test_a_dropped_salt_is_not_the_same_extraction(self) -> None:
        """``normalise_inn`` splits the salt off; the scorer puts it back. Losing
        "trihydrate" changes the mass per tablet and must read as wrong."""
        assert not values_equal(Comparison.TEXT, "Amoxicillin", "Amoxicillin Trihydrate")

    def test_a_punctuation_only_unit_survives_normalisation(self) -> None:
        assert values_equal(Comparison.TEXT, "%", "%")
        assert not values_equal(Comparison.TEXT, "%", "IU")
        assert normalised_text("%") == "%"

    def test_dosage_forms_compare_as_enums_not_strings(self) -> None:
        assert values_equal(Comparison.DOSAGE_FORM, DosageForm.TABLET, "tablet")
        assert values_equal(Comparison.DOSAGE_FORM, DosageForm.TABLET, "Tablets")
        assert not values_equal(Comparison.DOSAGE_FORM, DosageForm.CAPSULE, "tablet")

    def test_incoterms_compare_as_enums_not_strings(self) -> None:
        assert values_equal(Comparison.INCOTERM, Incoterm.FOB, "FOB")
        assert values_equal(Comparison.INCOTERM, Incoterm.FOB, "free on board")
        assert not values_equal(Comparison.INCOTERM, Incoterm.CIF, "FOB")

    def test_a_line_inherits_the_documents_currency(self) -> None:
        """A quote states its currency once in a header. An extractor that puts it
        on the document and not on every line is not wrong about the lines."""
        truth = truth_quote(PARACETAMOL)
        predicted = QuoteDocument(currency="USD", lines=[perfect_line(PARACETAMOL, currency=None)])
        score = score_extraction(predicted, truth)

        assert score.field_scores["currency"].exact == 1
        assert score.field_scores["currency"].missed == 0

    def test_inheriting_a_currency_the_document_never_states_is_a_hallucination(self) -> None:
        """When the corpus drops the currency it drops it everywhere (the header
        included), so a currency from anywhere is invented."""
        truth = truth_quote(truth_line(1, currency=None), currency=None)
        predicted = QuoteDocument(currency="EUR", lines=[perfect_line(PARACETAMOL, currency=None)])
        score = score_extraction(predicted, truth)

        assert score.field_scores["currency"].truth_null == 1
        assert score.field_scores["currency"].hallucinated == 1


# ------------------------------------------------------------- the real corpus


class TestAgainstTheCommittedCorpus:
    def test_ground_truth_records_load_from_the_manifest(self) -> None:
        quotes = load_truth()
        assert len(quotes) == 120
        assert sum(1 for quote in quotes if quote.split == "train") == 90
        assert sum(1 for quote in quotes if quote.split == "holdout") == 30
        assert all(quote.lines for quote in quotes)

    def test_a_perfect_extractor_scores_one_on_every_training_quote(self) -> None:
        """End to end on the committed corpus: the ground truth is scoreable as
        it stands, and the alignment does not trip over real product names."""
        quotes = [quote for quote in load_truth() if quote.split == "train"]
        scores = [
            score_extraction(perfect_document(quote), quote, quote_id=quote.quote_id)
            for quote in quotes
        ]
        imperfect = [score.quote_id for score in scores if score.precision != 1.0]
        assert imperfect == []

        totals = CorpusScore.from_scores(scores)
        assert totals.quotes == 90
        assert totals.precision == 1.0
        assert totals.recall == 1.0
        assert totals.hallucination_rate == 0.0
        assert totals.spurious_lines == 0
        assert totals.missed_lines == 0
        # The corpus plants missing fields, so there must be truth-null cells for
        # the hallucination rate to mean anything at all.
        assert totals.truth_null_values > 0

    def test_the_generators_own_type_satisfies_the_truth_protocol(self) -> None:
        """``score_extraction`` is typed against a structural protocol so that a
        manifest-rebuilt record works too. Both must actually score."""
        manifest_quote = next(quote for quote in load_truth() if quote.split == "train")
        generator_quote = truth_quote(PARACETAMOL, AMOXICILLIN)

        assert isinstance(manifest_quote, ManifestTruthQuote)
        assert score_extraction(perfect_document(manifest_quote), manifest_quote).precision == 1.0
        assert score_extraction(perfect_document(generator_quote), generator_quote).precision == 1.0


# ------------------------------------------------------------------------- CLI


def _predictions_payload(split: str, *, degrade: bool = False) -> dict[str, Any]:
    documents: dict[str, Any] = {}
    for quote in load_truth():
        if quote.split != split:
            continue
        document = perfect_document(quote)
        if degrade and not documents:
            document = QuoteDocument(
                quote_ref=document.quote_ref,
                currency=document.currency,
                lines=document.lines[1:],
            )
        documents[quote.quote_id] = json.loads(document.model_dump_json())
    return {"split": split, "predictions": documents}


class TestTheHoldoutGuard:
    def test_commit_on_the_holdout_split_is_refused(self, tmp_path: Path) -> None:
        predictions = tmp_path / "holdout.json"
        predictions.write_text(json.dumps(_predictions_payload("holdout")), encoding="utf-8")
        baseline = tmp_path / "extraction.json"

        code = main(
            [
                "--split",
                "holdout",
                "--commit",
                "--predictions",
                str(predictions),
                "--baseline",
                str(baseline),
            ]
        )

        assert code == 2
        assert not baseline.exists()

    def test_the_writer_refuses_a_holdout_baseline_even_when_called_directly(
        self, tmp_path: Path
    ) -> None:
        """The guard is in the only function that writes the file, not only in the
        argument parsing, so there is no path around it."""
        baseline = tmp_path / "extraction.json"
        with pytest.raises(HoldoutCommitRefusedError):
            write_baseline(baseline, {"split": "train"}, split="holdout")
        assert not baseline.exists()

    def test_ensure_committable_names_the_reason(self) -> None:
        with pytest.raises(HoldoutCommitRefusedError, match="spent once"):
            ensure_committable("holdout")
        ensure_committable("train")

    def test_scoring_the_holdout_without_committing_is_allowed_but_warned(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        predictions = tmp_path / "holdout.json"
        predictions.write_text(json.dumps(_predictions_payload("holdout")), encoding="utf-8")

        code = main(["--split", "holdout", "--predictions", str(predictions)])

        assert code == 0
        assert "spent once" in capsys.readouterr().err


class TestCLI:
    def test_a_committed_train_baseline_carries_the_numbers(self, tmp_path: Path) -> None:
        predictions = tmp_path / "train.json"
        predictions.write_text(json.dumps(_predictions_payload("train")), encoding="utf-8")
        baseline = tmp_path / "baselines" / "extraction.json"

        code = main(
            [
                "--split",
                "train",
                "--commit",
                "--predictions",
                str(predictions),
                "--baseline",
                str(baseline),
            ]
        )

        assert code == 0
        document = json.loads(baseline.read_text(encoding="utf-8"))
        assert document["split"] == "train"
        assert document["quotes"] == 90
        assert document["overall"]["precision"] == 1.0
        assert document["overall"]["recall"] == 1.0
        assert document["numeric_tolerance"] == "0.001"
        assert [field["field"] for field in document["fields"]] == list(FIELD_NAMES)
        assert len(document["per_quote"]) == 90

    def test_the_table_and_summary_are_printed(
        self, tmp_path: Path, capsys: pytest.CaptureFixture[str]
    ) -> None:
        predictions = tmp_path / "train.json"
        predictions.write_text(json.dumps(_predictions_payload("train")), encoding="utf-8")

        assert main(["--split", "train", "--predictions", str(predictions)]) == 0

        out = capsys.readouterr().out
        assert "halluc%" in out
        assert "hallucination rate" in out
        for name in FIELD_NAMES:
            assert name in out

    def test_a_gap_in_the_predictions_fails_rather_than_scoring_a_subset(
        self, tmp_path: Path
    ) -> None:
        payload = _predictions_payload("train")
        payload["predictions"].pop(next(iter(payload["predictions"])))
        predictions = tmp_path / "train.json"
        predictions.write_text(json.dumps(payload), encoding="utf-8")

        assert main(["--split", "train", "--predictions", str(predictions)]) == 2

        with pytest.raises(IncompletePredictionsError):
            score_split(
                load_truth(),
                parse_predictions(payload),
                split="train",
            )

    def test_a_partial_run_may_be_scored_but_never_committed(self, tmp_path: Path) -> None:
        payload = _predictions_payload("train")
        payload["predictions"].pop(next(iter(payload["predictions"])))
        predictions = tmp_path / "train.json"
        predictions.write_text(json.dumps(payload), encoding="utf-8")
        baseline = tmp_path / "extraction.json"

        assert main(["--split", "train", "--allow-partial", "--predictions", str(predictions)]) == 0
        code = main(
            [
                "--split",
                "train",
                "--allow-partial",
                "--commit",
                "--predictions",
                str(predictions),
                "--baseline",
                str(baseline),
            ]
        )
        assert code == 2
        assert not baseline.exists()

    def test_a_missing_predictions_file_is_an_error_not_an_empty_score(
        self, tmp_path: Path
    ) -> None:
        assert main(["--split", "train", "--predictions", str(tmp_path / "nope.json")]) == 2

    def test_predictions_are_accepted_in_all_three_shapes(self) -> None:
        document = json.loads(perfect_document(truth_quote(PARACETAMOL)).model_dump_json())
        wrapped = parse_predictions({"predictions": {"abc": document}})
        bare = parse_predictions({"abc": document})
        listed = parse_predictions([{"quote_id": "abc", "document": document}])

        assert wrapped == bare == listed
        assert wrapped["abc"].lines[0].unit_price == Decimal("0.0125")

    def test_a_degraded_run_scores_below_a_perfect_one(self, tmp_path: Path) -> None:
        perfect = score_split(
            load_truth(), parse_predictions(_predictions_payload("train")), split="train"
        )[0]
        degraded = score_split(
            load_truth(),
            parse_predictions(_predictions_payload("train", degrade=True)),
            split="train",
        )[0]

        assert perfect.recall == 1.0
        assert degraded.recall is not None and degraded.recall < 1.0
        assert degraded.missed_lines == 1
        assert degraded.precision == 1.0  # dropping a line costs recall, never precision

    def test_the_corpus_root_default_points_at_the_committed_corpus(self) -> None:
        assert (DEFAULT_CORPUS_ROOT / "manifest.json").exists()

    def test_the_field_table_marks_an_absent_denominator_rather_than_faking_it(self) -> None:
        truth = truth_quote(PARACETAMOL)
        table = format_field_table(score_extraction(perfect_document(truth), truth))
        assert "—" in table

    def test_the_baseline_document_has_no_timestamp(self) -> None:
        """The file must change when the numbers change and at no other time."""
        truth = truth_quote(PARACETAMOL)
        score = score_extraction(perfect_document(truth), truth, quote_id="abc")
        document = baseline_document(
            CorpusScore.from_scores([score]), [score], split="train", min_similarity=0.75
        )
        serialised = json.dumps(document)
        assert "timestamp" not in serialised
        assert "generated_at" not in serialised

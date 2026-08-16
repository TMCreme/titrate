"""Provenance confidence scoring (spec §7.1, §7.3, plan.md Prompt 18, pure half).

The claim under test is spec §7's: a confidence is a *fact about how a value was
obtained*, never the model's opinion of itself. So every assertion here is on a
literal from the spec table, and the types are asserted as well as the values — a
``float`` scoring 0.9199999999999999 would satisfy a value-only test and still be
wrong, because the number is persisted into ``numeric(4,3)`` and compared against
a routing threshold.

Hand-built objects only: no fixtures, no database, no mocks (AGENT_CONTRACT §7).
``MatchResult`` (seam I4) is owned by the matching agent in this same wave, so the
table-driven tests build the exact frozen dataclass the seam specifies rather than
importing it — carrying the *real* ``MatchTier`` from ``domain/enums.py``, which is
the stronger test anyway: it proves the scorer reads the persisted enum and not a
copy. One test at the end imports the real ``MatchResult`` when it exists and
asserts the two score identically, which is where a drift between seam and scorer
would surface.
"""

from __future__ import annotations

import ast
import inspect
import json
import pathlib
from dataclasses import dataclass
from decimal import Decimal
from typing import Any, get_args
from uuid import UUID, uuid4

import pytest

from titrate.decision.confidence import (
    ALL_LINE_FIELDS,
    CONFIDENCE_EXPONENT,
    CONSENSUS_DISAGREEMENT_CONFIDENCE,
    DEFAULT_AUTO_ACCEPT_MIN,
    DEFAULT_REQUIRED_FIELDS,
    EMBEDDING_BASE,
    EXACT_SCORE,
    FUZZY_BASE,
    KNOWN_TIERS,
    LLM_SCORE,
    NONE_SCORE,
    OPTIONAL_LINE_FIELDS,
    OUTSTANDING,
    PROVENANCE_SCORES,
    SIMILARITY_WEIGHT,
    ConsensusOutcome,
    FieldScore,
    MatchLike,
    Outstanding,
    field_confidence,
    line_confidence,
    match_confidence,
)
from titrate.domain.enums import MatchTier

# --------------------------------------------------------------------- test doubles


@dataclass(frozen=True)
class MatchResult:
    """Seam I4 (AGENT_CONTRACT §2), field for field, built by hand."""

    product_id: UUID | None
    tier: MatchTier
    similarity: float
    candidates_considered: int


def match(tier: MatchTier, similarity: float = 0.0, *, considered: int = 5) -> MatchResult:
    return MatchResult(
        product_id=None if tier is MatchTier.NONE else uuid4(),
        tier=tier,
        similarity=similarity,
        candidates_considered=considered,
    )


def verbatim_line(*names: str) -> dict[str, FieldScore]:
    """Every named field found verbatim — the all-clear baseline to perturb."""
    return {name: field_confidence("verbatim") for name in names}


ALL_REQUIRED_VERBATIM = verbatim_line(*sorted(DEFAULT_REQUIRED_FIELDS))


# ------------------------------------------------------------- §7.1 the tier vocabulary


def test_the_scorer_knows_exactly_the_five_persisted_tiers() -> None:
    # A sixth tier scored by accident would write a row ck_quote_line_match_tier_allowed
    # rejects; a missing one would score None and silently clear every threshold.
    assert sorted(KNOWN_TIERS) == sorted(member.value for member in MatchTier)
    assert sorted(KNOWN_TIERS) == ["embedding", "exact", "fuzzy", "llm", "none"]


@pytest.mark.parametrize("tier", list(MatchTier))
def test_every_declared_tier_scores_rather_than_raising(tier: MatchTier) -> None:
    assert isinstance(match_confidence(match(tier, 0.9)), Decimal)


def test_an_unknown_tier_is_refused_rather_than_scored_zero() -> None:
    with pytest.raises(ValueError, match="unknown match tier"):
        match_confidence(match("telepathy", 0.9))  # type: ignore[arg-type]


# ------------------------------------------------------------------ §7.1 the score table


@pytest.mark.parametrize(
    ("tier", "similarity", "expected"),
    [
        # exact: a normalised tuple match against the catalogue is not a guess.
        (MatchTier.EXACT, 0.0, Decimal("1.00")),
        (MatchTier.EXACT, 1.0, Decimal("1.00")),
        # fuzzy: 0.70 + 0.25 * similarity
        (MatchTier.FUZZY, 0.0, Decimal("0.70")),
        (MatchTier.FUZZY, 0.5, Decimal("0.825")),
        (MatchTier.FUZZY, 0.88, Decimal("0.92")),
        (MatchTier.FUZZY, 1.0, Decimal("0.95")),
        # embedding: 0.55 + 0.25 * similarity
        (MatchTier.EMBEDDING, 0.0, Decimal("0.55")),
        (MatchTier.EMBEDDING, 0.5, Decimal("0.675")),
        (MatchTier.EMBEDDING, 0.82, Decimal("0.755")),
        (MatchTier.EMBEDDING, 1.0, Decimal("0.80")),
        # llm: fixed, because "the model picked one from a shortlist" carries no
        # similarity to scale by.
        (MatchTier.LLM, 0.0, Decimal("0.60")),
        (MatchTier.LLM, 0.99, Decimal("0.60")),
        # none: nothing above the floor.
        (MatchTier.NONE, 0.0, Decimal("0.00")),
        (MatchTier.NONE, 0.99, Decimal("0.00")),
    ],
)
def test_match_confidence_scores_the_spec_table_exactly(
    tier: MatchTier, similarity: float, expected: Decimal
) -> None:
    assert match_confidence(match(tier, similarity)) == expected


def test_similarity_is_ignored_by_the_tiers_that_do_not_scale_with_it() -> None:
    for tier in (MatchTier.EXACT, MatchTier.LLM, MatchTier.NONE):
        assert match_confidence(match(tier, 0.0)) == match_confidence(match(tier, 1.0))


def test_the_constants_are_the_spec_table_and_not_a_paraphrase_of_it() -> None:
    assert (
        Decimal("1.00"),
        Decimal("0.70"),
        Decimal("0.55"),
        Decimal("0.25"),
        Decimal("0.60"),
        Decimal("0.00"),
    ) == (EXACT_SCORE, FUZZY_BASE, EMBEDDING_BASE, SIMILARITY_WEIGHT, LLM_SCORE, NONE_SCORE)


def test_the_two_scaling_tiers_share_a_slope_and_differ_only_by_their_base() -> None:
    for similarity in (0.0, 0.5, 0.879, 0.9, 1.0):
        gap = match_confidence(match(MatchTier.FUZZY, similarity)) - match_confidence(
            match(MatchTier.EMBEDDING, similarity)
        )
        assert gap == Decimal("0.15")


def test_no_embedding_or_llm_match_can_ever_auto_accept_a_line_on_its_own() -> None:
    # Structural, and worth pinning: the embedding band tops out at 0.80 and the
    # LLM tier is fixed at 0.60, both below auto_accept_min. A line resolved by
    # either tier always reaches a human, however good the rest of it is.
    assert match_confidence(match(MatchTier.EMBEDDING, 1.0)) < DEFAULT_AUTO_ACCEPT_MIN
    assert match_confidence(match(MatchTier.LLM, 1.0)) < DEFAULT_AUTO_ACCEPT_MIN
    perfect_fields = line_confidence(
        match_confidence(match(MatchTier.EMBEDDING, 1.0)), ALL_REQUIRED_VERBATIM
    )
    assert perfect_fields.clears(DEFAULT_AUTO_ACCEPT_MIN) is False


# ----------------------------------------------------------- §7.1 boundary: the thresholds


def test_a_fuzzy_match_at_exactly_the_threshold_and_one_a_hair_below() -> None:
    # config/default.yaml confidence.fuzzy_threshold = 0.88. Whether 0.879 is a
    # match at all is the cascade's decision, not this function's — but if one is
    # handed over, it must not round up onto the accepted case's number.
    assert match_confidence(match(MatchTier.FUZZY, 0.88)) == Decimal("0.920")
    assert match_confidence(match(MatchTier.FUZZY, 0.879)) == Decimal("0.919")
    assert match_confidence(match(MatchTier.FUZZY, 0.879)) < match_confidence(
        match(MatchTier.FUZZY, 0.88)
    )


def test_an_embedding_match_at_exactly_the_threshold_and_one_a_hair_below() -> None:
    # confidence.embedding_threshold = 0.82.
    assert match_confidence(match(MatchTier.EMBEDDING, 0.82)) == Decimal("0.755")
    assert match_confidence(match(MatchTier.EMBEDDING, 0.819)) == Decimal("0.754")
    assert match_confidence(match(MatchTier.EMBEDDING, 0.819)) < Decimal("0.755")


def test_a_confidence_is_never_rounded_up() -> None:
    # 0.70 + 0.25*0.879 is exactly 0.91975. Half-up would persist 0.920 and hand
    # the line a certainty nobody computed; the scale rounds toward zero for that
    # reason, so the stored number is always <= the number the spec formula gives.
    assert Decimal("0.70") + Decimal("0.25") * Decimal("0.879") == Decimal("0.91975")
    assert match_confidence(match(MatchTier.FUZZY, 0.879)) == Decimal("0.919")
    assert match_confidence(match(MatchTier.EMBEDDING, 0.81)) == Decimal("0.752")


def test_neither_scaling_tier_can_reach_certainty() -> None:
    # Only an exact catalogue tuple match is allowed to score 1.00.
    assert match_confidence(match(MatchTier.FUZZY, 1.0)) < EXACT_SCORE
    assert match_confidence(match(MatchTier.EMBEDDING, 1.0)) < EXACT_SCORE


@pytest.mark.parametrize("similarity", [-0.01, 1.01, 2.0, -1.0, 88.0])
def test_a_similarity_outside_the_normalised_range_is_refused(similarity: float) -> None:
    # Seam I4 says "0.0-1.0, normalised". A raw RapidFuzz 88.0 would otherwise
    # score 22.70 and clear every threshold in the system.
    with pytest.raises(ValueError, match="similarity"):
        match_confidence(match(MatchTier.FUZZY, similarity))


def test_an_out_of_range_similarity_is_refused_even_where_it_is_unused() -> None:
    # EXACT ignores similarity, so a silent pass here would let an unnormalised
    # score travel through the system unnoticed until it hit a tier that reads it.
    with pytest.raises(ValueError, match="similarity"):
        match_confidence(match(MatchTier.EXACT, 88.0))


# ------------------------------------------------------------------- §7.1 no float creeps in


@pytest.mark.parametrize("tier", list(MatchTier))
def test_match_confidence_returns_decimal_at_the_persisted_scale(tier: MatchTier) -> None:
    score = match_confidence(match(tier, 0.879))

    assert type(score) is Decimal
    assert not isinstance(score, float)
    # quote_line.confidence is numeric(4,3); a value the column cannot hold would
    # be rounded by the driver, silently, after every test here had passed.
    assert score.as_tuple().exponent == CONFIDENCE_EXPONENT.as_tuple().exponent == -3


def test_similarity_is_read_through_its_decimal_string_not_its_binary_value() -> None:
    # Decimal(0.1) is 0.1000000000000000055511151231257827021181583404541015625.
    # Decimal(str(0.1)) is 0.1. Only the second can be asserted against a spec table.
    assert match_confidence(match(MatchTier.FUZZY, 0.1)) == Decimal("0.725")
    assert match_confidence(match(MatchTier.FUZZY, 0.1 + 0.2)) == Decimal("0.775")


# ------------------------------------------------------------- §7.3 field-level provenance


@pytest.mark.parametrize(
    ("provenance", "expected"),
    [
        ("verbatim", Decimal("0.95")),
        ("normalised", Decimal("0.90")),
        ("inferred", Decimal("0.60")),
    ],
)
def test_field_confidence_scores_the_spec_table_exactly(provenance: Any, expected: Decimal) -> None:
    score = field_confidence(provenance)

    assert score == expected
    assert type(score) is Decimal
    assert score.as_tuple().exponent == -3


def test_the_provenance_vocabulary_is_exactly_the_three_labels_the_model_emits() -> None:
    assert set(PROVENANCE_SCORES) == {"verbatim", "normalised", "inferred"}


def test_the_provenance_vocabulary_matches_the_extraction_schema_it_reads() -> None:
    # decision/ is L4 and re-declares the Literal rather than importing L3
    # (AGENT_CONTRACT §1). This test is what stops the copy drifting: the moment
    # extraction renames or adds a label, the scorer would stop recognising a real
    # provenance and treat a value it read as a value it never found.
    from titrate.enrichment.extraction.schema import Provenance as ExtractionProvenance

    assert set(get_args(ExtractionProvenance)) == set(PROVENANCE_SCORES)


def test_provenance_ranks_verbatim_above_normalised_above_inferred() -> None:
    assert (
        PROVENANCE_SCORES["verbatim"]
        > PROVENANCE_SCORES["normalised"]
        > PROVENANCE_SCORES["inferred"]
    )


def test_an_unknown_provenance_label_is_refused_rather_than_scored() -> None:
    with pytest.raises(ValueError, match="unknown provenance"):
        field_confidence("guessed")  # type: ignore[arg-type]


# ------------------------------------------------- §7.3 absence is not a low score


def test_an_absent_value_is_outstanding_and_is_not_a_number() -> None:
    # The whole point: 0.0 would be a *score*, indistinguishable from "we read it
    # and it is worthless". OUTSTANDING is a different kind of thing and the type
    # says so, so it cannot be compared against a threshold by accident.
    outcome = field_confidence(None)

    assert outcome is OUTSTANDING
    assert not isinstance(outcome, Decimal)
    assert outcome != Decimal("0.00")
    assert outcome != Decimal("0.0")


def test_outstanding_is_a_singleton_so_identity_is_a_safe_test() -> None:
    assert field_confidence(None) is field_confidence(None)
    assert list(Outstanding) == [OUTSTANDING]
    assert repr(OUTSTANDING) == "OUTSTANDING"


def test_outstanding_cannot_be_ordered_against_a_confidence() -> None:
    with pytest.raises(TypeError):
        min(OUTSTANDING, Decimal("0.85"))  # type: ignore[call-overload]


# ------------------------------------------------------- §3.5 the required / optional split


def test_the_required_set_is_spec_3_5_exactly() -> None:
    assert sorted(DEFAULT_REQUIRED_FIELDS) == [
        "currency",
        "dosage_form",
        "incoterm",
        "inn",
        "pack_size",
        "quantity",
        "shelf_life_months",
        "strength_unit",
        "strength_value",
        "unit_price",
    ]


def test_lead_time_days_is_optional_and_so_is_product_text() -> None:
    # spec §3.5 names lead_time_days optional outright. product_text is optional by
    # omission from the same list, which matters: the Wave 3 baseline scores it at
    # 47.19% against a narrower ground truth (WAVE_3_REPORT §8(d)), so requiring it
    # would route most of the corpus to review over a granularity disagreement.
    assert "lead_time_days" not in DEFAULT_REQUIRED_FIELDS
    assert sorted(OPTIONAL_LINE_FIELDS) == ["lead_time_days", "product_text"]


def test_the_field_vocabulary_is_the_extracted_line_from_seam_i3() -> None:
    from titrate.domain.schemas import ExtractedLine

    assert ExtractedLine.extracted_field_names() == ALL_LINE_FIELDS
    assert DEFAULT_REQUIRED_FIELDS < ALL_LINE_FIELDS
    assert DEFAULT_REQUIRED_FIELDS | OPTIONAL_LINE_FIELDS == ALL_LINE_FIELDS


# --------------------------------------------------------- §7.3 overall is the minimum


def test_a_clean_line_scores_the_weakest_of_its_necessary_parts() -> None:
    result = line_confidence(match_confidence(match(MatchTier.EXACT)), ALL_REQUIRED_VERBATIM)

    assert result.overall == Decimal("0.95")  # every field verbatim; the match is 1.00
    assert result.match == Decimal("1.00")


def test_the_match_confidence_can_itself_be_the_weakest_part() -> None:
    result = line_confidence(match_confidence(match(MatchTier.LLM)), ALL_REQUIRED_VERBATIM)

    assert result.overall == Decimal("0.60")


def test_one_inferred_required_field_drags_the_whole_line_down() -> None:
    fields = dict(ALL_REQUIRED_VERBATIM) | {"unit_price": field_confidence("inferred")}

    result = line_confidence(EXACT_SCORE, fields)

    assert result.overall == Decimal("0.60")
    assert result.fields["unit_price"] == Decimal("0.60")
    assert result.fields["quantity"] == Decimal("0.95")


def test_overall_is_the_minimum_and_not_the_mean() -> None:
    fields = dict(ALL_REQUIRED_VERBATIM) | {"pack_size": field_confidence("inferred")}

    result = line_confidence(EXACT_SCORE, fields)

    mean = sum(result.fields.values(), Decimal("0")) / len(result.fields)
    assert result.overall == Decimal("0.60")
    assert mean > DEFAULT_AUTO_ACCEPT_MIN  # a mean would have auto-accepted this line


def test_a_line_with_no_scored_required_field_is_only_as_good_as_its_match() -> None:
    result = line_confidence(match_confidence(match(MatchTier.FUZZY, 0.88)), {})

    assert result.overall == Decimal("0.920")
    assert result.outstanding == DEFAULT_REQUIRED_FIELDS


# ------------------------------------------------- §7.3 an optional field must not drag


def test_a_worthless_optional_field_does_not_lower_the_overall_score() -> None:
    fields = dict(ALL_REQUIRED_VERBATIM) | {"lead_time_days": field_confidence("inferred")}

    result = line_confidence(EXACT_SCORE, fields)

    assert result.fields["lead_time_days"] == Decimal("0.60")  # still scored, still persisted
    assert result.overall == Decimal("0.95")  # but never counted against the line
    assert result.clears(DEFAULT_AUTO_ACCEPT_MIN)


def test_an_absent_optional_field_is_not_outstanding() -> None:
    # spec §3.5: lead_time_days is "present in the schema, never chased for".
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)

    assert result.outstanding == frozenset()
    assert "lead_time_days" not in result.fields


def test_a_disagreed_optional_field_still_does_not_drag_the_line() -> None:
    fields = dict(ALL_REQUIRED_VERBATIM) | {"lead_time_days": field_confidence("verbatim")}

    result = line_confidence(EXACT_SCORE, fields, {"lead_time_days": ConsensusOutcome.DISAGREED})

    assert result.fields["lead_time_days"] == CONSENSUS_DISAGREEMENT_CONFIDENCE
    assert result.overall == Decimal("0.95")


# ------------------------------------------------------------ §7.3 outstanding vs scored


def test_an_absent_required_field_is_outstanding_rather_than_scored_zero() -> None:
    fields = dict(ALL_REQUIRED_VERBATIM) | {"incoterm": field_confidence(None)}

    result = line_confidence(EXACT_SCORE, fields)

    assert result.outstanding == frozenset({"incoterm"})
    assert "incoterm" not in result.fields
    assert result.overall == Decimal("0.95")  # NOT 0.00 — nothing was read badly


def test_a_missing_key_and_an_explicit_outstanding_mean_the_same_thing() -> None:
    without_key = {k: v for k, v in ALL_REQUIRED_VERBATIM.items() if k != "incoterm"}
    with_sentinel: dict[str, FieldScore] = dict(ALL_REQUIRED_VERBATIM) | {"incoterm": OUTSTANDING}

    assert line_confidence(EXACT_SCORE, without_key) == line_confidence(EXACT_SCORE, with_sentinel)


def test_the_persisted_field_map_carries_only_the_fields_that_were_scored() -> None:
    fields = {
        "unit_price": field_confidence("verbatim"),
        "quantity": field_confidence("normalised"),
        "currency": field_confidence(None),
    }

    result = line_confidence(EXACT_SCORE, fields)

    assert dict(result.fields) == {
        "unit_price": Decimal("0.950"),
        "quantity": Decimal("0.900"),
    }
    assert "currency" in result.outstanding


def test_the_persisted_map_is_json_ready_without_a_float_anywhere() -> None:
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)
    payload = result.as_json()

    assert json.loads(json.dumps(payload)) == payload
    assert all(isinstance(value, str) for value in payload.values())
    # Strings, not floats: 0.95 has no exact binary form, and quote_line.field_confidence
    # is the number a reviewer is shown beside a price.
    assert {Decimal(v) for v in payload.values()} == {Decimal("0.950")}
    assert set(payload) == DEFAULT_REQUIRED_FIELDS


def test_the_result_is_immutable_and_its_maps_cannot_be_edited_by_a_caller() -> None:
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)

    with pytest.raises((AttributeError, TypeError)):
        result.overall = Decimal("1.00")  # type: ignore[misc]
    with pytest.raises(TypeError):
        result.fields["unit_price"] = Decimal("1.00")  # type: ignore[index]


def test_the_caller_cannot_mutate_the_result_through_the_map_it_passed_in() -> None:
    fields: dict[str, FieldScore] = dict(ALL_REQUIRED_VERBATIM)
    result = line_confidence(EXACT_SCORE, fields)

    fields["unit_price"] = Decimal("0.100")

    assert result.fields["unit_price"] == Decimal("0.950")


# ------------------------------------------------------------------- §7.3 consensus


def test_agreement_leaves_a_field_exactly_where_provenance_put_it() -> None:
    # "multiplies confidence by 1.0" — and it must really be 1.0, not a rounding.
    agreed = line_confidence(
        EXACT_SCORE,
        ALL_REQUIRED_VERBATIM,
        {name: ConsensusOutcome.AGREED for name in ("unit_price", "quantity", "strength_value")},
    )
    unchecked = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)

    assert dict(agreed.fields) == dict(unchecked.fields)
    assert agreed.overall == unchecked.overall == Decimal("0.95")


def test_disagreement_clamps_the_field_to_the_forced_review_value() -> None:
    result = line_confidence(
        EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"unit_price": ConsensusOutcome.DISAGREED}
    )

    assert result.fields["unit_price"] == Decimal("0.40")
    assert Decimal("0.40") == CONSENSUS_DISAGREEMENT_CONFIDENCE


def test_a_clamped_field_drags_the_line_below_auto_accept_min() -> None:
    # The clamp is only meaningful if it lands below the routing threshold; that is
    # the entire mechanism by which a disagreement forces a human to look.
    result = line_confidence(
        EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"unit_price": ConsensusOutcome.DISAGREED}
    )

    assert CONSENSUS_DISAGREEMENT_CONFIDENCE < DEFAULT_AUTO_ACCEPT_MIN
    assert result.overall == Decimal("0.40")
    assert result.overall < DEFAULT_AUTO_ACCEPT_MIN
    assert result.clears(DEFAULT_AUTO_ACCEPT_MIN) is False


def test_the_clamp_never_raises_a_confidence() -> None:
    # min(), not assignment: a field already below 0.40 must not be promoted by a
    # disagreement, which is the one direction a clamp must never move a score.
    fields: dict[str, FieldScore] = dict(ALL_REQUIRED_VERBATIM) | {"unit_price": Decimal("0.100")}

    result = line_confidence(EXACT_SCORE, fields, {"unit_price": ConsensusOutcome.DISAGREED})

    assert result.fields["unit_price"] == Decimal("0.100")


def test_consensus_arrives_as_data_and_never_as_a_call() -> None:
    # Requirement 4 and AGENT_CONTRACT §5: the second extraction is impure and lands
    # in the next phase. This module must be scoreable with no client in sight.
    parameters = list(inspect.signature(line_confidence).parameters)

    assert parameters[:3] == ["match_conf", "field_confs", "consensus_results"]


@pytest.mark.parametrize("outcome", list(ConsensusOutcome))
def test_every_consensus_outcome_is_handled(outcome: ConsensusOutcome) -> None:
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"unit_price": outcome})

    assert isinstance(result.overall, Decimal)


def test_an_unavailable_second_opinion_is_neither_corroboration_nor_contradiction() -> None:
    # A consensus call that was skipped, refused, or came back null must not be read
    # as agreement (it corroborates nothing) nor as disagreement (it contradicts
    # nothing). It leaves the provenance score alone, exactly like not checking.
    unavailable = line_confidence(
        EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"unit_price": ConsensusOutcome.UNAVAILABLE}
    )
    unchecked = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)

    assert dict(unavailable.fields) == dict(unchecked.fields)
    assert unavailable.consensus["unit_price"] is ConsensusOutcome.UNAVAILABLE


def test_consensus_on_a_field_with_no_value_leaves_it_outstanding() -> None:
    # A second opinion about a value the first pass never found is a *discovery*,
    # not a corroboration. Scoring it 0.40 would invent a confidence for a field
    # with nothing to be confident about; the chase path already handles it.
    fields: dict[str, FieldScore] = dict(ALL_REQUIRED_VERBATIM) | {"unit_price": OUTSTANDING}

    result = line_confidence(EXACT_SCORE, fields, {"unit_price": ConsensusOutcome.DISAGREED})

    assert "unit_price" in result.outstanding
    assert "unit_price" not in result.fields
    assert result.overall == Decimal("0.95")


@pytest.mark.parametrize("name", ["unit_price", "quantity", "strength_value"])
def test_each_configured_consensus_field_can_force_a_line_into_review(name: str) -> None:
    # config/default.yaml confidence.consensus_fields, named here so a config change
    # that adds a fourth is caught by a test rather than by a KeyError in the pipeline.
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM, {name: ConsensusOutcome.DISAGREED})

    assert result.fields[name] == Decimal("0.40")
    assert result.overall == Decimal("0.40")
    assert result.clears(DEFAULT_AUTO_ACCEPT_MIN) is False


def test_consensus_is_recorded_on_the_result_for_the_review_ui() -> None:
    result = line_confidence(
        EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"quantity": ConsensusOutcome.DISAGREED}
    )

    assert dict(result.consensus) == {"quantity": ConsensusOutcome.DISAGREED}


# ----------------------------------------------------------------- input validation


def test_a_float_match_confidence_is_refused_at_the_door() -> None:
    with pytest.raises(TypeError, match="Decimal"):
        line_confidence(0.95, ALL_REQUIRED_VERBATIM)  # type: ignore[arg-type]


def test_a_float_field_confidence_is_refused_at_the_door() -> None:
    fields: dict[str, Any] = dict(ALL_REQUIRED_VERBATIM) | {"unit_price": 0.95}

    with pytest.raises(TypeError, match="Decimal"):
        line_confidence(EXACT_SCORE, fields)


@pytest.mark.parametrize("value", [Decimal("-0.001"), Decimal("1.001"), Decimal("2")])
def test_a_confidence_outside_the_unit_interval_is_refused(value: Decimal) -> None:
    with pytest.raises(ValueError, match="between 0 and 1"):
        line_confidence(value, ALL_REQUIRED_VERBATIM)


def test_a_field_confidence_outside_the_unit_interval_is_refused() -> None:
    fields: dict[str, FieldScore] = dict(ALL_REQUIRED_VERBATIM) | {"unit_price": Decimal("1.500")}

    with pytest.raises(ValueError, match="between 0 and 1"):
        line_confidence(EXACT_SCORE, fields)


def test_a_field_name_outside_the_extracted_vocabulary_is_refused() -> None:
    with pytest.raises(ValueError, match="not a line field"):
        line_confidence(EXACT_SCORE, {"unit_prices": field_confidence("verbatim")})


def test_a_consensus_result_for_a_field_that_is_not_a_line_field_is_refused() -> None:
    with pytest.raises(ValueError, match="not a line field"):
        line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM, {"unti_price": ConsensusOutcome.AGREED})


def test_a_required_set_outside_the_vocabulary_is_refused() -> None:
    with pytest.raises(ValueError, match="not a line field"):
        line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM, required_fields=frozenset({"vat_rate"}))


def test_the_required_set_is_a_parameter_so_config_can_move_it() -> None:
    # spec §3.5 opens with "Configurable"; decision/ is pure and may not read
    # settings, so a caller holding config passes its own set in (the policy.py idiom).
    fields = dict(ALL_REQUIRED_VERBATIM) | {"lead_time_days": field_confidence("inferred")}

    tightened = line_confidence(
        EXACT_SCORE, fields, required_fields=DEFAULT_REQUIRED_FIELDS | {"lead_time_days"}
    )

    assert tightened.overall == Decimal("0.60")


# ------------------------------------------------------------------- routing threshold


def test_clears_is_inclusive_at_the_threshold() -> None:
    # spec §7.4: auto_accept_min 0.85 and review_below 0.85 are one number, so a line
    # sitting exactly on it must not fall into both buckets. Fuzzy at 0.60 is 0.850.
    on_the_line = line_confidence(
        match_confidence(match(MatchTier.FUZZY, 0.6)), ALL_REQUIRED_VERBATIM
    )

    assert on_the_line.overall == Decimal("0.850")
    assert on_the_line.clears(Decimal("0.85")) is True
    assert on_the_line.clears(Decimal("0.851")) is False


def test_the_auto_accept_default_mirrors_the_shipped_config() -> None:
    assert Decimal("0.85") == DEFAULT_AUTO_ACCEPT_MIN


def test_a_float_threshold_is_refused_by_clears() -> None:
    result = line_confidence(EXACT_SCORE, ALL_REQUIRED_VERBATIM)

    with pytest.raises(TypeError, match="Decimal"):
        result.clears(0.85)  # type: ignore[arg-type]


def test_normalised_provenance_still_auto_accepts_but_inferred_never_does() -> None:
    normalised = line_confidence(
        EXACT_SCORE, {n: field_confidence("normalised") for n in DEFAULT_REQUIRED_FIELDS}
    )
    inferred = line_confidence(
        EXACT_SCORE, {n: field_confidence("inferred") for n in DEFAULT_REQUIRED_FIELDS}
    )

    assert normalised.clears(DEFAULT_AUTO_ACCEPT_MIN) is True  # 0.900
    assert inferred.clears(DEFAULT_AUTO_ACCEPT_MIN) is False  # 0.600


# ----------------------------------------------------- seam I4: the real MatchResult


def test_the_real_match_result_scores_identically_to_the_hand_built_double() -> None:
    # Seam I4 is owned by the matching agent in this same wave, so this is skipped
    # until the file lands and becomes a live assertion the moment it does. It is
    # the one test here that would catch the scorer and the seam drifting apart.
    types = pytest.importorskip("titrate.enrichment.matching.types")

    assert types.MatchTier is MatchTier  # aliased, never redeclared
    for tier, similarity in (
        (MatchTier.EXACT, 1.0),
        (MatchTier.FUZZY, 0.88),
        (MatchTier.EMBEDDING, 0.82),
        (MatchTier.LLM, 0.0),
    ):
        real = types.MatchResult(
            product_id=uuid4(), tier=tier, similarity=similarity, candidates_considered=5
        )
        assert isinstance(real, MatchLike)
        assert match_confidence(real) == match_confidence(match(tier, similarity))

    assert match_confidence(types.MatchResult.unmatched(11)) == Decimal("0.000")


# ---------------------------------------------------------------- purity of the module


def test_the_module_imports_nothing_impure() -> None:
    import titrate.decision.confidence as module

    source = pathlib.Path(module.__file__ or "").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported = {
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    } | {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }

    assert not any(name.startswith("titrate.infra") for name in imported)
    assert not any(name.startswith("titrate.enrichment") for name in imported)
    assert not any(name.startswith("titrate.orchestration") for name in imported)
    assert {"datetime", "time", "random", "sqlalchemy", "anthropic"}.isdisjoint(imported)


def test_scoring_is_deterministic_and_repeatable() -> None:
    def score() -> object:
        return line_confidence(
            match_confidence(match(MatchTier.FUZZY, 0.913)),
            ALL_REQUIRED_VERBATIM,
            {"unit_price": ConsensusOutcome.AGREED},
        )

    first, second = score(), score()

    assert first == second
    assert first.as_json() == second.as_json()  # type: ignore[attr-defined]

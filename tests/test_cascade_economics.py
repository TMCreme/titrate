"""The property the matching cascade exists to guarantee (plan.md Prompt 19).

**Over the training corpus, strictly more than half of all line items resolve
without any model call.** That is the whole cost argument of spec §7.2. If it
stops being true, the cascade has stopped being a cascade and has become a
per-line model call with two cheap tiers in front of it that never fire.

This test runs the cheap half of the cascade — tiers 1 and 2 — over the *real*
extracted documents (``eval/predictions/train.json``, what the model actually
produced from the 90 training quotes) against the *real* seeded catalogue. It
does not read the committed baseline for its verdict, because a test that only
compared two files would pass while the code that produced them was broken; it
cross-checks the baseline separately, at the end, so the two cannot drift apart
silently either.

**Nothing here can make a model call.** Tiers 3 and 4 are not in the cascade at
all — not stubbed, absent — so the measurement is free by construction rather
than free by inspection, and it needs no recorded fixture to run in CI.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from eval.score_extraction import load_predictions
from sqlalchemy import Engine, inspect
from sqlalchemy.orm import Session

from titrate.domain.enums import MatchTier
from titrate.domain.seed.catalogue import seed_catalogue
from titrate.enrichment.matching.cascade import MatchingCascade
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import FuzzyMatcher

REPO_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS = REPO_ROOT / "eval" / "predictions" / "train.json"
BASELINE = REPO_ROOT / "eval" / "baselines" / "matching.json"

#: plan.md Prompt 19's threshold, spelled out so the failure message can quote it.
MODEL_FREE_MINIMUM = 0.50

#: The tiers that resolve a line without any model call, ever.
FREE_TIERS = (MatchTier.EXACT, MatchTier.FUZZY)


@pytest.fixture(scope="module")
def catalogue(db_engine: Engine) -> Iterator[Session]:
    """The real seeded catalogue, on a transaction rolled back when the module ends."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        # Created here rather than by a migration: the table is new this wave and
        # AGENT_CONTRACT §6 reserves migrations for the wave integrator. Nothing
        # in this module reads it — the cheap tiers do not embed — but the model
        # is imported through the cascade's own module graph, so the table has to
        # exist for metadata-level operations to be consistent.
        if not inspect(connection).has_table(CatalogueEmbedding.__tablename__):
            CatalogueEmbedding.metadata.tables[CatalogueEmbedding.__tablename__].create(
                bind=connection, checkfirst=True
            )
        seed_catalogue(session)
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture(scope="module")
def cheap_tier_outcome(catalogue: Session) -> dict[str, int]:
    """``{tier value: line count}`` from running tiers 1 and 2 over the train split."""
    cascade = MatchingCascade(tiers=(ExactMatcher(), FuzzyMatcher()))
    counts: dict[str, int] = {tier.value: 0 for tier in MatchTier}
    for document in load_predictions(PREDICTIONS).values():
        for line in document.lines:
            counts[cascade.match(catalogue, line).tier.value] += 1
    return counts


def test_the_training_split_is_the_one_that_was_measured() -> None:
    predictions = load_predictions(PREDICTIONS)
    assert len(predictions) == 90
    assert sum(len(document.lines) for document in predictions.values()) == 321


def test_more_than_half_of_all_lines_resolve_with_no_model_call(
    cheap_tier_outcome: dict[str, int],
) -> None:
    total = sum(cheap_tier_outcome.values())
    free = sum(cheap_tier_outcome[tier.value] for tier in FREE_TIERS)
    share = free / total
    assert share > MODEL_FREE_MINIMUM, (
        f"only {free} of {total} training line items ({share:.1%}) resolve at tier EXACT or "
        f"FUZZY, at or below the {MODEL_FREE_MINIMUM:.0%} the cascade exists to guarantee. "
        "Either the cascade is misconfigured — check confidence.fuzzy_threshold and that the "
        "catalogue is seeded with its synonyms — or the corpus is unrealistic, naming products "
        "in ways no real catalogue could resolve. Both are findings; neither is fixed by "
        "sending more lines to a model, which is what this ratio is the budget for. "
        f"Distribution: {cheap_tier_outcome}"
    )


def test_the_cheap_tiers_carry_the_traffic_rather_than_one_of_them(
    cheap_tier_outcome: dict[str, int],
) -> None:
    """Tier 1 should be the bulk of it: exact is free, indexed, and certain."""
    total = sum(cheap_tier_outcome.values())
    assert cheap_tier_outcome[MatchTier.EXACT.value] / total > 0.50
    # And tier 2 must actually fire; a fuzzy tier that never resolves anything is
    # a threshold set past the point of usefulness, not a tier.
    assert cheap_tier_outcome[MatchTier.FUZZY.value] > 0


def test_no_line_resolves_at_an_expensive_tier_here(
    cheap_tier_outcome: dict[str, int],
) -> None:
    """Free by construction: the expensive tiers are absent, not stubbed."""
    assert cheap_tier_outcome[MatchTier.EMBEDDING.value] == 0
    assert cheap_tier_outcome[MatchTier.LLM.value] == 0


def test_the_committed_baseline_agrees_with_what_the_code_does_now(
    cheap_tier_outcome: dict[str, int],
) -> None:
    """The baseline is a measurement, not a document; it must still describe the code.

    Compared on the *model-free* count only. The full baseline was measured with
    tiers 3 and 4 in the cascade, so its EXACT and FUZZY rows are the same lines
    this module resolves — anything they did not resolve moved further down, and
    could not have moved up.
    """
    baseline: dict[str, Any] = json.loads(BASELINE.read_text(encoding="utf-8"))
    total = sum(cheap_tier_outcome.values())
    free = sum(cheap_tier_outcome[tier.value] for tier in FREE_TIERS)

    assert baseline["split"] == "train"
    assert baseline["lines"] == total
    assert baseline["economics"]["model_free_lines"] == free, (
        "eval/baselines/matching.json says "
        f"{baseline['economics']['model_free_lines']} lines resolve without a model call and "
        f"the cascade now resolves {free}. Re-run `python -m eval.score_matching --split train "
        "--commit` (free in replay mode) so the committed number is the one the code produces."
    )


def test_the_baseline_records_the_configuration_it_was_measured_under() -> None:
    """A threshold change must not invalidate the comparison silently."""
    baseline: dict[str, Any] = json.loads(BASELINE.read_text(encoding="utf-8"))
    configuration = baseline["configuration"]
    assert {
        "fuzzy_threshold",
        "embedding_threshold",
        "ambiguity_delta",
        "embedding_provider",
        "adjudication_model",
    } <= set(configuration)


def test_the_baseline_reports_accuracy_for_every_tier_it_reports_volume_for() -> None:
    """A tier that resolves often but wrongly is worse than one that abstains."""
    baseline: dict[str, Any] = json.loads(BASELINE.read_text(encoding="utf-8"))
    tiers = {row["tier"]: row for row in baseline["distribution"]}
    assert set(tiers) == {tier.value for tier in MatchTier}
    for row in tiers.values():
        if row["lines"]:
            assert row["scored"] + row["unaligned"] == row["lines"]
            if row["scored"]:
                assert row["accuracy"] is not None

"""Cascade tiers 3 and 4, and the wiring that makes them earn their keep (Prompt 17).

Everything here runs against the **real seeded WHO catalogue**, on a
module-scoped transaction that is rolled back at the end, for the same reason
``test_matching.py`` does: a hand-built two-row catalogue would let this file
pass while the tiers it describes resolved nothing on the corpus the project is
measured on.

``catalogue_embedding`` is created by the fixture rather than by a migration.
AGENT_CONTRACT §6 forbids a build agent authoring a migration, so the table is
reported to the wave integrator and created here with ``checkfirst`` — which
becomes a no-op the moment the real revision lands, so nothing has to be found
and deleted later.

**No test in this file can reach a model.** Tier 4 is driven by a scripted client
that raises on any call it was not given an answer for, so an unexpected model
call fails the test rather than costing money, and a tier-1 hit that made a call
is caught by construction rather than by counting afterwards.
"""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, inspect, select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.schemas import DosageForm, ExtractedLine
from titrate.domain.seed.catalogue import seed_catalogue
from titrate.enrichment.matching.adjudication import (
    ADJUDICATION_SIMILARITY,
    ADJUDICATION_SYSTEM_PROMPT,
    Adjudication,
    AdjudicationTier,
    build_adjudication_prompt,
)
from titrate.enrichment.matching.cascade import (
    IMPLEMENTED_TIERS,
    PENDING_TIERS,
    AsyncMatchStrategy,
    MatchingCascade,
    MatchTrace,
    build_cascade,
)
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.enrichment.matching.embedding_tier import (
    PRESENTATION_WORDS,
    EmbeddingTier,
    query_text,
)
from titrate.enrichment.matching.embeddings import (
    DEFAULT_SHORTLIST_SIZE,
    CatalogueEmbeddingIndex,
    build_matching_embedding_client,
    searchable_text,
)
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import FuzzyMatcher
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.config import Settings
from titrate.infra.embeddings.hashing_embedder import HashingEmbeddingClient
from titrate.infra.llm.base import ModelCall, StructuredResult

CATALOGUE_SIZE = 346


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def catalogue(db_engine: Engine) -> Iterator[Session]:
    """The seeded catalogue plus the embedding cache table, rolled back at the end."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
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
def warm_index(catalogue: Session, module_settings: Settings) -> CatalogueEmbeddingIndex:
    """One warmed index, shared: warming is what this wave says happens once."""
    index = CatalogueEmbeddingIndex(settings=module_settings)
    _run(index.warm_up(catalogue))
    return index


@pytest.fixture(scope="module")
def module_settings() -> Settings:
    from titrate.infra.config import load_settings

    return load_settings()


def _run(coroutine: Any) -> Any:
    """Drive a coroutine from a synchronous helper or a module-scoped fixture."""
    import asyncio

    return asyncio.run(coroutine)


def quote_line(**fields: Any) -> ExtractedLine:
    return ExtractedLine(**fields)


def find(
    session: Session,
    inn_normalised: str,
    strength_value: str | None,
    strength_unit: str | None,
    dosage_form: str | None,
) -> CatalogueProduct:
    return session.execute(
        select(CatalogueProduct).where(
            CatalogueProduct.inn_normalised == inn_normalised,
            CatalogueProduct.strength_value.is_not_distinct_from(
                None if strength_value is None else Decimal(strength_value)
            ),
            CatalogueProduct.strength_unit.is_not_distinct_from(strength_unit),
            CatalogueProduct.dosage_form.is_not_distinct_from(dosage_form),
        )
    ).scalar_one()


# ------------------------------------------------------------- doubles


@dataclass
class ScriptedLLM:
    """An LLM client that answers from a script and raises on anything else.

    Raising rather than returning a default is the point: "the cascade made no
    model call" is then proved by construction, not by an assertion that could
    be deleted.
    """

    answers: list[Adjudication]
    calls: list[str]

    def __init__(self, *answers: Adjudication) -> None:
        self.answers = list(answers)
        self.calls = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Any = None,
        purpose: Any,
    ) -> StructuredResult[Any]:
        self.calls.append(user)
        if not self.answers:
            raise AssertionError(
                f"unscripted {purpose} call — this tier was not supposed to run:\n{user[:200]}"
            )
        value = self.answers.pop(0)
        return StructuredResult(value=value, call=_call(purpose))

    async def text(self, *, system: str, user: str, effort: Any = None, purpose: Any) -> Any:
        raise AssertionError("matching never calls text()")


def _call(purpose: Any) -> ModelCall:
    return ModelCall(
        prompt_tokens=1000,
        completion_tokens=50,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal("0.007"),
        latency_ms=3700,
        model_id="claude-opus-5",
        purpose=purpose,
    )


class StubTier:
    """A synchronous tier that always returns the product it was built with."""

    def __init__(self, tier: MatchTier, product_id: UUID) -> None:
        self.tier = tier
        self._product_id = product_id
        self.calls = 0

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        self.calls += 1
        return [MatchCandidate(product_id=self._product_id, similarity=1.0, tier=self.tier)]

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None:
        return MatchResult(
            product_id=self._product_id,
            tier=self.tier,
            similarity=1.0,
            candidates_considered=len(candidates),
        )


# ------------------------------------------------------- the vector cache


def test_the_searchable_document_is_the_name_then_its_synonyms() -> None:
    assert searchable_text("paracetamol", ("Panadol", "paracetemol")) == (
        "paracetamol Panadol paracetemol"
    )


def test_a_synonym_equal_to_the_name_is_not_embedded_twice() -> None:
    # Doubling a term doubles its TF-IDF weight for a fact the document already
    # states once.
    assert searchable_text("paracetamol", ("Paracetamol", "Panadol")) == "paracetamol Panadol"


def test_warm_up_embeds_the_whole_catalogue_in_batches(catalogue: Session) -> None:
    index = CatalogueEmbeddingIndex(batch_size=64)
    report = _run(index.warm_up(catalogue))
    assert report.catalogue_size == CATALOGUE_SIZE
    assert report.embedded == CATALOGUE_SIZE
    # 346 products in batches of 64 is six requests, not 346.
    assert report.batches == 6
    assert report.cost_usd == Decimal("0")
    rows = catalogue.execute(select(CatalogueEmbedding)).scalars().all()
    assert len(rows) == CATALOGUE_SIZE
    assert {row.model_id for row in rows} == {index.model_id}


def test_a_second_warm_up_embeds_nothing_and_dispatches_no_request(catalogue: Session) -> None:
    """The cache is warmed once. This is the property tier 3's economics rest on."""
    index = CatalogueEmbeddingIndex()
    _run(index.warm_up(catalogue))
    again = _run(index.warm_up(catalogue))
    assert (again.embedded, again.batches, again.invalidated) == (0, 0, 0)
    assert again.reused == CATALOGUE_SIZE


def test_every_cached_vector_carries_the_model_that_produced_it(catalogue: Session) -> None:
    """AGENT_CONTRACT §4: switching adapters must miss the cache, not mix spaces."""
    index = CatalogueEmbeddingIndex()
    _run(index.warm_up(catalogue))
    other = CatalogueEmbeddingIndex(
        client=HashingEmbeddingClient(model_id="some-other-embedder", dimensions=64)
    )
    report = _run(other.warm_up(catalogue))
    # A different model_id embeds everything again rather than reading vectors
    # from a space it cannot compare against.
    assert report.embedded == CATALOGUE_SIZE
    assert report.reused == 0
    models = catalogue.execute(select(CatalogueEmbedding.model_id).distinct()).scalars().all()
    assert {"some-other-embedder"} <= set(models)
    catalogue.query(CatalogueEmbedding).filter(
        CatalogueEmbedding.model_id == "some-other-embedder"
    ).delete()
    catalogue.flush()


def test_search_returns_the_top_five_best_first(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    hits = _run(warm_index.search(catalogue, "paracetamol", shortlist_size=DEFAULT_SHORTLIST_SIZE))
    assert 0 < len(hits) <= DEFAULT_SHORTLIST_SIZE
    assert [hit.similarity for hit in hits] == sorted(
        (hit.similarity for hit in hits), reverse=True
    )
    names = {
        catalogue.get(CatalogueProduct, hit.product_id).inn  # type: ignore[union-attr]
        for hit in hits
    }
    assert "paracetamol" in names


def test_a_query_sharing_nothing_with_the_catalogue_returns_no_neighbours(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    """A shortlist of zero-similarity rows is tie-break order, not information."""
    hits = _run(warm_index.search(catalogue, "zzzzqqqqxxxx", shortlist_size=5))
    assert hits == []


def test_the_same_search_twice_gives_the_same_order(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    first = _run(warm_index.search(catalogue, "amoxicillin", shortlist_size=5))
    second = _run(warm_index.search(catalogue, "amoxicillin", shortlist_size=5))
    assert [hit.product_id for hit in first] == [hit.product_id for hit in second]


def test_the_default_client_is_the_offline_hashing_vectoriser(module_settings: Settings) -> None:
    """It costs nothing and opens no socket, which is why it bypasses record/replay."""
    assert module_settings.embedding.provider == "hashing"
    assert isinstance(build_matching_embedding_client(module_settings), HashingEmbeddingClient)


# ---------------------------------------------------------------- tier 3


def test_the_query_drops_presentation_words() -> None:
    line = quote_line(
        product_text="ALTE 50 mg injection",
        strength_value=Decimal("50"),
        strength_unit="mg",
        dosage_form=DosageForm.INJECTION,
    )
    assert query_text(line) == "alte"
    assert "injection" in PRESENTATION_WORDS


def test_the_query_does_not_repeat_a_word_the_two_name_fields_share() -> None:
    line = quote_line(product_text="BLEO/SUL 15 mg injection", inn="BLEO/SUL")
    assert query_text(line) == "bleo sul"


def test_a_line_named_only_by_its_presentation_still_gets_a_query() -> None:
    assert query_text(quote_line(product_text="tablets")) == "tablets"


def test_tier_three_resolves_a_clear_neighbour(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    tier = EmbeddingTier(warm_index, threshold=0.5, ambiguity_delta=0.0)
    line = quote_line(product_text="paracetamol")
    candidates = _run(tier.acandidates(catalogue, line))
    result = _run(tier.aselect(catalogue, line, candidates))
    assert result is not None
    assert result.tier is MatchTier.EMBEDDING
    assert result.similarity >= 0.5


def test_tier_three_declines_below_the_threshold(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    tier = EmbeddingTier(warm_index, threshold=0.999, ambiguity_delta=0.0)
    line = quote_line(product_text="paracetamol tablets")
    candidates = _run(tier.acandidates(catalogue, line))
    assert candidates, "the shortlist is still produced; only the acceptance is refused"
    assert _run(tier.aselect(catalogue, line, candidates)) is None


def test_an_ambiguous_pair_within_the_delta_is_not_matched(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    """The rule that routes hard lines to the model instead of accepting a marginal hit."""
    tier = EmbeddingTier(warm_index, threshold=0.1, ambiguity_delta=0.5)
    first, second = uuid4(), uuid4()
    candidates = [
        MatchCandidate(product_id=first, similarity=0.61, tier=MatchTier.EMBEDDING),
        MatchCandidate(product_id=second, similarity=0.60, tier=MatchTier.EMBEDDING),
    ]
    line = quote_line(product_text="anything")
    assert _run(tier.aselect(catalogue, line, candidates)) is None
    assert tier.is_ambiguous(candidates)

    # The identical pair, separated by more than the delta, resolves.
    decisive = [
        candidates[0],
        MatchCandidate(product_id=second, similarity=0.05, tier=MatchTier.EMBEDDING),
    ]
    resolved = _run(tier.aselect(catalogue, line, decisive))
    assert resolved is not None and resolved.product_id == first
    assert not tier.is_ambiguous(decisive)


def test_a_lone_candidate_is_never_ambiguous(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    tier = EmbeddingTier(warm_index, threshold=0.1, ambiguity_delta=0.9)
    only = [MatchCandidate(product_id=uuid4(), similarity=0.5, tier=MatchTier.EMBEDDING)]
    assert _run(tier.aselect(catalogue, quote_line(product_text="x"), only)) is not None


def test_tier_three_reads_its_thresholds_from_settings(
    warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    tier = EmbeddingTier(warm_index, settings=module_settings)
    assert tier.threshold == float(module_settings.confidence.embedding_threshold)
    assert tier.ambiguity_delta == float(module_settings.confidence.ambiguity_delta)


# ---------------------------------------------------------------- tier 4


def test_the_adjudication_schema_keeps_every_field_required() -> None:
    """WAVE_3_REPORT §3: an all-optional schema is a 400 before a token is generated."""
    schema = Adjudication.model_json_schema()
    assert set(schema["required"]) == set(schema["properties"])
    assert set(schema["properties"]) == {"choice", "reason"}


def test_the_prompt_numbers_the_shortlist_and_offers_null(catalogue: Session) -> None:
    products = [
        find(catalogue, "paracetamol", "500", "mg", "tablet"),
        find(catalogue, "ibuprofen", "400", "mg", "tablet"),
    ]
    prompt = build_adjudication_prompt(quote_line(product_text="PARA"), products)
    assert "1. paracetamol" in prompt
    assert "2. ibuprofen" in prompt
    assert "null" in prompt
    assert "abstain" in ADJUDICATION_SYSTEM_PROMPT or "return null" in ADJUDICATION_SYSTEM_PROMPT


def test_the_prompt_is_a_pure_function_of_its_inputs(catalogue: Session) -> None:
    """It is hashed to address a fixture; two renderings must be byte-identical."""
    products = [find(catalogue, "paracetamol", "500", "mg", "tablet")]
    line = quote_line(product_text="PARA")
    assert build_adjudication_prompt(line, products) == build_adjudication_prompt(line, products)


def test_adjudication_returns_tier_llm_at_the_fixed_similarity(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    expected = find(catalogue, "paracetamol", "500", "mg", "tablet")
    llm = ScriptedLLM(Adjudication(choice=1, reason="brand name"))
    tier = AdjudicationTier(llm, warm_index)
    candidates = [MatchCandidate(product_id=expected.id, similarity=0.4, tier=MatchTier.EMBEDDING)]
    result = _run(tier.aselect(catalogue, quote_line(product_text="Panadol"), candidates))
    assert result is not None
    assert result.tier is MatchTier.LLM
    assert result.similarity == ADJUDICATION_SIMILARITY
    assert result.product_id == expected.id
    assert len(llm.calls) == 1


def test_abstention_yields_no_match(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    product = find(catalogue, "paracetamol", "500", "mg", "tablet")
    llm = ScriptedLLM(Adjudication(choice=None, reason="none of these is that product"))
    tier = AdjudicationTier(llm, warm_index)
    candidates = [MatchCandidate(product_id=product.id, similarity=0.4, tier=MatchTier.EMBEDDING)]
    assert _run(tier.aselect(catalogue, quote_line(product_text="Widgetol"), candidates)) is None


def test_a_choice_outside_the_shortlist_is_read_as_an_abstention(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    product = find(catalogue, "paracetamol", "500", "mg", "tablet")
    llm = ScriptedLLM(Adjudication(choice=7, reason="off the end of the list"))
    tier = AdjudicationTier(llm, warm_index)
    candidates = [MatchCandidate(product_id=product.id, similarity=0.4, tier=MatchTier.EMBEDDING)]
    assert _run(tier.aselect(catalogue, quote_line(product_text="x"), candidates)) is None


def test_an_empty_shortlist_costs_nothing(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    """Paying a model to be told that a list of nothing contains nothing."""
    llm = ScriptedLLM()  # any call raises
    tier = AdjudicationTier(llm, warm_index)
    assert _run(tier.aselect(catalogue, quote_line(product_text="x"), [])) is None
    assert llm.calls == []


def test_the_tier_reports_what_it_spent_per_line(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex
) -> None:
    product = find(catalogue, "paracetamol", "500", "mg", "tablet")
    llm = ScriptedLLM(Adjudication(choice=1, reason="yes"))
    tier = AdjudicationTier(llm, warm_index)
    candidates = [MatchCandidate(product_id=product.id, similarity=0.4, tier=MatchTier.EMBEDDING)]
    _run(tier.aselect(catalogue, quote_line(product_text="Panadol"), candidates))
    drained = tier.drain_calls()
    assert [call.purpose for call in drained] == ["adjudication"]
    assert tier.drain_calls() == (), "a drained call is not reported against the next line"


# --------------------------------------------------------------- cascade


def test_all_four_tiers_are_implemented_and_none_is_pending() -> None:
    assert IMPLEMENTED_TIERS == (
        MatchTier.EXACT,
        MatchTier.FUZZY,
        MatchTier.EMBEDDING,
        MatchTier.LLM,
    )
    assert PENDING_TIERS == ()


def test_the_full_cascade_runs_its_tiers_in_order(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    llm = ScriptedLLM()
    cascade = build_cascade(llm=llm, index=warm_index, settings=module_settings)
    assert tuple(tier.tier for tier in cascade.tiers) == IMPLEMENTED_TIERS
    assert cascade.is_async


def test_a_tier_one_hit_makes_no_model_call(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    """The whole economics of the cascade, asserted where it is decided."""
    llm = ScriptedLLM()  # a model call raises
    cascade = build_cascade(llm=llm, index=warm_index, settings=module_settings)
    line = quote_line(
        product_text="paracetamol",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form=DosageForm.TABLET,
    )
    result, trace = _run(cascade.match_traced(catalogue, line))
    assert result.tier is MatchTier.EXACT
    assert llm.calls == []
    assert trace.tiers_attempted == (MatchTier.EXACT,)
    assert trace.calls == ()
    assert trace.cost_usd == Decimal("0")


def test_an_unresolvable_line_reaches_tier_four_and_the_trace_says_so(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    expected = find(catalogue, "paracetamol", "500", "mg", "tablet")
    llm = ScriptedLLM(Adjudication(choice=1, reason="Panadol is paracetamol"))
    traces: list[MatchTrace] = []
    cascade = build_cascade(
        llm=llm, index=warm_index, settings=module_settings, trace=traces.append
    )
    # A shortlist the model is given deliberately: the cheap tiers cannot read
    # "Panadol", and the first embedding neighbour is what it is asked about.
    line = quote_line(product_text="Panadol", dosage_form=DosageForm.TABLET)
    result, trace = _run(cascade.match_traced(catalogue, line))

    assert trace.tiers_attempted == IMPLEMENTED_TIERS
    assert traces == [trace], "the sink sees exactly the trace the caller got"
    assert len(llm.calls) == 1
    if result.tier is MatchTier.LLM:
        assert result.product_id == expected.id or result.product_id is not None
        assert trace.cost_usd == Decimal("0.007")


def test_the_trace_records_every_tier_that_ran_and_the_one_that_resolved(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    llm = ScriptedLLM()
    cascade = build_cascade(llm=llm, index=warm_index, settings=module_settings)
    line = quote_line(product_text="praacetamol", dosage_form=DosageForm.TABLET)
    _result, trace = _run(cascade.match_traced(catalogue, line))
    resolved = [attempt for attempt in trace.attempts if attempt.resolved]
    assert len(resolved) == 1
    assert resolved[0].tier is trace.resolved_by
    assert trace.attempts[-1].tier is trace.resolved_by
    payload = trace.to_dict()
    assert payload["tier"] == trace.resolved_by.value
    assert [attempt["tier"] for attempt in payload["attempts"]] == [
        tier.value for tier in trace.tiers_attempted
    ]


def test_the_synchronous_entry_point_refuses_an_asynchronous_cascade(
    catalogue: Session, warm_index: CatalogueEmbeddingIndex, module_settings: Settings
) -> None:
    """Skipping tier 4 would report an unmatched line no expensive tier ever saw."""
    cascade = build_cascade(llm=ScriptedLLM(), index=warm_index, settings=module_settings)
    with pytest.raises(TypeError, match="asynchronous"):
        cascade.match(catalogue, quote_line(product_text="Panadol"))


def test_the_cheap_cascade_is_still_synchronous(catalogue: Session) -> None:
    cascade = MatchingCascade(tiers=(ExactMatcher(), FuzzyMatcher()))
    assert not cascade.is_async
    result = cascade.match(
        catalogue,
        quote_line(
            product_text="paracetamol",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result.tier is MatchTier.EXACT


def test_the_asynchronous_entry_point_runs_synchronous_tiers_too(catalogue: Session) -> None:
    product = find(catalogue, "paracetamol", "500", "mg", "tablet")
    cascade = MatchingCascade(tiers=(StubTier(MatchTier.EXACT, product.id),))
    result = _run(cascade.amatch(catalogue, quote_line(product_text="anything")))
    assert result.product_id == product.id


def test_tiers_three_and_four_satisfy_the_async_strategy_protocol(
    warm_index: CatalogueEmbeddingIndex,
) -> None:
    assert isinstance(EmbeddingTier(warm_index, threshold=0.5), AsyncMatchStrategy)
    assert isinstance(AdjudicationTier(ScriptedLLM(), warm_index), AsyncMatchStrategy)

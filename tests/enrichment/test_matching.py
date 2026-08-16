"""Cascade tiers 1 and 2 (plan.md Prompt 16).

The catalogue is seeded once for the module inside a transaction that is rolled
back at the end, because every assertion here is about *real* catalogue data —
the WHO products, their generated synonyms, and the misspellings the seeder
planted in them. A hand-built two-row catalogue would let this file pass while
the tier it describes resolved nothing on the corpus the project is measured on.
"""

from __future__ import annotations

import contextlib
from collections.abc import Iterator, Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Engine, event, func, select
from sqlalchemy.engine import Connection
from sqlalchemy.orm import Session

from titrate.domain import enums
from titrate.domain.models import CatalogueProduct
from titrate.domain.schemas import DosageForm, ExtractedLine
from titrate.domain.seed.catalogue import misspell, seed_catalogue
from titrate.enrichment.matching.cascade import (
    IMPLEMENTED_TIERS,
    PENDING_TIERS,
    MatchingCascade,
    MatchStrategy,
)
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import (
    SHORTLIST_LIMIT,
    FuzzyMatcher,
    shortlist_terms,
)
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.config import Settings

CATALOGUE_SIZE = 346

TRIGRAM_INDEX = "ix_catalogue_product_inn_normalised_trgm"


# --------------------------------------------------------------------- fixtures


@pytest.fixture(scope="module")
def catalogue(db_engine: Engine) -> Iterator[Session]:
    """The seeded WHO catalogue, on a transaction rolled back when the module ends."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        seed_catalogue(session)
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


def quote_line(**fields: Any) -> ExtractedLine:
    """One extracted line, with only the fields a test cares about."""
    return ExtractedLine(**fields)


def product_of(session: Session, product_id: UUID | None) -> CatalogueProduct:
    assert product_id is not None
    return session.execute(
        select(CatalogueProduct).where(CatalogueProduct.id == product_id)
    ).scalar_one()


def key_of(product: CatalogueProduct) -> tuple[str, Decimal | None, str | None, str | None]:
    strength = product.strength_value
    return (
        product.inn_normalised,
        None if strength is None else Decimal(strength),
        product.strength_unit,
        product.dosage_form,
    )


def find(
    session: Session,
    inn_normalised: str,
    strength_value: str | None,
    strength_unit: str | None,
    dosage_form: str | None,
) -> CatalogueProduct:
    """The one seeded product with this key. Fails loudly if the seed data moved."""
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


@contextlib.contextmanager
def captured_sql(session: Session) -> Iterator[list[tuple[str, Any]]]:
    """Every statement the driver actually executed, with its parameters."""
    executed: list[tuple[str, Any]] = []
    connection = session.connection()

    def record(
        conn: Connection,
        cursor: Any,
        statement: str,
        parameters: Any,
        context: Any,
        executemany: bool,
    ) -> None:
        executed.append((statement, parameters))

    event.listen(connection, "before_cursor_execute", record)
    try:
        yield executed
    finally:
        event.remove(connection, "before_cursor_execute", record)


def catalogue_selects(executed: Sequence[tuple[str, Any]]) -> list[tuple[str, Any]]:
    return [
        (statement, parameters)
        for statement, parameters in executed
        if "catalogue_product" in statement and statement.lstrip().upper().startswith("SELECT")
    ]


class SpyTier:
    """A tier that records whether it was consulted, wrapping a real one."""

    def __init__(self, inner: MatchStrategy) -> None:
        self.inner = inner
        self.tier = inner.tier
        self.calls = 0

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        self.calls += 1
        return self.inner.candidates(session, line)

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None:
        return self.inner.select(candidates)


class AlwaysMatches:
    """A stand-in for a tier that does not exist yet, at a tier that does not either."""

    tier = MatchTier.EMBEDDING

    def __init__(self, product_id: UUID) -> None:
        self.product_id = product_id
        self.calls = 0

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        self.calls += 1
        return [MatchCandidate(product_id=self.product_id, similarity=0.9, tier=self.tier)]

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None:
        best = candidates[0]
        return MatchResult(
            product_id=best.product_id,
            tier=best.tier,
            similarity=best.similarity,
            candidates_considered=len(candidates),
        )


# ------------------------------------------------------------- seam I4: types


def test_match_tier_is_the_domain_declaration_and_not_a_second_copy() -> None:
    # A copy that drifted by one member would write rows
    # ck_quote_line_match_tier_allowed rejects, in production, for that member
    # only. Identity, not equality: an equal-but-separate enum is the bug.
    from titrate.enrichment.matching import types

    assert types.MatchTier is enums.MatchTier
    assert "class MatchTier" not in _source_of(types)


def _source_of(module: Any) -> str:
    from pathlib import Path

    return Path(module.__file__).read_text(encoding="utf-8")


def test_a_result_at_tier_none_may_not_carry_a_product() -> None:
    with pytest.raises(ValueError, match="same fact"):
        MatchResult(
            product_id=uuid4(),
            tier=MatchTier.NONE,
            similarity=0.0,
            candidates_considered=1,
        )


def test_a_matched_result_may_not_hide_which_tier_produced_it() -> None:
    with pytest.raises(ValueError, match="same fact"):
        MatchResult(
            product_id=None,
            tier=MatchTier.FUZZY,
            similarity=0.9,
            candidates_considered=1,
        )


def test_similarity_outside_the_unit_interval_is_refused() -> None:
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        MatchCandidate(product_id=uuid4(), similarity=1.4, tier=MatchTier.FUZZY)
    with pytest.raises(ValueError, match=r"\[0.0, 1.0\]"):
        MatchResult(
            product_id=uuid4(),
            tier=MatchTier.EXACT,
            similarity=-0.1,
            candidates_considered=1,
        )


def test_an_unmatched_result_carries_what_the_cascade_weighed() -> None:
    result = MatchResult.unmatched(11)
    assert (result.product_id, result.tier, result.similarity) == (None, MatchTier.NONE, 0.0)
    assert result.candidates_considered == 11
    assert not result.matched


# ------------------------------------------------------------------ tier 1


def test_the_catalogue_the_rest_of_this_module_asserts_against_is_the_seeded_one(
    catalogue: Session,
) -> None:
    count = catalogue.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one()
    assert count == CATALOGUE_SIZE


def test_exact_matches_by_inn(catalogue: Session) -> None:
    expected = find(catalogue, "paracetamol", "500", "mg", "tablet")
    result = ExactMatcher().match(
        catalogue,
        quote_line(
            product_text="Paracetamol Tablets BP 500mg",
            inn="Paracetamol",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id
    assert result.tier is MatchTier.EXACT
    assert result.similarity == 1.0


def test_exact_matches_by_synonym(catalogue: Session) -> None:
    # "Panadol" shares almost no characters with "paracetamol"; the synonym list
    # is the only thing connecting them, which is why tier 1 reads it.
    expected = find(catalogue, "paracetamol", "500", "mg", "tablet")
    result = ExactMatcher().match(
        catalogue,
        quote_line(
            product_text="PANADOL",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id
    assert result.tier is MatchTier.EXACT


def test_exact_matches_a_synonym_whose_punctuation_differs_from_the_line(
    catalogue: Session,
) -> None:
    # The catalogue stores "L-thyroxine"; a supplier writing "L thyroxine" means
    # the same product. Both sides go through normalise_inn, so they meet.
    expected = find(catalogue, "levothyroxine", "100", "mcg", "tablet")
    assert "L-thyroxine" in expected.synonyms
    result = ExactMatcher().match(
        catalogue,
        quote_line(
            product_text="L thyroxine",
            strength_value=Decimal("100"),
            strength_unit="mcg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id


def test_exact_folds_the_case_of_a_unit(catalogue: Session) -> None:
    # The catalogue holds "IU" because parse_strength canonicalises it there;
    # nothing guarantees a supplier's document agrees, and the tuple must not
    # come apart over it.
    expected = find(catalogue, "colecalciferol", "1000", "IU", "tablet")
    result = ExactMatcher().match(
        catalogue,
        quote_line(
            inn="Colecalciferol",
            strength_value=Decimal("1000"),
            strength_unit="iu",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id


def test_exact_matches_an_inn_the_supplier_wrote_with_its_salt(catalogue: Session) -> None:
    # normalise_inn strips the salt on both sides — the catalogue was seeded
    # through the same function, which is why "metformin hydrochloride" lands on
    # the row whose inn_normalised is "metformin".
    expected = find(catalogue, "metformin", "500", "mg", "tablet")
    result = ExactMatcher().match(
        catalogue,
        quote_line(
            inn="Metformin Hydrochloride",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id


def test_a_colliding_synonym_is_separated_by_the_salt_it_carries(catalogue: Session) -> None:
    # "iron sulphate" and "iron fumarate" are synonyms of two different 200 mg
    # ferrous tablets, and normalise_inn peels the salt off both, leaving the
    # base "iron" for each. The salt is the only thing that tells them apart, so
    # tier 1 keeps it.
    expected = find(catalogue, "ferrous sulfate", "200", "mg", "tablet")
    other = find(catalogue, "ferrous fumarate", "200", "mg", "tablet")
    assert "iron sulphate" in expected.synonyms
    assert "iron fumarate" in other.synonyms

    result = ExactMatcher().match(
        catalogue,
        quote_line(
            product_text="Iron Sulphate",
            strength_value=Decimal("200"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result is not None
    assert result.product_id == expected.id


def test_every_catalogue_name_resolves_at_tier_one_when_the_line_states_the_key(
    catalogue: Session,
) -> None:
    """Tier 1 over the whole catalogue: every INN and every synonym, 1117 of them.

    The line here is the shape a tabular quote produces — a product cell holding
    a name, with the strength and dosage form in their own columns. That is what
    tier 1 is for, and it resolves all of it, brand names included, without a
    single trigram or model call.
    """
    cascade = MatchingCascade()
    tried = 0
    failures: dict[str, str] = {}
    for product in catalogue.execute(
        select(CatalogueProduct).order_by(CatalogueProduct.inn, CatalogueProduct.id)
    ).scalars():
        for name in (product.inn, *product.synonyms):
            tried += 1
            result = cascade.match(
                catalogue,
                quote_line(
                    product_text=name,
                    strength_value=product.strength_value,
                    strength_unit=product.strength_unit,
                    dosage_form=(DosageForm(product.dosage_form) if product.dosage_form else None),
                ),
            )
            if result.tier is not MatchTier.EXACT:
                failures[name] = f"resolved at tier {result.tier}"
            elif key_of(product_of(catalogue, result.product_id)) != key_of(product):
                failures[name] = (
                    f"{product_of(catalogue, result.product_id).inn_normalised!r}, "
                    f"expected {product.inn_normalised!r}"
                )
    assert tried == 1117, f"{tried} names found, not 1117; the seed data moved"
    assert failures == {}


def test_exact_refuses_a_line_whose_strength_belongs_to_a_different_presentation(
    catalogue: Session,
) -> None:
    # There is a paracetamol 500 mg tablet and a 120 mg/5 ml suspension. A
    # 500 mg suspension is neither, and tier 1 must not round it to one of them.
    assert (
        ExactMatcher().match(
            catalogue,
            quote_line(
                inn="Paracetamol",
                strength_value=Decimal("500"),
                strength_unit="mg",
                dosage_form=DosageForm.SUSPENSION,
            ),
        )
        is None
    )


def test_exact_is_null_safe_where_the_catalogue_itself_states_no_strength(
    catalogue: Session,
) -> None:
    expected = find(catalogue, "isoflurane", None, None, "inhaler")
    result = ExactMatcher().match(
        catalogue, quote_line(inn="Isoflurane", dosage_form=DosageForm.INHALER)
    )
    assert result is not None
    assert result.product_id == expected.id


def test_exact_does_not_match_a_partial_key(catalogue: Session) -> None:
    # A line naming only the molecule matches every paracetamol presentation
    # equally, so tier 1 declines rather than picking whichever sorts first.
    assert ExactMatcher().match(catalogue, quote_line(inn="Paracetamol")) is None


def test_exact_declines_a_line_with_no_name_at_all(catalogue: Session) -> None:
    with captured_sql(catalogue) as executed:
        result = ExactMatcher().match(
            catalogue,
            quote_line(
                strength_value=Decimal("500"), strength_unit="mg", dosage_form=DosageForm.TABLET
            ),
        )
    assert result is None
    # And it declined without asking the database anything.
    assert catalogue_selects(executed) == []


def test_exact_considers_only_the_products_sharing_the_key(catalogue: Session) -> None:
    matcher = ExactMatcher()
    line = quote_line(
        inn="Paracetamol",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form=DosageForm.TABLET,
    )
    result = matcher.match(catalogue, line)
    assert result is not None
    # 500 mg tablets are the commonest presentation in the WHO list and there are
    # 13 of them; the point is that it is 13 and not 346.
    assert 1 <= result.candidates_considered <= 20
    assert result.candidates_considered < CATALOGUE_SIZE


# ------------------------------------------------------------------ tier 2


@pytest.mark.parametrize(
    ("product_text", "inn_normalised", "strength_value", "strength_unit", "dosage_form"),
    [
        # Every one of these misspellings is real: the seeder planted it in the
        # product's synonyms column, and it is a mutation of the INN itself.
        ("praacetamol 500mg tablets", "paracetamol", "500", "mg", "tablet"),
        ("Clarythromycin 500 mg tabs", "clarithromycin", "500", "mg", "tablet"),
        ("prednislone 5 mg tablet", "prednisolone", "5", "mg", "tablet"),
        ("ammoxicillin 500mg caps", "amoxicillin", "500", "mg", "capsule"),
        ("omeprazolee 20mg capsules", "omeprazole", "20", "mg", "capsule"),
    ],
)
def test_fuzzy_resolves_a_planted_misspelling(
    catalogue: Session,
    product_text: str,
    inn_normalised: str,
    strength_value: str,
    strength_unit: str,
    dosage_form: str,
) -> None:
    expected = find(catalogue, inn_normalised, strength_value, strength_unit, dosage_form)
    result = FuzzyMatcher().match(
        catalogue,
        quote_line(product_text=product_text, dosage_form=DosageForm(dosage_form)),
    )
    assert result is not None, f"{product_text!r} resolved to nothing"
    assert result.product_id == expected.id
    assert result.tier is MatchTier.FUZZY
    assert result.similarity >= FuzzyMatcher().threshold


# The one planted misspelling the two cheap tiers do not recover, named
# individually rather than allowed for as a tolerance — so a second one appearing
# is a failure rather than a number ticking up.
#
# "cola tar" transposes the first word of a two-word name. Tier 1 declines
# because the line's product_text carries the presentation as well ("cola tar 5 %
# ointment"), and tier 2's shortlist never sees the product: the trigram
# similarity between "coal tar" and the four-word query is 0.13, and the only
# long word the query offers on its own is "cola", which is not close to either
# word of the real name. It is tier 3's, and it is written down here so Prompt 17
# has a concrete case to check itself against.
UNRESOLVED_BY_THE_CHEAP_TIERS = {"cola tar"}


def test_every_planted_misspelling_in_the_catalogue_resolves_to_its_own_product(
    catalogue: Session,
) -> None:
    """The measurement these two tiers exist for, run over all 346 seeded products.

    Each line is built the way the corpus actually writes one — the misspelling
    followed by the strength and dosage form (WAVE_3_REPORT §8(d)) — which is
    what makes it a test of the cascade rather than of a tidy string.

    The synonym lists carry brand names and BAN/USAN variants too; only the
    seeder's own misspellings are asserted on, because those are what these tiers
    claim to recover. A brand name that shares no characters with the INN is
    tier 1's when it stands alone and tier 3's when it does not.
    """
    cascade = MatchingCascade()
    tried = 0
    failures: dict[str, str] = {}
    for product in catalogue.execute(
        select(CatalogueProduct).order_by(CatalogueProduct.inn, CatalogueProduct.id)
    ).scalars():
        planted = {misspell(product.inn, variant=variant) for variant in range(6)}
        for synonym in product.synonyms:
            if synonym not in planted:
                continue
            tried += 1
            result = cascade.match(catalogue, _line_for(product, synonym))
            if result.product_id is None:
                failures[synonym] = "no match"
            elif key_of(product_of(catalogue, result.product_id)) != key_of(product):
                failures[synonym] = (
                    f"{product_of(catalogue, result.product_id).inn_normalised!r}, "
                    f"expected {product.inn_normalised!r}"
                )
    assert tried == 484, f"{tried} planted misspellings found, not 484; the seed data moved"
    assert set(failures) == UNRESOLVED_BY_THE_CHEAP_TIERS, failures


def _line_for(product: CatalogueProduct, product_text: str) -> ExtractedLine:
    """A quote line for ``product``, named by ``product_text``."""
    return ExtractedLine(
        product_text=" ".join(
            part
            for part in (
                product_text,
                None if product.strength_value is None else f"{product.strength_value:f}",
                product.strength_unit,
                product.dosage_form,
            )
            if part
        ),
        strength_value=product.strength_value,
        strength_unit=product.strength_unit,
        dosage_form=DosageForm(product.dosage_form) if product.dosage_form else None,
    )


def test_fuzzy_is_restricted_to_the_dosage_form_the_line_states(catalogue: Session) -> None:
    matcher = FuzzyMatcher()
    tablet = matcher.match(
        catalogue, quote_line(product_text="praacetamol", dosage_form=DosageForm.TABLET)
    )
    suppository = matcher.match(
        catalogue, quote_line(product_text="praacetamol", dosage_form=DosageForm.SUPPOSITORY)
    )
    assert tablet is not None and suppository is not None
    assert tablet.product_id != suppository.product_id
    assert product_of(catalogue, tablet.product_id).dosage_form == "tablet"
    assert product_of(catalogue, suppository.product_id).dosage_form == "suppository"


def test_fuzzy_reads_its_threshold_from_settings(catalogue: Session, settings: Settings) -> None:
    # "paracetemol" is nobody's synonym: it scores 0.91, which clears the
    # configured 0.88 and nothing higher. A misspelling the seeder planted would
    # score a flat 1.00 and pass this test whatever the threshold said.
    line = quote_line(product_text="paracetemol", dosage_form=DosageForm.TABLET)
    assert FuzzyMatcher(settings=settings).threshold == float(settings.confidence.fuzzy_threshold)
    matched = FuzzyMatcher(settings=settings).match(catalogue, line)
    assert matched is not None
    assert float(settings.confidence.fuzzy_threshold) <= matched.similarity < 1.0
    # The same shortlist and the same scores, against a threshold above them.
    strict = FuzzyMatcher(threshold=0.95)
    assert strict.candidates(catalogue, line) != []
    assert strict.match(catalogue, line) is None


def test_fuzzy_scores_a_candidate_it_rejects_rather_than_hiding_it(catalogue: Session) -> None:
    # "considered eleven and liked none" must be distinguishable from "found
    # nothing to consider"; candidates_considered is where that is recorded.
    matcher = FuzzyMatcher(threshold=0.95)
    line = quote_line(product_text="clarithromicin", dosage_form=DosageForm.TABLET)
    candidates = matcher.candidates(catalogue, line)
    assert candidates != []
    assert all(candidate.tier is MatchTier.FUZZY for candidate in candidates)
    assert 0.0 < max(candidate.similarity for candidate in candidates) < 0.95
    assert matcher.match(catalogue, line) is None


# ------------------------------------------------------- nothing to match on


@pytest.mark.parametrize(
    "product_text",
    ["Quantum Flux Widgetol", "zzzz nonsense product", "Blorptazine Hyperfoil 10mg"],
)
def test_a_nonsense_product_name_matches_nothing(catalogue: Session, product_text: str) -> None:
    result = MatchingCascade().match(
        catalogue,
        quote_line(
            product_text=product_text,
            strength_value=Decimal("10"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result.product_id is None
    assert result.tier is MatchTier.NONE
    assert result.similarity == 0.0


def test_a_nonsense_name_is_declined_by_each_tier_individually(catalogue: Session) -> None:
    line = quote_line(
        product_text="Quantum Flux Widgetol",
        strength_value=Decimal("10"),
        strength_unit="mg",
        dosage_form=DosageForm.TABLET,
    )
    assert ExactMatcher().match(catalogue, line) is None
    assert FuzzyMatcher().match(catalogue, line) is None


# ----------------------------------------------- the shortlist, not a scan


def test_the_fuzzy_tier_shortlists_in_postgresql_instead_of_loading_the_catalogue(
    catalogue: Session,
) -> None:
    line = quote_line(product_text="prednislone 5 mg tablet", dosage_form=DosageForm.TABLET)
    with captured_sql(catalogue) as executed:
        result = FuzzyMatcher().match(catalogue, line)
    assert result is not None

    selects = catalogue_selects(executed)
    assert len(selects) == 1, "the tier must shortlist in one query, not iterate the catalogue"
    statement, parameters = selects[0]
    flattened = " ".join(statement.split())
    # The trigram operator against the indexed column, and a bound on the rows.
    # `%%` is how psycopg's pyformat carries a literal `%`.
    assert "catalogue_product.inn_normalised %%" in flattened, flattened
    assert "LIMIT" in flattened.upper(), flattened

    # Re-run exactly what the driver ran and count what PostgreSQL handed back.
    # This is the load being asserted on, not the tier's own bookkeeping.
    rows = catalogue.connection().exec_driver_sql(statement, parameters).fetchall()
    assert 0 < len(rows) <= SHORTLIST_LIMIT
    assert len(rows) < CATALOGUE_SIZE / 10
    assert result.candidates_considered == len(rows)


def test_no_tier_ever_selects_the_whole_catalogue(catalogue: Session) -> None:
    lines = [
        quote_line(product_text="praacetamol 500mg tablets", dosage_form=DosageForm.TABLET),
        quote_line(
            inn="Amoxicillin",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.CAPSULE,
        ),
        quote_line(product_text="Quantum Flux Widgetol", dosage_form=DosageForm.TABLET),
    ]
    cascade = MatchingCascade()
    with captured_sql(catalogue) as executed:
        for line in lines:
            cascade.match(catalogue, line)

    for statement, parameters in catalogue_selects(executed):
        assert "WHERE" in " ".join(statement.split()).upper(), (
            f"unfiltered catalogue read: {statement}"
        )
        rows = catalogue.connection().exec_driver_sql(statement, parameters).fetchall()
        assert len(rows) < CATALOGUE_SIZE, f"{len(rows)} rows from: {statement}"


def test_the_shortlist_predicate_is_one_the_trigram_index_can_serve(
    catalogue: Session,
) -> None:
    """The planner will pick a sequential scan over 346 rows, and be right to.

    What matters is that the predicate is *indexable* — that it is the operator
    the ``gin_trgm_ops`` index implements, rather than a function call the index
    cannot answer. Turning sequential scans off is what asks that question
    directly; ``similarity(...) >= 0.3`` fails it, ``inn_normalised % :term``
    passes.
    """
    statement = FuzzyMatcher().statement(
        quote_line(product_text="prednislone 5 mg tablet", dosage_form=DosageForm.TABLET)
    )
    assert statement is not None
    sql = str(statement.compile(bind=catalogue.get_bind(), compile_kwargs={"literal_binds": True}))
    connection = catalogue.connection()
    connection.exec_driver_sql("SET enable_seqscan = off")
    try:
        plan = "\n".join(row[0] for row in connection.exec_driver_sql("EXPLAIN " + sql).fetchall())
    finally:
        connection.exec_driver_sql("SET enable_seqscan = on")
    assert TRIGRAM_INDEX in plan, plan


def test_the_shortlist_terms_are_the_names_and_their_long_words(catalogue: Session) -> None:
    # "mg" and "500" would shortlist on trigrams they share with real molecules
    # and contribute nothing; the full string alone would miss, because trigram
    # similarity between it and "prednisolone" falls as the wording lengthens.
    terms = shortlist_terms(quote_line(product_text="prednislone 5 mg tablet"))
    assert terms[0] == "prednislone 5 mg tablet"
    assert "prednislone" in terms
    assert "mg" not in terms
    assert "5" not in terms


# ----------------------------------------------------------------- cascade


def test_a_tier_one_hit_never_consults_the_fuzzy_tier(catalogue: Session) -> None:
    fuzzy = SpyTier(FuzzyMatcher())
    cascade = MatchingCascade(tiers=(ExactMatcher(), fuzzy))
    result = cascade.match(
        catalogue,
        quote_line(
            inn="Paracetamol",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert result.tier is MatchTier.EXACT
    assert fuzzy.calls == 0, "tier 2 ran after tier 1 had already answered"


def test_the_cascade_falls_through_to_tier_two_when_tier_one_declines(
    catalogue: Session,
) -> None:
    exact = SpyTier(ExactMatcher())
    fuzzy = SpyTier(FuzzyMatcher())
    cascade = MatchingCascade(tiers=(exact, fuzzy))
    result = cascade.match(
        catalogue, quote_line(product_text="prednislone 5 mg tablet", dosage_form=DosageForm.TABLET)
    )
    assert result.tier is MatchTier.FUZZY
    assert (exact.calls, fuzzy.calls) == (1, 1)


def test_the_cascade_names_the_tiers_that_are_not_built_yet(catalogue: Session) -> None:
    # A stub tier 3 returning NONE would be indistinguishable from a real cascade
    # that found nothing, and would suppress the expensive tiers silently. The
    # default cascade therefore carries no tier it cannot actually run.
    #
    # All four tiers exist since Prompt 17, so PENDING_TIERS is empty. The
    # substantive assertion is the last one: a NO-ARGUMENT cascade still builds
    # only the two tiers that need no collaborator. Tiers 3 and 4 require an
    # embedding index bound to a session and an LLM client, and a default
    # constructor that conjured a model client would put a paid call behind a
    # default. build_cascade(llm=..., index=...) is the only way to get all four.
    assert IMPLEMENTED_TIERS == (
        MatchTier.EXACT,
        MatchTier.FUZZY,
        MatchTier.EMBEDDING,
        MatchTier.LLM,
    )
    assert PENDING_TIERS == ()
    assert tuple(tier.tier for tier in MatchingCascade().tiers) == (
        MatchTier.EXACT,
        MatchTier.FUZZY,
    )
    assert set(IMPLEMENTED_TIERS).isdisjoint(PENDING_TIERS)


def test_a_further_tier_is_consulted_after_the_two_that_exist(catalogue: Session) -> None:
    """The extension point is real: a tier appended to the list runs, and wins."""
    expected = find(catalogue, "paracetamol", "500", "mg", "tablet")
    tier_three = AlwaysMatches(expected.id)
    cascade = MatchingCascade(tiers=(ExactMatcher(), FuzzyMatcher(), tier_three))
    result = cascade.match(
        catalogue,
        quote_line(
            product_text="Quantum Flux Widgetol",
            strength_value=Decimal("10"),
            strength_unit="mg",
            dosage_form=DosageForm.TABLET,
        ),
    )
    assert tier_three.calls == 1
    assert result.tier is MatchTier.EMBEDDING
    assert result.product_id == expected.id


def test_an_unmatched_line_reports_what_the_whole_cascade_weighed(catalogue: Session) -> None:
    exact = ExactMatcher()
    fuzzy = FuzzyMatcher()
    line = quote_line(
        product_text="Vancomycin",
        strength_value=Decimal("13"),
        strength_unit="mg",
        dosage_form=DosageForm.TABLET,
    )
    weighed = len(exact.candidates(catalogue, line)) + len(fuzzy.candidates(catalogue, line))
    result = MatchingCascade(tiers=(exact, fuzzy)).match(catalogue, line)
    assert result.tier is MatchTier.NONE
    assert result.candidates_considered == weighed


def test_the_cascade_is_deterministic_across_repeated_calls(catalogue: Session) -> None:
    cascade = MatchingCascade()
    line = quote_line(product_text="clarythromycin 500 mg tablet", dosage_form=DosageForm.TABLET)
    results = [cascade.match(catalogue, line) for _ in range(3)]
    assert len({result.product_id for result in results}) == 1
    assert len({result.tier for result in results}) == 1


def test_the_matchers_leave_the_session_usable(catalogue: Session) -> None:
    # The fuzzy tier sets pg_trgm.similarity_threshold; is_local=TRUE keeps that
    # inside the caller's transaction, and nothing else here writes session state.
    FuzzyMatcher().match(catalogue, quote_line(product_text="praacetamol"))
    remaining = catalogue.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one()
    assert remaining == CATALOGUE_SIZE

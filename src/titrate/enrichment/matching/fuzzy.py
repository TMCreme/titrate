"""Cascade tier 2 — trigram shortlist in PostgreSQL, RapidFuzz score in Python.

Two halves, and the split between them is the whole design:

**PostgreSQL narrows.** ``ix_catalogue_product_inn_normalised_trgm`` is a GIN
index with the ``gin_trgm_ops`` opclass, created by the ``0001``/``0002``
migrations for exactly this query. The shortlist is ``inn_normalised % :term``,
the indexable form of ``pg_trgm``'s similarity operator, ORed over a handful of
terms derived from the line and capped at :data:`SHORTLIST_LIMIT` rows. On the
seeded WHO catalogue that returns a median of 2 products and never more than 9,
out of 346.

Loading all 346 and scoring them in Python would work at this size and be the
wrong shape at any real one — the catalogue is a supplier-facing master list that
grows, and a per-line full scan turns into a per-line full scan of ten thousand
rows without anything failing to signal it. The index is already there; this is
what it is for. Note that the *planner* will still choose a sequential scan while
the table is this small, and it is right to: the property being asserted is that
the predicate is one the index can serve, which
``test_the_shortlist_predicate_is_one_the_trigram_index_can_serve`` checks by
turning sequential scans off and reading the plan.

**Python scores.** :func:`rapidfuzz.fuzz.token_set_ratio` over the candidate's
``inn_normalised`` *and* every entry in its ``synonyms`` — the seeded synonym
lists are where the planted misspellings live, so a tier that scored only the
canonical name would leave most of them unresolved. Scoring in Python is not a
concession: the strings on the catalogue side are normalised by
:func:`~titrate.domain.normalise.normalise_inn`, the same function that produced
``inn_normalised`` at seed time, and no SQL expression can call it.

The threshold is ``settings.confidence.fuzzy_threshold`` (0.88 by default) and is
compared against ``token_set_ratio / 100``, which is what seam I4 means by a
normalised similarity.

**A known hazard, left to the expensive tiers.** ``token_set_ratio`` scores a
subset at 100: "lopynavir + ritonavir tablet" scores 1.00 against the
single-molecule product ``ritonavir`` and 0.80 against the combination it
actually is. Measured over the seeded catalogue, that misdirects 5 of 484 planted
misspellings — all five of them combination products, and all five resolved by
tier 1, whose synonym pass matches them exactly before this tier is consulted.
Widening the score to punish subsets would cost far more than it buys: the
subset behaviour is precisely what recovers "praacetamol 500 mg tablet" from a
``product_text`` that carries the strength and form inline, which is the ordinary
case on this corpus (WAVE_3_REPORT §8(d)). The ambiguity rule that resolves it
properly is tier 3's, and it lands with tier 3 (plan.md Prompt 17).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from rapidfuzz.fuzz import token_set_ratio
from sqlalchemy import ColumnElement, Select, func, or_, select, text
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.normalise import normalise_inn
from titrate.domain.schemas import ExtractedLine
from titrate.enrichment.matching.exact import (
    candidate_names,
    line_dosage_form,
    states_strength,
    strength_agreement,
)
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.config import Settings, get_settings

__all__ = [
    "MIN_SHORTLIST_TERM_LENGTH",
    "SHORTLIST_LIMIT",
    "TRIGRAM_SHORTLIST_THRESHOLD",
    "FuzzyMatcher",
    "shortlist_terms",
]

# The most rows the shortlist may return. Twenty-five is far above the 9 the
# seeded catalogue has ever produced, so it is a bound on pathology rather than a
# working limit — but it is a *bound*, which is what stops a future catalogue
# from quietly turning this tier into a full scan.
SHORTLIST_LIMIT = 25

# pg_trgm's similarity threshold for the `%` operator, set per query rather than
# inherited: it is a GUC with a server-wide default, and a tier whose recall
# depends on a setting nobody in this repository writes down is a tier that
# behaves differently on someone else's PostgreSQL. 0.3 is pg_trgm's own default,
# kept because it is what the measured recall below was measured at.
TRIGRAM_SHORTLIST_THRESHOLD = 0.3

# Shortlist terms shorter than this are dropped. "mg", "ml" and "iu" carry no
# identity and would shortlist on trigrams they share with real molecules; four
# characters is the shortest INN fragment worth a query. This is a query-building
# rule, not a normalisation: nothing here decides what a word *means*.
MIN_SHORTLIST_TERM_LENGTH = 4


@dataclass(frozen=True, slots=True)
class _Scored:
    """A shortlisted product, its score, and the two things that break ties on it."""

    candidate: MatchCandidate
    trigram_similarity: float
    # How many of the line's own words the winning catalogue name accounts for.
    # `token_set_ratio` scores a subset at 100, which is what recovers a product
    # name buried in presentation text — and is also what lets a single molecule
    # tie with the combination product it is half of: "lopynavir + ritonavir
    # tablet" scores 1.00 against `ritonavir` and 1.00 against the combination's
    # own planted misspelling. Coverage separates them (1 word against 2) and is
    # the honest reading of the tie: prefer the product that accounts for more of
    # what the supplier wrote. It is a tie-break, never part of the score.
    coverage: int


def shortlist_terms(line: ExtractedLine) -> tuple[str, ...]:
    """The strings handed to ``pg_trgm``, most specific first.

    Each normalised name (see :func:`~titrate.enrichment.matching.exact.candidate_names`)
    plus its individual long words. The words matter because ``product_text`` on
    this corpus routinely reads "prednislone 5 mg tablet": trigram similarity
    between that whole string and ``prednisolone`` is 0.37 and falls further as
    the supplier's wording gets longer, while the bare word scores 0.67 and does
    not degrade at all.

    Extra terms can only *widen* the shortlist; nothing is accepted on their
    account, because scoring uses the full names alone.
    """
    terms: list[str] = []
    for name in candidate_names(line):
        if name not in terms:
            terms.append(name)
        for word in name.split():
            if word in terms or len(word) < MIN_SHORTLIST_TERM_LENGTH:
                continue
            if not any(character.isalpha() for character in word):
                continue
            terms.append(word)
    return tuple(terms)


class FuzzyMatcher:
    """Tier 2. One indexed shortlist query, then RapidFuzz over names and synonyms."""

    tier = MatchTier.FUZZY

    __slots__ = ("_limit", "_threshold")

    def __init__(
        self,
        *,
        threshold: float | None = None,
        settings: Settings | None = None,
        shortlist_limit: int = SHORTLIST_LIMIT,
    ) -> None:
        if threshold is None:
            resolved = settings if settings is not None else get_settings()
            threshold = float(resolved.confidence.fuzzy_threshold)
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"fuzzy threshold must be within (0.0, 1.0], got {threshold!r}")
        if shortlist_limit <= 0:
            raise ValueError(f"shortlist_limit must be positive, got {shortlist_limit}")
        self._threshold = threshold
        self._limit = shortlist_limit

    @property
    def threshold(self) -> float:
        return self._threshold

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        """Every shortlisted product, scored — including the ones below threshold."""
        return [scored.candidate for scored in self._scored(session, line)]

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None:
        """The best candidate at or above the threshold, or ``None``.

        Highest score wins and the first of equals wins, which makes the order
        :meth:`_scored` produced the whole tie-break: coverage, then the SQL
        ``ORDER BY`` — agreement with a stated strength, trigram similarity, then
        the product's own content (``inn``, ``inn_normalised``, strength, dosage
        form) and only then the id. Products a supplier's wording cannot separate are
        a real case, not a hypothetical — the catalogue carries aspirin at two
        strengths under one planted misspelling — and letting physical row order
        settle it would make the same quote match differently after a
        ``VACUUM FULL``.
        """
        best: MatchCandidate | None = None
        for candidate in candidates:
            if candidate.similarity >= self._threshold and (
                best is None or candidate.similarity > best.similarity
            ):
                best = candidate
        if best is None:
            return None
        return MatchResult(
            product_id=best.product_id,
            tier=MatchTier.FUZZY,
            similarity=best.similarity,
            candidates_considered=len(candidates),
        )

    def match(self, session: Session, line: ExtractedLine) -> MatchResult | None:
        """A tier-FUZZY result carrying its own similarity, or ``None``."""
        return self.select(self.candidates(session, line))

    def statement(self, line: ExtractedLine) -> Select[tuple[CatalogueProduct, float]] | None:
        """The shortlist query, or ``None`` when the line yields nothing to search on.

        Exposed so a test can assert on the SQL — that the predicate is the
        trigram operator and that the row count is bounded — rather than
        inferring it from the answer.
        """
        terms = shortlist_terms(line)
        if not terms:
            return None

        similarity = _greatest(
            [func.similarity(CatalogueProduct.inn_normalised, term) for term in terms]
        )
        stmt = select(CatalogueProduct, similarity.label("trigram_similarity")).where(
            or_(*(_trigram_match(term) for term in terms))
        )
        # "restricted to candidates sharing a dosage form where the line
        # specifies one" (plan.md Prompt 16). Where the line does not, every form
        # stays in play rather than NULL being read as a form of its own.
        form = line_dosage_form(line)
        if form is not None:
            stmt = stmt.where(CatalogueProduct.dosage_form == form)

        # A strength the line states is a TIE-BREAK, never a filter: the score is
        # over names (that is what tier 2 is), so it cannot promote a
        # worse-scoring product — it only decides between products a name cannot
        # separate. It has to be here, because it decides real cases: the
        # catalogue holds acetylsalicylic acid as both a 75 mg and a 300 mg
        # tablet, and "accetylsalicylic acid 75 mg tablet" scores 1.00 against
        # the misspelling planted in *both*. Without this, one of the two wins on
        # alphabetical order and the line is matched to the wrong strength half
        # the time.
        # The tail of the ORDER BY has to be made of the product's *content*, not
        # of its primary key. catalogue_product.id is gen_random_uuid(), so two
        # databases seeded from the same CSV assign different ids to the same
        # row: an ORDER BY ending on the id makes the same quote line match a
        # different product on a re-seeded database. Measured — the fuzzy tier's
        # per-tier accuracy moved by one across two seedings of an identical
        # catalogue — and the same defect was found and fixed in the embedding
        # tier's shortlist, where it also decides which candidates are sent to a
        # paid model and therefore which fixture a call lands on. Two rows still
        # tied after these four are genuine catalogue duplicates; the id keeps the
        # order total.
        order: list[Any] = [
            similarity.desc(),
            CatalogueProduct.inn,
            CatalogueProduct.inn_normalised,
            CatalogueProduct.strength_value,
            CatalogueProduct.strength_unit,
            CatalogueProduct.dosage_form,
            CatalogueProduct.id,
        ]
        if states_strength(line):
            order.insert(0, strength_agreement(line).desc())
        return stmt.order_by(*order).limit(self._limit)

    def _scored(self, session: Session, line: ExtractedLine) -> list[_Scored]:
        stmt = self.statement(line)
        if stmt is None:
            return []

        # is_local=True: the GUC is restored when the caller's transaction ends,
        # so a matcher cannot leave the session's text-search behaviour changed
        # underneath whatever runs next.
        session.execute(
            text("SELECT set_config('pg_trgm.similarity_threshold', :threshold, TRUE)"),
            {"threshold": str(TRIGRAM_SHORTLIST_THRESHOLD)},
        )

        names = candidate_names(line)
        scored: list[_Scored] = []
        for product, trigram_similarity in session.execute(stmt).all():
            similarity, coverage = _score(names, product)
            scored.append(
                _Scored(
                    candidate=MatchCandidate(
                        product_id=product.id,
                        similarity=similarity,
                        tier=MatchTier.FUZZY,
                    ),
                    trigram_similarity=float(trigram_similarity),
                    coverage=coverage,
                )
            )
        # Stable, so the SQL ordering survives inside each (score, coverage)
        # group; see `coverage` on _Scored for why the second key is there.
        scored.sort(key=lambda entry: (-entry.candidate.similarity, -entry.coverage))
        return scored


def _score(names: Sequence[str], product: CatalogueProduct) -> tuple[float, int]:
    """The best ``token_set_ratio`` against this product, and how much it covered.

    The catalogue side is ``inn_normalised`` plus every synonym, each put through
    ``normalise_inn`` so that "co-amoxiclav" and "L-thyroxine" are compared in the
    same alphabet the line was folded into. Only the *full* names are scored —
    never the individual shortlist terms — so "tablet" cannot contribute to a
    similarity.

    Coverage is the number of the line's own words that the winning catalogue
    name accounts for. It is reported alongside the score, never folded into it.
    """
    catalogue_names = [product.inn_normalised]
    for synonym in product.synonyms:
        base, _salt = normalise_inn(synonym)
        if base and base not in catalogue_names:
            catalogue_names.append(base)

    best = 0.0
    coverage = 0
    for name in names:
        words = set(name.split())
        for catalogue_name in catalogue_names:
            score = min(float(token_set_ratio(name, catalogue_name)) / 100.0, 1.0)
            shared = len(words & set(catalogue_name.split()))
            if (score, shared) > (best, coverage):
                best, coverage = score, shared
    return best, coverage


def _trigram_match(term: str) -> ColumnElement[bool]:
    """``inn_normalised % :term`` — the form the GIN trigram index can serve.

    ``word_similarity`` (``<%``) would suit a noisy ``product_text`` better, but
    only its commutated form takes the index and that one compares the wrong way
    round. Splitting the query into words in :func:`shortlist_terms` buys the same
    recall while keeping every predicate indexable.
    """
    return CatalogueProduct.inn_normalised.op("%", is_comparison=True)(term)


def _greatest(expressions: list[ColumnElement[float]]) -> ColumnElement[float]:
    if len(expressions) == 1:
        return expressions[0]
    return func.greatest(*expressions)

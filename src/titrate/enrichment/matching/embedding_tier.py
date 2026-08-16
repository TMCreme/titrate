"""Cascade tier 3 — nearest neighbours in the catalogue vector space.

This tier exists for the two failures the cheap tiers measurably cannot recover
(``tests/enrichment/test_matching.py``, plan.md Prompt 16's handoff): a
misspelling too far from the catalogue name for a trigram shortlist to reach, and
a brand name printed with its presentation ("Panadol 500mg tablets"), where
trigram similarity against ``paracetamol`` is 0.21 and no usable threshold sees
it. Both are cases where the *document* is the thing that resembles the product,
not the token.

**The ambiguity rule is the point of this tier, not a safety net.** A neighbour
search always returns a best candidate; "best" and "right" are different claims,
and on a catalogue holding the same molecule at four strengths the top two scores
are routinely within a rounding error of each other. When they are — within
``settings.confidence.ambiguity_delta`` — this tier declines and passes the top
five on to tier 4, which is what routes genuinely hard lines to a model instead
of accepting a marginal hit that would then be persisted at confidence
``0.55 + 0.25 * similarity`` as if it were a finding. Accepting the top hit here
would be cheaper and would be wrong, and the failure would be invisible: a wrong
match with a plausible score looks exactly like a right one.

The tier is asynchronous because embedding a query is asynchronous, and it is
where the cascade stops being a pure database walk.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Final

from sqlalchemy.orm import Session

from titrate.domain.schemas import DosageForm, ExtractedLine
from titrate.enrichment.matching.embeddings import DEFAULT_SHORTLIST_SIZE, CatalogueEmbeddingIndex
from titrate.enrichment.matching.exact import candidate_names
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.config import Settings, get_settings

__all__ = ["PRESENTATION_WORDS", "EmbeddingTier", "query_text"]

#: Words that describe how a product is *presented* rather than what it is.
#: Dropped from the query because the catalogue documents are names and synonyms
#: only, so a presentation word can only match a product whose *name* contains
#: it — measured, "ALTE 50 mg injection" scores 0.705 against "water for
#: injection" and 0.500 against alteplase, which is the wrong answer arrived at
#: confidently. Removing them moved shortlist recall@1 from 28/97 to 43/97 over
#: the training corpus and cost nothing.
#:
#: Dosage forms are in the list because they are already a *separate* component
#: of the matching key (tiers 1 and 2 filter on them); repeating them inside the
#: name is not extra evidence, it is the same evidence weighted twice.
PRESENTATION_WORDS: Final[frozenset[str]] = frozenset(
    {form.value for form in DosageForm}
) | frozenset(
    {
        # plural and colloquial dosage forms the catalogue never carries
        "tablets",
        "tabs",
        "caps",
        "capsules",
        "injections",
        "injectable",
        "drops",
        "suspensions",
        "solutions",
        "creams",
        "ointments",
        "syrups",
        "powders",
        "patches",
        "inhalers",
        "suppositories",
        "vial",
        "vials",
        "ampoule",
        "ampoules",
        "sachet",
        "sachets",
        "bottle",
        "bottles",
        "box",
        "boxes",
        "strip",
        "strips",
        "blister",
        "pack",
        "packs",
        "packet",
        "packets",
        "size",
        "units",
        "unit",
        "each",
        "per",
        # pharmacopoeia marks, which every product could carry
        "bp",
        "usp",
        "ph",
        "eur",
        "ep",
        # strength units; the numbers themselves are dropped separately
        "mg",
        "ml",
        "mcg",
        "kg",
        "iu",
        "gm",
    }
)


def query_text(line: ExtractedLine) -> str:
    """What this tier embeds for one line: the name, without the presentation.

    Built from the normalised candidate names
    (:func:`~titrate.enrichment.matching.exact.candidate_names` — ``inn`` first,
    then ``product_text``) so tiers 1, 2 and 3 agree about what a line is
    *called*, then stripped of :data:`PRESENTATION_WORDS` and of any token
    carrying no letter. Words are de-duplicated: ``inn`` and ``product_text``
    frequently normalise to the same thing ("BLEO/SUL 15 mg injection" yields
    "bleo sul" twice), and a repeated term is weighted twice by a TF-IDF
    vectoriser for no reason.

    Falls back to the raw wording when stripping leaves nothing — a line named
    only by its presentation still deserves a shortlist rather than silence,
    and an unnormalisable string is exactly the case this tier exists for.
    """
    words: list[str] = []
    for name in candidate_names(line):
        for word in name.split():
            if word in words or word in PRESENTATION_WORDS:
                continue
            if not any(character.isalpha() for character in word):
                continue
            words.append(word)
    if words:
        return " ".join(words)
    return (line.product_text or line.inn or "").strip()


class EmbeddingTier:
    """Tier 3. Cosine search over the cached catalogue vectors, with a delta rule."""

    tier = MatchTier.EMBEDDING

    __slots__ = ("_delta", "_index", "_threshold", "_shortlist_size")

    def __init__(
        self,
        index: CatalogueEmbeddingIndex,
        *,
        threshold: float | None = None,
        ambiguity_delta: float | None = None,
        settings: Settings | None = None,
        shortlist_size: int = DEFAULT_SHORTLIST_SIZE,
    ) -> None:
        resolved: Settings | None = settings
        if threshold is None or ambiguity_delta is None:
            resolved = resolved if resolved is not None else get_settings()
        if threshold is None:
            assert resolved is not None
            threshold = float(resolved.confidence.embedding_threshold)
        if ambiguity_delta is None:
            assert resolved is not None
            ambiguity_delta = float(resolved.confidence.ambiguity_delta)
        if not 0.0 < threshold <= 1.0:
            raise ValueError(f"embedding threshold must be within (0.0, 1.0], got {threshold!r}")
        if ambiguity_delta < 0.0:
            raise ValueError(f"ambiguity_delta cannot be negative, got {ambiguity_delta!r}")
        if shortlist_size <= 0:
            raise ValueError(f"shortlist_size must be positive, got {shortlist_size}")
        self._index = index
        self._threshold = threshold
        self._delta = ambiguity_delta
        self._shortlist_size = shortlist_size

    @property
    def index(self) -> CatalogueEmbeddingIndex:
        return self._index

    @property
    def threshold(self) -> float:
        return self._threshold

    @property
    def ambiguity_delta(self) -> float:
        return self._delta

    async def acandidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        """The top ``shortlist_size`` neighbours, best first, scored but not yet judged.

        Returned in full — including the ones below the threshold — because this
        list is also tier 4's shortlist, and a candidate the threshold rejects
        may still be the one a model recognises by name.
        """
        text = query_text(line)
        if not text:
            return []
        scored = await self._index.search(session, text, shortlist_size=self._shortlist_size)
        return [
            MatchCandidate(
                product_id=hit.product_id, similarity=hit.similarity, tier=MatchTier.EMBEDDING
            )
            for hit in scored
        ]

    async def aselect(
        self,
        session: Session,
        line: ExtractedLine,
        candidates: Sequence[MatchCandidate],
    ) -> MatchResult | None:
        """The top candidate, unless it is below threshold or too close to the runner-up.

        ``session`` and ``line`` are unused here — the decision is a function of
        the scores alone — but they are part of the tier interface because tier 4
        genuinely needs them, and a tier that could not see the line would have
        to be a different kind of thing.
        """
        if not candidates:
            return None
        best = candidates[0]
        if best.similarity < self._threshold:
            return None
        if len(candidates) > 1 and (best.similarity - candidates[1].similarity) < self._delta:
            # Ambiguous: escalate rather than pick. The shortlist is not thrown
            # away — tier 4 rebuilds exactly this list from the same memoised
            # search, so no second embedding is paid for.
            return None
        return MatchResult(
            product_id=best.product_id,
            tier=MatchTier.EMBEDDING,
            similarity=best.similarity,
            candidates_considered=len(candidates),
        )

    def is_ambiguous(self, candidates: Sequence[MatchCandidate]) -> bool:
        """Whether the delta rule (and not the threshold) is what declined.

        Exposed so a trace can say *why* a line reached tier 4: "nothing was close
        enough" and "two things were equally close" are different diagnoses, and
        only the second is evidence that the catalogue itself is ambiguous.
        """
        if len(candidates) < 2:
            return False
        if candidates[0].similarity < self._threshold:
            return False
        return (candidates[0].similarity - candidates[1].similarity) < self._delta

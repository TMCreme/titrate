"""Four-tier catalogue matching cascade (spec §7.2, plan.md Prompts 16 and 17).

All four tiers exist: exact key equality, a trigram-shortlisted fuzzy score, a
cosine search over cached catalogue embeddings, and an LLM adjudication over a
five-candidate shortlist. ``PENDING_TIERS`` is therefore empty.

**A no-argument** :class:`MatchingCascade` **still runs only tiers 1 and 2.**
Tiers 3 and 4 need collaborators — an embedding index bound to a session, and an
:class:`~titrate.infra.llm.base.LLMClient` — and a default constructor that
conjured a model client would put a paid call behind a default. Use
:func:`build_cascade` to get all four; that is the only way, and it is explicit
at the call site about what it is being handed.

``MatchTier`` is re-exported from :mod:`titrate.enrichment.matching.types`, which
aliases the single declaration in :mod:`titrate.domain.enums`. There is no second
declaration anywhere, by design — the tier is a persisted vocabulary guarded by
``ck_quote_line_match_tier_allowed``.
"""

from titrate.enrichment.matching.adjudication import AdjudicationTier
from titrate.enrichment.matching.cascade import (
    IMPLEMENTED_TIERS,
    PENDING_TIERS,
    AsyncMatchStrategy,
    MatchingCascade,
    MatchStrategy,
    MatchTrace,
    TierAttempt,
    TraceSink,
    build_cascade,
)
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.enrichment.matching.embedding_tier import EmbeddingTier
from titrate.enrichment.matching.embeddings import CatalogueEmbeddingIndex
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import FuzzyMatcher
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier

__all__ = [
    "IMPLEMENTED_TIERS",
    "PENDING_TIERS",
    "AdjudicationTier",
    "AsyncMatchStrategy",
    "CatalogueEmbedding",
    "CatalogueEmbeddingIndex",
    "EmbeddingTier",
    "ExactMatcher",
    "FuzzyMatcher",
    "MatchCandidate",
    "MatchResult",
    "MatchStrategy",
    "MatchTier",
    "MatchTrace",
    "MatchingCascade",
    "TierAttempt",
    "TraceSink",
    "build_cascade",
]

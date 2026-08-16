"""Seam I4 — the vocabulary the four matching tiers all speak.

``MatchTier`` is **imported, not declared**. The only declaration lives in
:mod:`titrate.domain.enums`, because the tier is persisted on ``quote_line`` and
is guarded there by ``ck_quote_line_match_tier_allowed``: a second copy that
drifted by one member would write rows PostgreSQL rejects at insert time, and it
would do so only in production, only for the member that drifted. Layer 3 may
import layer 2, so the alias below costs nothing and removes that failure mode
entirely. ``tests/test_wave2_integration.py`` asserts the *identity* of the two
names, not their equality, so re-declaring the enum here fails the suite.

Two records, and the difference between them matters:

* :class:`MatchCandidate` is one catalogue product a tier looked at, with the
  score that tier gave it. A tier emits one per product it considered — including
  the ones it rejected, because "we scored eleven products and none cleared the
  bar" and "we found nothing to score" are different facts about a line.
* :class:`MatchResult` is the answer: at most one product, the tier that produced
  it, and how many candidates that tier weighed to get there.
"""

from __future__ import annotations

from dataclasses import dataclass
from uuid import UUID

from titrate.domain.enums import MatchTier

__all__ = ["MatchCandidate", "MatchResult", "MatchTier"]


@dataclass(frozen=True, slots=True)
class MatchCandidate:
    """One catalogue product a tier considered, and what that tier scored it."""

    product_id: UUID
    similarity: float
    tier: MatchTier

    def __post_init__(self) -> None:
        if not 0.0 <= self.similarity <= 1.0:
            raise ValueError(f"similarity must be within [0.0, 1.0], got {self.similarity!r}")
        if self.tier is MatchTier.NONE:
            raise ValueError("a candidate cannot be scored at tier NONE; NONE is an outcome")


@dataclass(frozen=True, slots=True)
class MatchResult:
    """The outcome of matching one quote line against the catalogue (seam I4).

    The two halves of the invariant are enforced rather than documented: a
    product implies a tier that produced it, and tier ``NONE`` implies no
    product. Without that, an unmatched line and a line matched at an unrecorded
    tier are the same value, and the cascade's whole point is telling them apart.
    """

    product_id: UUID | None
    tier: MatchTier
    similarity: float
    candidates_considered: int

    def __post_init__(self) -> None:
        if not 0.0 <= self.similarity <= 1.0:
            raise ValueError(f"similarity must be within [0.0, 1.0], got {self.similarity!r}")
        if self.candidates_considered < 0:
            raise ValueError(
                f"candidates_considered cannot be negative, got {self.candidates_considered}"
            )
        if (self.tier is MatchTier.NONE) != (self.product_id is None):
            raise ValueError(
                "tier NONE and a null product_id are the same fact and must agree; "
                f"got tier={self.tier!r} product_id={self.product_id!r}"
            )
        if self.tier is MatchTier.NONE and self.similarity != 0.0:
            raise ValueError(f"an unmatched line has no similarity, got {self.similarity!r}")

    @property
    def matched(self) -> bool:
        return self.product_id is not None

    @classmethod
    def unmatched(cls, candidates_considered: int) -> MatchResult:
        """No tier claimed this line, after weighing ``candidates_considered`` products."""
        return cls(
            product_id=None,
            tier=MatchTier.NONE,
            similarity=0.0,
            candidates_considered=candidates_considered,
        )

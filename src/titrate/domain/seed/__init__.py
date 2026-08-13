"""Catalogue, price-history and supplier seeding.

Order matters and is fixed by :func:`seed_all`: the catalogue first, because
price history hangs off it; suppliers last, because nothing else needs them.
Every step is idempotent, so ``seed_all`` may be run against a partially seeded
database — a deploy that failed halfway resumes rather than duplicating.
"""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy.orm import Session

from titrate.domain.seed.catalogue import SeedResult, seed_catalogue
from titrate.domain.seed.price_history import (
    DEFAULT_OBSERVATIONS,
    DEFAULT_SEED,
    InsufficientPriceHistoryError,
    price_band,
    seed_price_history,
)
from titrate.domain.seed.suppliers import seed_suppliers
from titrate.infra.clock import Clock

__all__ = [
    "DEFAULT_OBSERVATIONS",
    "DEFAULT_SEED",
    "InsufficientPriceHistoryError",
    "SeedOutcome",
    "SeedResult",
    "price_band",
    "seed_all",
    "seed_catalogue",
    "seed_price_history",
    "seed_suppliers",
]


@dataclass(frozen=True)
class SeedOutcome:
    """What one full seeding pass wrote. All zeros on a second run."""

    products_inserted: int
    products_skipped: int
    price_observations_inserted: int
    suppliers_inserted: int

    @property
    def changed_nothing(self) -> bool:
        return (
            self.products_inserted == 0
            and self.price_observations_inserted == 0
            and self.suppliers_inserted == 0
        )


def seed_all(
    session: Session,
    *,
    clock: Clock | None = None,
    seed: int = DEFAULT_SEED,
    observations: int = DEFAULT_OBSERVATIONS,
) -> SeedOutcome:
    """Run catalogue, then price history, then suppliers, in that order."""
    catalogue = seed_catalogue(session)
    prices = seed_price_history(session, clock=clock, seed=seed, observations=observations)
    suppliers = seed_suppliers(session, clock=clock)
    return SeedOutcome(
        products_inserted=catalogue.inserted,
        products_skipped=catalogue.skipped,
        price_observations_inserted=prices,
        suppliers_inserted=suppliers,
    )

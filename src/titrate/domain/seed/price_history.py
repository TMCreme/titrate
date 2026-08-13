"""Seed ``price_history`` and compute the acceptance band spec §8.1 fires against.

``PRICE_OUTSIDE_BAND`` is blocking: a unit price more than 2.5σ from the trailing
mean for a catalogue product escalates the quote to a human. A rule with no
history behind it never fires, and a rule fed a handful of prices fires on noise,
so every product is seeded with at least
:data:`DEFAULT_OBSERVATIONS` observations — enough that a sample standard
deviation means something.

**Prices are lognormal, not normal.** Unit prices are strictly positive and
right-skewed: a generic tablet quoted at 1.5x the market is common, at -0.5x is
impossible. Drawing from a normal distribution would put mass below zero and
would make the lower bound of a ±2.5σ band negative for the cheapest half of the
catalogue, which is precisely where the rule needs to be able to fire.

**Everything is deterministic.** The per-product mean, the draws around it and
the observation timestamps all come from a stream keyed by
``(seed, product identity)``, hashed with blake2b rather than :func:`hash`,
which is salted per process. Two runs of the seeder on two machines produce
byte-identical prices; that is what makes an evaluation number reproducible.
"""

from __future__ import annotations

import hashlib
import math
import random
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Final
from uuid import UUID

from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.price_models import PriceHistory
from titrate.domain.seed.catalogue import render_strength
from titrate.infra.clock import Clock, SystemClock

__all__ = [
    "DEFAULT_OBSERVATIONS",
    "DEFAULT_SEED",
    "InsufficientPriceHistoryError",
    "Observation",
    "generate_observations",
    "price_band",
    "seed_price_history",
]

# Spec §8.1 wants "the trailing mean". Thirty-six monthly-ish observations is
# three years of trailing data and comfortably above the thirty the exit
# criterion requires, so a later trim to a 24-month window still leaves a usable
# sample.
DEFAULT_OBSERVATIONS: Final = 36
DEFAULT_SEED: Final = 20260105
HISTORY_WINDOW_DAYS: Final = 1095
SEED_CURRENCY: Final = "USD"

# The shape parameter of the lognormal, i.e. the standard deviation of
# log(price). 0.18 puts roughly 95% of observations within ±43% of the median —
# wide enough that a 2.5σ band is not hair-trigger, tight enough that a price
# double the market still lands outside it.
PRICE_LOG_SIGMA: Final = 0.18

MONEY = Decimal("0.0001")
_MIN_PRICE = Decimal("0.0001")

# Plausible per-unit USD price ranges by dosage form. A "unit" is one tablet, one
# capsule, one vial, one bottle — whatever the quote is priced per. These are
# orders of magnitude, not a price list: what the risk rule needs is a band whose
# width is proportional to a realistic level, not a correct level.
_FORM_PRICE_RANGE: Final[dict[str | None, tuple[float, float]]] = {
    "tablet": (0.008, 0.60),
    "capsule": (0.015, 0.90),
    "suppository": (0.10, 1.20),
    "oral_solution": (0.30, 4.00),
    "suspension": (0.35, 5.00),
    "syrup": (0.30, 3.50),
    "powder": (0.20, 6.00),
    "injection": (0.35, 14.00),
    "infusion": (0.60, 18.00),
    "cream": (0.40, 3.50),
    "ointment": (0.40, 3.50),
    "gel": (0.40, 3.50),
    "drops": (0.50, 6.00),
    None: (0.10, 5.00),
}


class InsufficientPriceHistoryError(ValueError):
    """Raised when a product has too little history for a band to mean anything.

    Fewer than two observations leaves the sample standard deviation undefined.
    Callers in the risk layer must treat this as "no band, therefore no finding"
    — inventing a band from one observation would make every second quote for a
    new product look anomalous.
    """


@dataclass(frozen=True)
class Observation:
    """One generated price point, before it becomes a row."""

    unit_price: Decimal
    observed_at: datetime


def _stream(*parts: object) -> random.Random:
    """A random stream keyed by ``parts``, stable across processes and machines."""
    material = "|".join(str(part) for part in parts).encode()
    digest = hashlib.blake2b(material, digest_size=16).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _quantize(value: Decimal) -> Decimal:
    quantized = value.quantize(MONEY, rounding=ROUND_HALF_UP)
    return quantized if quantized >= _MIN_PRICE else _MIN_PRICE


def generate_observations(
    identity: str,
    *,
    dosage_form: str | None,
    anchor: datetime,
    seed: int = DEFAULT_SEED,
    count: int = DEFAULT_OBSERVATIONS,
) -> list[Observation]:
    """The price series for one product. Pure: no database, no wall clock.

    ``identity`` is the product's stable key rather than its UUID, because the
    UUID is generated server-side and would change on a re-seed of an empty
    database — which would silently change every price in the corpus.

    Observations run backwards from ``anchor`` over
    :data:`HISTORY_WINDOW_DAYS`, evenly spaced with jitter, so the series is
    genuinely trailing rather than a cluster at one instant.
    """
    if count < 2:
        raise ValueError(f"a price series needs at least two observations; got {count}")

    rng = _stream(seed, identity)
    low, high = _FORM_PRICE_RANGE.get(dosage_form, _FORM_PRICE_RANGE[None])
    # Log-uniform rather than uniform over the range: the interesting spread
    # across a catalogue is multiplicative, and a uniform draw would pile the
    # majority of products near the expensive end of every band.
    mean_price = math.exp(rng.uniform(math.log(low), math.log(high)))
    # Shift so that the *arithmetic* mean of the lognormal is mean_price; without
    # the -sigma^2/2 term the seeded mean drifts systematically above the level
    # the ranges above describe.
    mu = math.log(mean_price) - (PRICE_LOG_SIGMA**2) / 2

    spacing = HISTORY_WINDOW_DAYS / count
    observations: list[Observation] = []
    for index in range(count):
        price = math.exp(mu + PRICE_LOG_SIGMA * rng.gauss(0.0, 1.0))
        offset_days = spacing * index + rng.uniform(0.0, spacing * 0.6)
        observations.append(
            Observation(
                unit_price=_quantize(Decimal(repr(price))),
                observed_at=anchor - timedelta(days=offset_days),
            )
        )
    observations.sort(key=lambda observation: observation.observed_at)
    return observations


def _identity(product: CatalogueProduct) -> str:
    """The product's stable key, rendered. Shares ``render_strength`` with the loader
    so that the price stream is keyed by the same identity the catalogue dedupes on."""
    return "|".join(
        (
            product.inn_normalised,
            render_strength(product.strength_value) or "",
            product.strength_unit or "",
            product.dosage_form or "",
        )
    )


def seed_price_history(
    session: Session,
    *,
    clock: Clock | None = None,
    seed: int = DEFAULT_SEED,
    observations: int = DEFAULT_OBSERVATIONS,
) -> int:
    """Give every catalogue product a price series it does not already have.

    Idempotent: a product already holding at least ``observations`` rows is
    skipped entirely, so a second pass inserts nothing. Returns the number of
    rows written.

    ``supplier_id`` is left ``NULL`` — see :class:`~titrate.domain.price_models.PriceHistory`
    for why the seeded series is deliberately unattributed. That is also why this
    seeder runs *before* :mod:`titrate.domain.seed.suppliers`: it has no
    dependency on it.
    """
    anchor = (clock or SystemClock()).now()

    counts = {
        product_id: count
        for product_id, count in session.execute(
            select(PriceHistory.catalogue_product_id, func.count())
            .group_by(PriceHistory.catalogue_product_id)
            .having(func.count() >= observations)
        ).all()
    }

    rows: list[dict[str, object]] = []
    for product in session.execute(select(CatalogueProduct)).scalars():
        if product.id in counts:
            continue
        for observation in generate_observations(
            _identity(product),
            dosage_form=product.dosage_form,
            anchor=anchor,
            seed=seed,
            count=observations,
        ):
            rows.append(
                {
                    "catalogue_product_id": product.id,
                    "unit_price": observation.unit_price,
                    "currency": SEED_CURRENCY,
                    "observed_at": observation.observed_at,
                    "supplier_id": None,
                }
            )

    if rows:
        # A single executemany rather than 12,000 ORM objects: the seeder writes
        # ~350 x 36 rows and building an identity map for them costs more than
        # the insert does.
        session.execute(insert(PriceHistory), rows)
        session.flush()
    return len(rows)


def price_band(
    session: Session,
    product_id: UUID,
    sigma: Decimal = Decimal("2.5"),
    *,
    since: datetime | None = None,
) -> tuple[Decimal, Decimal]:
    """The acceptance band ``(low, high)`` for one catalogue product.

    ``mean ± sigma * s``, where ``s`` is the *sample* standard deviation
    (Bessel-corrected). Sample rather than population because the seeded series
    is a sample of a market, not the market itself, and with n around 36 the
    difference is visible in the fourth decimal place — which is where the
    comparison against ``quote_line.unit_price`` happens.

    Computed in :class:`~decimal.Decimal` end to end. The band is compared
    against a ``numeric(14,4)`` column, and a float round-trip would make the
    rule fire on prices that sit exactly on the boundary.

    The lower bound is clamped at zero: a negative price is not a thing a
    supplier can quote, so a band that admits one is stating a bound it does not
    have.
    """
    statement = select(PriceHistory.unit_price).where(
        PriceHistory.catalogue_product_id == product_id
    )
    if since is not None:
        statement = statement.where(PriceHistory.observed_at >= since)
    prices = list(session.execute(statement).scalars())

    if len(prices) < 2:
        raise InsufficientPriceHistoryError(
            f"catalogue product {product_id} has {len(prices)} price observation(s); "
            "at least 2 are needed for a band"
        )

    count = Decimal(len(prices))
    mean = sum(prices, Decimal(0)) / count
    variance = sum(((price - mean) ** 2 for price in prices), Decimal(0)) / (count - 1)
    deviation = variance.sqrt()

    low = mean - sigma * deviation
    high = mean + sigma * deviation
    return (
        max(Decimal("0"), low).quantize(MONEY, rounding=ROUND_HALF_UP),
        high.quantize(MONEY, rounding=ROUND_HALF_UP),
    )

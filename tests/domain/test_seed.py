"""Seeding: the catalogue, its price history, and the twelve suppliers.

The module seeds once, into a module-scoped connection whose transaction is
rolled back at teardown. Seeding is ~350 products and ~12,600 price observations;
paying for it per test would buy nothing, because every assertion below reads
rather than writes. The one test that does write re-runs the seeders, which is
the property it is checking.

``price_history`` is created by ``0003_price_history_quote_event``. The fixture
created it in-transaction with ``checkfirst=True`` while that migration did not
exist; the shim was deleted at integration, so these assertions now run against
the schema ``alembic upgrade head`` builds rather than one the test built for
itself.
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from difflib import SequenceMatcher

import pytest
from sqlalchemy import Engine, func, select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain.enums import PersonaName
from titrate.domain.models import CatalogueProduct, Supplier
from titrate.domain.normalise import normalise_inn
from titrate.domain.price_models import PriceHistory
from titrate.domain.schemas import DosageForm
from titrate.domain.seed import seed_all
from titrate.domain.seed.catalogue import (
    MAX_SYNONYMS,
    MIN_SYNONYMS,
    load_rows,
    misspell,
    product_key,
)
from titrate.domain.seed.price_history import (
    DEFAULT_OBSERVATIONS,
    DEFAULT_SEED,
    InsufficientPriceHistoryError,
    generate_observations,
    price_band,
    seed_price_history,
)
from titrate.domain.seed.suppliers import (
    SUPPLIER_SPECS,
    approval_is_current,
    persona_seed_for,
    seed_suppliers,
)

# Enough to be representative of the WHO EML rather than a toy list.
MIN_CATALOGUE_SIZE = 200
# A "misspelling" further from the INN than this is a different word, and the
# fuzzy tier would be right to reject it.
MIN_MISSPELLING_RATIO = 0.75


def levenshtein(left: str, right: str) -> int:
    """Edit distance, computed here so the assertion does not lean on the code under test."""
    previous = list(range(len(right) + 1))
    for i, left_char in enumerate(left, start=1):
        current = [i]
        for j, right_char in enumerate(right, start=1):
            current.append(
                min(
                    previous[j] + 1,
                    current[j - 1] + 1,
                    previous[j - 1] + (left_char != right_char),
                )
            )
        previous = current
    return previous[-1]


@pytest.fixture(scope="module")
def seeded(db_engine: Engine) -> Iterator[Session]:
    """A fully seeded session on a transaction rolled back when the module ends."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        seed_all(session, clock=_FixedClock(VIRTUAL_EPOCH))
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


class _FixedClock:
    """A clock frozen at one instant. Not VirtualClock — nothing here advances time."""

    __slots__ = ("_when",)

    def __init__(self, when: datetime) -> None:
        self._when = when

    def now(self) -> datetime:
        return self._when


# --------------------------------------------------------------------- catalogue


def test_the_data_file_holds_at_least_two_hundred_representative_products() -> None:
    rows = load_rows()
    assert len(rows) >= MIN_CATALOGUE_SIZE
    keys = {
        product_key(row.inn_normalised, row.strength_value, row.strength_unit, row.dosage_form)
        for row in rows
    }
    # Distinct keys, or the loader's idempotency check would silently drop rows.
    assert len(keys) == len(rows)


def test_catalogue_is_loaded_with_normalised_inns(seeded: Session) -> None:
    products = list(seeded.execute(select(CatalogueProduct)).scalars())
    assert len(products) >= MIN_CATALOGUE_SIZE
    for product in products:
        assert product.inn_normalised == normalise_inn(product.inn)[0]
        assert product.inn_normalised != ""


def test_every_dosage_form_is_a_known_family_or_null(seeded: Session) -> None:
    forms = set(seeded.execute(select(CatalogueProduct.dosage_form).distinct()).scalars())
    known = {form.value for form in DosageForm} - {DosageForm.UNKNOWN.value}
    assert forms - {None} <= known
    # UNKNOWN is stored as NULL, never as the literal string.
    assert DosageForm.UNKNOWN.value not in forms


def test_every_product_has_between_two_and_five_synonyms(seeded: Session) -> None:
    for synonyms in seeded.execute(select(CatalogueProduct.synonyms)).scalars():
        assert MIN_SYNONYMS <= len(synonyms) <= MAX_SYNONYMS


def test_every_product_has_a_synonym_that_is_a_misspelling_of_its_inn(
    seeded: Session,
) -> None:
    """The fuzzy tier's corpus has to exist before the tier can be measured.

    A misspelling is a string that is *not* the INN (edit distance > 0) but is
    close enough that a trigram matcher should still reach it.
    """
    rows = seeded.execute(select(CatalogueProduct.inn, CatalogueProduct.synonyms)).all()
    assert rows

    for inn, synonyms in rows:
        target = inn.lower()
        misspellings = [
            synonym
            for synonym in synonyms
            if (candidate := synonym.lower()) != target
            and levenshtein(candidate, target) > 0
            and SequenceMatcher(None, target, candidate).ratio() >= MIN_MISSPELLING_RATIO
        ]
        assert misspellings, f"{inn!r} has no plausible misspelling among {synonyms}"


def test_misspellings_are_deterministic() -> None:
    for name in ("amoxicillin", "artemether + lumefantrine", "morphine sulfate"):
        assert misspell(name) == misspell(name)
        assert misspell(name) != name


# ------------------------------------------------------------------- idempotency


def test_seeding_twice_changes_nothing(seeded: Session) -> None:
    """Re-running the seeders must be a no-op, row for row and timestamp for timestamp."""
    before_products = {
        row.id: (row.inn, tuple(row.synonyms), row.created_at)
        for row in seeded.execute(select(CatalogueProduct)).scalars()
    }
    before_suppliers = {
        row.id: (row.email, row.persona, row.persona_seed, row.approved_until, row.created_at)
        for row in seeded.execute(select(Supplier)).scalars()
    }
    before_prices = seeded.execute(select(func.count()).select_from(PriceHistory)).scalar_one()

    # A different clock instant, to prove idempotency is not an accident of the
    # two runs happening to compute the same dates.
    outcome = seed_all(seeded, clock=_FixedClock(VIRTUAL_EPOCH + timedelta(days=400)))
    seeded.expire_all()

    assert outcome.products_inserted == 0
    assert outcome.price_observations_inserted == 0
    assert outcome.suppliers_inserted == 0
    assert outcome.changed_nothing

    after_products = {
        row.id: (row.inn, tuple(row.synonyms), row.created_at)
        for row in seeded.execute(select(CatalogueProduct)).scalars()
    }
    after_suppliers = {
        row.id: (row.email, row.persona, row.persona_seed, row.approved_until, row.created_at)
        for row in seeded.execute(select(Supplier)).scalars()
    }
    after_prices = seeded.execute(select(func.count()).select_from(PriceHistory)).scalar_one()

    assert after_products == before_products
    assert after_suppliers == before_suppliers
    assert after_prices == before_prices


def test_a_second_price_pass_adds_nothing_even_with_a_different_seed(
    seeded: Session,
) -> None:
    """Idempotency is by presence, not by value: a product with history is left alone."""
    before = seeded.execute(select(func.count()).select_from(PriceHistory)).scalar_one()
    written = seed_price_history(seeded, clock=_FixedClock(VIRTUAL_EPOCH), seed=DEFAULT_SEED + 1)
    after = seeded.execute(select(func.count()).select_from(PriceHistory)).scalar_one()
    assert written == 0
    assert after == before


# ----------------------------------------------------------------- price history


def test_every_product_has_at_least_thirty_price_observations(seeded: Session) -> None:
    counts = seeded.execute(
        select(PriceHistory.catalogue_product_id, func.count()).group_by(
            PriceHistory.catalogue_product_id
        )
    ).all()
    product_count = seeded.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one()

    assert len(counts) == product_count, "some catalogue product has no price history at all"
    assert min(count for _, count in counts) >= 30


def test_price_observations_are_positive_trailing_and_in_one_currency(
    seeded: Session,
) -> None:
    rows = seeded.execute(
        select(PriceHistory.unit_price, PriceHistory.currency, PriceHistory.observed_at)
    ).all()
    assert all(price > Decimal("0") for price, _, _ in rows)
    assert {currency for _, currency, _ in rows} == {"USD"}
    assert all(observed_at <= VIRTUAL_EPOCH for _, _, observed_at in rows)
    # Trailing, not clustered: the oldest observation is genuinely old.
    assert min(observed_at for _, _, observed_at in rows) < VIRTUAL_EPOCH - timedelta(days=365)


def test_a_fixed_seed_reproduces_identical_prices() -> None:
    anchor = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)
    first = generate_observations("paracetamol|500|mg|tablet", dosage_form="tablet", anchor=anchor)
    second = generate_observations("paracetamol|500|mg|tablet", dosage_form="tablet", anchor=anchor)
    other = generate_observations("ibuprofen|400|mg|tablet", dosage_form="tablet", anchor=anchor)

    assert first == second
    assert len(first) == DEFAULT_OBSERVATIONS
    assert [observation.unit_price for observation in first] != [
        observation.unit_price for observation in other
    ]


def test_seeded_rows_match_the_pure_generator(seeded: Session) -> None:
    """The rows in the table are the generator's output, not a reshuffling of it."""
    product = _paracetamol_500mg_tablet(seeded)
    stored = sorted(
        seeded.execute(
            select(PriceHistory.unit_price).where(PriceHistory.catalogue_product_id == product.id)
        ).scalars()
    )
    expected = sorted(
        observation.unit_price
        for observation in generate_observations(
            "paracetamol|500|mg|tablet",
            dosage_form="tablet",
            anchor=VIRTUAL_EPOCH,
            seed=DEFAULT_SEED,
            count=DEFAULT_OBSERVATIONS,
        )
    )
    assert stored == expected


def test_price_band_matches_a_hand_computed_value(seeded: Session) -> None:
    """The band is mean ± 2.5 sample standard deviations, to the fourth decimal.

    Checked two ways: against ``statistics`` — an implementation with nothing in
    common with :func:`price_band` — and against the literal the fixed seed
    produces, so a change in the distribution cannot pass unnoticed.
    """
    product = _paracetamol_500mg_tablet(seeded)
    prices = list(
        seeded.execute(
            select(PriceHistory.unit_price).where(PriceHistory.catalogue_product_id == product.id)
        ).scalars()
    )
    assert len(prices) == DEFAULT_OBSERVATIONS

    as_floats = [float(price) for price in prices]
    mean = statistics.fmean(as_floats)
    deviation = statistics.stdev(as_floats)
    expected_low = mean - 2.5 * deviation
    expected_high = mean + 2.5 * deviation

    low, high = price_band(seeded, product.id, Decimal("2.5"))
    # 1e-4 is the resolution of numeric(14,4), i.e. the quantum price_band rounds
    # to. Anything looser would not be checking the arithmetic.
    assert float(low) == pytest.approx(expected_low, abs=1e-4)
    assert float(high) == pytest.approx(expected_high, abs=1e-4)

    # The values the committed seed actually produces, pinned.
    assert (low, high) == (Decimal("0.0053"), Decimal("0.0125"))
    # And the level is what the generator was asked for, not a coincidence.
    assert low < Decimal(str(round(mean, 4))) < high


def test_price_band_widens_with_sigma(seeded: Session) -> None:
    product = _paracetamol_500mg_tablet(seeded)
    narrow_low, narrow_high = price_band(seeded, product.id, Decimal("1.0"))
    wide_low, wide_high = price_band(seeded, product.id, Decimal("2.5"))
    assert wide_low < narrow_low
    assert wide_high > narrow_high


def test_price_band_refuses_to_invent_a_band_without_history(seeded: Session) -> None:
    orphan = CatalogueProduct(
        inn="nonesuchamide",
        inn_normalised="nonesuchamide",
        strength_value=Decimal("1"),
        strength_unit="mg",
        dosage_form="tablet",
        synonyms=["nonesuchamid"],
    )
    seeded.add(orphan)
    seeded.flush()
    try:
        with pytest.raises(InsufficientPriceHistoryError):
            price_band(seeded, orphan.id)
    finally:
        seeded.delete(orphan)
        seeded.flush()


def _paracetamol_500mg_tablet(session: Session) -> CatalogueProduct:
    product = session.execute(
        select(CatalogueProduct).where(
            CatalogueProduct.inn_normalised == "paracetamol",
            CatalogueProduct.strength_value == Decimal("500"),
            CatalogueProduct.strength_unit == "mg",
            CatalogueProduct.dosage_form == "tablet",
        )
    ).scalar_one()
    return product


# --------------------------------------------------------------------- suppliers


def test_twelve_suppliers_across_varied_countries(seeded: Session) -> None:
    suppliers = list(seeded.execute(select(Supplier)).scalars())
    assert len(suppliers) == 12
    assert len({supplier.country for supplier in suppliers}) == 12
    assert all(supplier.email.endswith(".example") for supplier in suppliers)


def test_exactly_three_suppliers_fail_the_approval_check(seeded: Session) -> None:
    """Two unapproved and one lapsed — the two limbs of SUPPLIER_NOT_APPROVED."""
    on_date = VIRTUAL_EPOCH.date()
    suppliers = list(seeded.execute(select(Supplier)).scalars())

    failing = [s for s in suppliers if not approval_is_current(s, on_date)]
    assert len(failing) == 3

    unapproved = [s for s in failing if not s.is_approved]
    lapsed = [
        s
        for s in failing
        if s.is_approved and s.approved_until is not None and s.approved_until < on_date
    ]
    assert len(unapproved) == 2
    assert len(lapsed) == 1


def test_all_seven_personas_are_represented(seeded: Session) -> None:
    personas = Counter(seeded.execute(select(Supplier.persona)).scalars())
    assert set(personas) == {persona.value for persona in PersonaName}
    assert sum(personas.values()) == 12


def test_persona_seeds_are_fixed_and_distinct(seeded: Session) -> None:
    suppliers = list(seeded.execute(select(Supplier)).scalars())
    seeds = {supplier.name: supplier.persona_seed for supplier in suppliers}
    assert len(set(seeds.values())) == 12
    for name, seed in seeds.items():
        assert seed == persona_seed_for(name)
        assert seed > 0


def test_supplier_seeding_is_keyed_on_email(seeded: Session) -> None:
    assert len({spec.email for spec in SUPPLIER_SPECS}) == len(SUPPLIER_SPECS)
    assert seed_suppliers(seeded, clock=_FixedClock(VIRTUAL_EPOCH)) == 0

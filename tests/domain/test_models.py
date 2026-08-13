"""Persistence behaviour of the spec §3 tables, and the shape of the status graph.

These tests assert on real PostgreSQL, not on the ORM's opinion of itself: the
uniqueness and check constraints are checked by making the database reject a
write, because a constraint that exists only in ``__table_args__`` and never
reached a migration would pass any purely in-Python assertion.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, date, datetime
from decimal import Decimal
from uuid import UUID

import pytest
from sqlalchemy import inspect, text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from titrate.domain.enums import (
    ALLOWED_TRANSITIONS,
    TERMINAL_STATUSES,
    MatchTier,
    PersonaName,
    QuoteStatus,
    SourceType,
)
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier

RECEIVED_AT = datetime(2026, 1, 5, 9, 0, tzinfo=UTC)


@pytest.fixture
def session(db_session: Session) -> Iterator[Session]:
    """``db_session``, on a schema built by ``alembic upgrade head``.

    This fixture used to create the spec §3 tables itself, because the models
    landed a wave before their migration was allowed to. The Wave 1 revision
    ``0002_core_tables`` now creates them, so the scaffolding is gone and these
    tests run against the same migrated schema production does — which is the
    only version of them that can catch a constraint that never reached a
    migration.
    """
    yield db_session


def make_supplier(session: Session, **overrides: object) -> Supplier:
    fields: dict[str, object] = {
        "name": "Aurobindo Pharma Ltd",
        "email": "quotes@aurobindo.example",
        "country": "IN",
        "is_approved": True,
        "approved_until": date(2027, 6, 30),
        "persona": PersonaName.PARTIAL,
        "persona_seed": 4711,
    }
    fields.update(overrides)
    supplier = Supplier(**fields)
    session.add(supplier)
    session.flush()
    return supplier


def make_quote(session: Session, supplier: Supplier, **overrides: object) -> Quote:
    fields: dict[str, object] = {
        "supplier_id": supplier.id,
        "source_type": SourceType.PDF,
        "source_uri": "fixtures/quotes/q-0001.pdf",
        "raw_text": "QUOTATION 0001\nParacetamol 500mg tablets, 30s, qty 10000 @ 0.0125 USD",
        "received_at": RECEIVED_AT,
    }
    fields.update(overrides)
    quote = Quote(**fields)
    session.add(quote)
    session.flush()
    return quote


class TestRoundTrip:
    def test_catalogue_product_round_trips(self, session: Session) -> None:
        product = CatalogueProduct(
            inn="Paracetamol",
            inn_normalised="paracetamol",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form="tablet",
            route="oral",
            atc_code="N02BE01",
            synonyms=["Panadol", "Acetaminophen", "paracetemol"],
        )
        session.add(product)
        session.flush()
        session.expire(product)

        assert isinstance(product.id, UUID)
        assert product.inn_normalised == "paracetamol"
        assert product.strength_value == Decimal("500")
        assert product.synonyms == ["Panadol", "Acetaminophen", "paracetemol"]
        assert product.created_at.tzinfo is not None

    def test_catalogue_product_defaults_synonyms_to_an_empty_array(self, session: Session) -> None:
        product = CatalogueProduct(inn="Amoxicillin", inn_normalised="amoxicillin")
        session.add(product)
        session.flush()
        session.expire(product)

        # Not NULL: the fuzzy tier searches this column and "no synonyms" is a
        # known fact about the product, not missing information.
        assert product.synonyms == []

    def test_supplier_round_trips(self, session: Session) -> None:
        supplier = make_supplier(session, persona=PersonaName.EVASIVE_ON_PRICE, persona_seed=99)
        session.expire(supplier)

        assert isinstance(supplier.id, UUID)
        assert supplier.persona == PersonaName.EVASIVE_ON_PRICE
        assert supplier.persona_seed == 99
        assert supplier.approved_until == date(2027, 6, 30)
        assert supplier.is_approved is True
        assert supplier.created_at.tzinfo is not None

    def test_supplier_is_not_approved_by_default(self, session: Session) -> None:
        supplier = Supplier(
            name="Unknown Trading Co",
            email="sales@unknown.example",
            persona=PersonaName.SILENT,
            persona_seed=1,
        )
        session.add(supplier)
        session.flush()
        session.expire(supplier)

        assert supplier.is_approved is False

    def test_quote_round_trips_and_keeps_received_at_on_the_virtual_clock(
        self, session: Session
    ) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)
        session.expire(quote)

        assert isinstance(quote.id, UUID)
        assert quote.supplier_id == supplier.id
        assert quote.source_type == SourceType.PDF
        assert quote.status is QuoteStatus.RECEIVED
        assert quote.received_at == RECEIVED_AT
        assert quote.received_at.tzinfo is not None
        # received_at is virtual (spec §6) and created_at is wall time; nothing
        # may quietly wire the first to the second.
        assert quote.created_at != quote.received_at

    def test_quote_line_round_trips(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)
        product = CatalogueProduct(inn="Paracetamol", inn_normalised="paracetamol")
        session.add(product)
        session.flush()

        line = QuoteLine(
            quote_id=quote.id,
            line_no=1,
            product_text="Paracetamol tabs 500 mg",
            inn="paracetamol",
            strength_value=Decimal("500"),
            strength_unit="mg",
            dosage_form="tablet",
            pack_size=30,
            quantity=10_000,
            unit_price=Decimal("0.0125"),
            currency="USD",
            incoterm="CIF",
            lead_time_days=45,
            shelf_life_months=30,
            matched_product_id=product.id,
            match_tier=MatchTier.EXACT,
            confidence=Decimal("1.000"),
            field_confidence={"unit_price": 0.95, "quantity": 0.9},
        )
        session.add(line)
        session.flush()
        session.expire(line)

        assert isinstance(line.id, UUID)
        # numeric(14,4): the fourth decimal place survives, because unit prices
        # on high-volume generics are quoted in fractions of a cent.
        assert line.unit_price == Decimal("0.0125")
        assert line.confidence == Decimal("1.000")
        assert line.currency == "USD"
        assert line.field_confidence == {"unit_price": 0.95, "quantity": 0.9}
        assert line.matched_product_id == product.id

    def test_quote_relationship_loads_lines_in_line_order(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)
        session.add_all(
            [
                QuoteLine(quote_id=quote.id, line_no=3),
                QuoteLine(quote_id=quote.id, line_no=1),
                QuoteLine(quote_id=quote.id, line_no=2),
            ]
        )
        session.flush()
        session.expire(quote)

        assert [line.line_no for line in quote.lines] == [1, 2, 3]
        assert quote.supplier.name == supplier.name


class TestConstraints:
    def test_line_no_is_unique_within_a_quote(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)
        session.add(QuoteLine(quote_id=quote.id, line_no=1))
        session.flush()

        session.add(QuoteLine(quote_id=quote.id, line_no=1))
        with pytest.raises(IntegrityError) as excinfo:
            session.flush()
        assert "quote_id" in str(excinfo.value)
        session.rollback()

    def test_the_same_line_no_is_fine_on_a_different_quote(self, session: Session) -> None:
        supplier = make_supplier(session)
        first = make_quote(session, supplier)
        second = make_quote(session, supplier, source_uri="fixtures/quotes/q-0002.pdf")
        session.add_all(
            [
                QuoteLine(quote_id=first.id, line_no=1),
                QuoteLine(quote_id=second.id, line_no=1),
            ]
        )
        session.flush()  # uniqueness is (quote_id, line_no), not line_no alone

    def test_an_invalid_status_is_rejected_by_the_check_constraint(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)

        # Reaching past the read-only property to the private column is exactly
        # what the check constraint is the last line of defence against.
        quote._status = "ALMOST_ACCEPTED"
        with pytest.raises(IntegrityError) as excinfo:
            session.flush()
        assert "status" in str(excinfo.value)
        session.rollback()

    def test_status_is_read_only_on_the_orm_object(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)

        # Prompt 10's QuoteRepository.transition() is the only writer; spec §3.4
        # requires every status change to be accompanied by a quote_event row,
        # and an assignable attribute would make that a convention rather than a
        # guarantee.
        with pytest.raises(AttributeError):
            quote.status = QuoteStatus.EXTRACTED  # type: ignore[misc]

    def test_an_invalid_persona_is_rejected(self, session: Session) -> None:
        session.add(
            Supplier(
                name="Bad Persona Ltd",
                email="x@example.com",
                persona="enthusiastic",
                persona_seed=1,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

    def test_an_invalid_match_tier_is_rejected(self, session: Session) -> None:
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)

        session.add(QuoteLine(quote_id=quote.id, line_no=1, match_tier="vibes"))
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()

    def test_an_invalid_source_type_is_rejected(self, session: Session) -> None:
        supplier = make_supplier(session)
        session.add(
            Quote(
                supplier_id=supplier.id,
                source_type="fax",
                source_uri="fixtures/quotes/q-0003.tif",
                raw_text="...",
                received_at=RECEIVED_AT,
            )
        )
        with pytest.raises(IntegrityError):
            session.flush()
        session.rollback()


class TestAbsenceIsLegal:
    def test_a_line_with_every_extracted_field_null_persists(self, session: Session) -> None:
        """An empty line is the input to the chase loop, not an error.

        A supplier who sends a product name and nothing else produces exactly
        this row; the outstanding-field logic reads the NULLs and asks for them.
        """
        supplier = make_supplier(session)
        quote = make_quote(session, supplier)

        line = QuoteLine(quote_id=quote.id, line_no=1)
        session.add(line)
        session.flush()
        session.expire(line)

        extracted = (
            "product_text",
            "inn",
            "strength_value",
            "strength_unit",
            "dosage_form",
            "pack_size",
            "quantity",
            "unit_price",
            "currency",
            "incoterm",
            "lead_time_days",
            "shelf_life_months",
            "matched_product_id",
            "match_tier",
            "confidence",
            "field_confidence",
        )
        assert all(getattr(line, name) is None for name in extracted)

    def test_every_extracted_column_is_declared_nullable(self) -> None:
        """Guard against a later wave tightening one of these to NOT NULL."""
        columns = QuoteLine.__table__.columns
        identity = {"id", "quote_id", "line_no"}
        offenders = [c.name for c in columns if c.name not in identity and not c.nullable]
        assert offenders == []


class TestSchemaObjects:
    """The indexes spec §3.1 and Prompt 07 call for, checked against the database."""

    def test_expected_indexes_exist(self, session: Session) -> None:
        inspector = inspect(session.get_bind())
        for table, expected in {
            "catalogue_product": {
                "ix_catalogue_product_inn_normalised_trgm",
                "ix_catalogue_product_synonyms_gin",
            },
            "quote": {"ix_quote_status", "ix_quote_supplier_id"},
            "quote_line": {"ix_quote_line_quote_id"},
        }.items():
            names = {index["name"] for index in inspector.get_indexes(table)}
            assert expected <= names, f"{table} is missing {expected - names}"

    def test_the_inn_normalised_index_is_a_trigram_gin(self, session: Session) -> None:
        definition = session.execute(
            text(
                "SELECT indexdef FROM pg_indexes "
                "WHERE indexname = 'ix_catalogue_product_inn_normalised_trgm'"
            )
        ).scalar_one()
        assert "USING gin" in definition
        assert "gin_trgm_ops" in definition


class TestStatusGraph:
    """``ALLOWED_TRANSITIONS`` is what Prompt 10's transition guard validates against."""

    def test_every_status_is_a_key(self) -> None:
        assert set(ALLOWED_TRANSITIONS) == set(QuoteStatus)

    def test_every_target_is_a_real_status(self) -> None:
        targets = {target for targets in ALLOWED_TRANSITIONS.values() for target in targets}
        assert targets <= set(QuoteStatus)

    def test_no_state_is_unreachable_from_received(self) -> None:
        reached = {QuoteStatus.RECEIVED}
        frontier = [QuoteStatus.RECEIVED]
        while frontier:
            for target in ALLOWED_TRANSITIONS[frontier.pop()]:
                if target not in reached:
                    reached.add(target)
                    frontier.append(target)
        assert reached == set(QuoteStatus), f"unreachable: {set(QuoteStatus) - reached}"

    def test_no_status_transitions_to_itself(self) -> None:
        # Re-entering a status is still a state change and needs its own event,
        # so it goes round the graph rather than looping silently in place.
        assert [s for s, targets in ALLOWED_TRANSITIONS.items() if s in targets] == []

    def test_terminal_states_are_exactly_the_three_the_spec_names(self) -> None:
        assert set(TERMINAL_STATUSES) == {
            QuoteStatus.ACCEPTED,
            QuoteStatus.REJECTED,
            QuoteStatus.ABANDONED,
        }

    def test_every_non_terminal_state_can_reach_a_terminal_one(self) -> None:
        for status in QuoteStatus:
            reached = {status}
            frontier = [status]
            while frontier:
                for target in ALLOWED_TRANSITIONS[frontier.pop()]:
                    if target not in reached:
                        reached.add(target)
                        frontier.append(target)
            assert reached & TERMINAL_STATUSES, f"{status} can never terminate"


class TestPersonaTaxonomy:
    def test_there_are_exactly_the_seven_personas_from_the_spec(self) -> None:
        assert {p.value for p in PersonaName} == {
            "cooperative",
            "partial",
            "silent",
            "evasive_on_price",
            "misunderstands",
            "contradictory",
            "verbose",
        }

    def test_match_tier_mirrors_seam_i4(self) -> None:
        assert [t.value for t in MatchTier] == ["exact", "fuzzy", "embedding", "llm", "none"]

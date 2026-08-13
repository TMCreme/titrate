"""The repository layer, and the guard that makes spec §3.4 true.

The transition tests are the reason this module exists. "Status is never mutated
without an event" is a claim about *transactions*, so it is tested by making the
database fail mid-flush and then asking PostgreSQL — in raw SQL, past the ORM's
identity map — what actually survived. An assertion on the objects in the session
would pass just as happily against a repository that wrote the status change and
the event in two separate transactions, which is exactly the bug worth catching.
"""

from __future__ import annotations

import ast
from collections import deque
from collections.abc import Iterator
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain import repositories as repositories_module
from titrate.domain.enums import ALLOWED_TRANSITIONS, TERMINAL_STATUSES, PersonaName, QuoteStatus
from titrate.domain.errors import (
    DuplicateLineNumber,
    InvalidTransition,
    QuoteLineNotFound,
    QuoteNotFound,
    SupplierNotFound,
    UnknownField,
)
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, Supplier
from titrate.domain.repositories import (
    EXTRACTED_LINE_COLUMNS,
    CatalogueRepository,
    NewQuote,
    QuoteRepository,
    SupplierRepository,
)
from titrate.domain.schemas import DosageForm, ExtractedLine, Incoterm
from titrate.infra.clock import VirtualClock

SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "titrate"


@pytest.fixture
def session(db_session: Session) -> Iterator[Session]:
    """``db_session`` under a local name, on the migrated schema.

    ``quote_event`` was created inside this fixture with ``checkfirst=True``
    while the wave migration did not exist yet. The migration
    (``0003_price_history_quote_event``) landed at integration and the shim was
    deleted, which is what turns these tests from "the ORM agrees with itself"
    into "the deployed schema refuses the write" — the atomicity test depends on
    the real ``ck_quote_event_event_type_allowed`` firing.
    """
    yield db_session


@pytest.fixture
def repo(virtual_clock: VirtualClock) -> QuoteRepository:
    return QuoteRepository(virtual_clock)


def make_supplier(session: Session, **overrides: Any) -> Supplier:  # noqa: ANN401
    fields: dict[str, Any] = {
        "name": "Cipla Ltd",
        "email": "quotes@cipla.example",
        "country": "IN",
        "is_approved": True,
        "approved_until": date(2027, 6, 30),
        "persona": PersonaName.COOPERATIVE,
        "persona_seed": 17,
    }
    fields.update(overrides)
    supplier = Supplier(**fields)
    session.add(supplier)
    session.flush()
    return supplier


def new_quote(supplier: Supplier, **overrides: Any) -> NewQuote:  # noqa: ANN401
    fields: dict[str, Any] = {
        "supplier_id": supplier.id,
        "source_type": "pdf",
        "source_uri": "fixtures/quotes/q-0007.pdf",
        "raw_text": "QUOTATION 0007\nAmoxicillin 500mg caps, 100s, qty 5000 @ 0.0410 USD",
    }
    fields.update(overrides)
    return NewQuote(**fields)


def stored_status(session: Session, quote_id: UUID) -> str:
    """The status PostgreSQL holds, read past the ORM's identity map."""
    return str(
        session.execute(
            text("SELECT status FROM quote WHERE id = :id"), {"id": quote_id}
        ).scalar_one()
    )


def stored_event_count(session: Session, quote_id: UUID) -> int:
    return int(
        session.execute(
            text("SELECT count(*) FROM quote_event WHERE quote_id = :id"), {"id": quote_id}
        ).scalar_one()
    )


# Every edge of the spec §3.4 graph, and the shortest way to reach its source
# state from RECEIVED. Derived from ALLOWED_TRANSITIONS rather than listed, so an
# edge added to the graph without a test is impossible.
ALL_EDGES: list[tuple[QuoteStatus, QuoteStatus]] = [
    (source, target)
    for source, targets in ALLOWED_TRANSITIONS.items()
    for target in sorted(targets)
]


def shortest_path_from_received(target: QuoteStatus) -> list[QuoteStatus]:
    """The statuses to walk through to get a fresh quote into ``target``."""
    if target is QuoteStatus.RECEIVED:
        return []
    queue: deque[list[QuoteStatus]] = deque([[]])
    seen = {QuoteStatus.RECEIVED}
    while queue:
        path = queue.popleft()
        current = path[-1] if path else QuoteStatus.RECEIVED
        for successor in sorted(ALLOWED_TRANSITIONS[current]):
            if successor in seen:
                continue
            if successor is target:
                return [*path, successor]
            seen.add(successor)
            queue.append([*path, successor])
    raise AssertionError(f"{target} is unreachable from RECEIVED")


def drive_to(
    repo: QuoteRepository, session: Session, quote_id: UUID, target: QuoteStatus
) -> list[QuoteStatus]:
    path = shortest_path_from_received(target)
    for step in path:
        repo.transition(session, quote_id, step, reason="setup", payload={})
    return path


class TestCreate:
    def test_a_new_quote_starts_in_received(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))

        assert isinstance(quote.id, UUID)
        assert quote.status is QuoteStatus.RECEIVED
        assert stored_status(session, quote.id) == "RECEIVED"

    def test_received_at_comes_from_the_injected_clock(
        self, session: Session, repo: QuoteRepository, virtual_clock: VirtualClock
    ) -> None:
        virtual_clock.advance(timedelta(hours=30))
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))

        # Virtual arrival, not wall time: every deadline in spec §4 is measured
        # from this column.
        assert quote.received_at == VIRTUAL_EPOCH + timedelta(hours=30)

    def test_an_explicit_received_at_wins_over_the_clock(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        arrived = datetime(2026, 2, 1, 8, 30, tzinfo=UTC)
        quote = repo.create(session, new_quote(supplier, received_at=arrived))

        assert quote.received_at == arrived

    def test_a_naive_received_at_is_refused(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        with pytest.raises(ValueError, match="timezone-aware"):
            repo.create(session, new_quote(supplier, received_at=datetime(2026, 2, 1, 8, 30)))

    def test_create_also_accepts_a_mapping(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        quote = repo.create(
            session,
            {
                "supplier_id": supplier.id,
                "source_type": "email",
                "source_uri": "imap://inbox/91",
                "raw_text": "Please find our offer attached.",
            },
        )
        assert quote.source_type == "email"

    def test_new_quote_has_no_status_field(self) -> None:
        # The guard starts here: if a caller could name the starting status, a
        # quote could reach any state without an event ever being written.
        assert "status" not in NewQuote.__dataclass_fields__


class TestRead:
    def test_get_returns_none_for_an_unknown_id(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        assert repo.get(session, uuid4()) is None

    def test_require_raises_for_an_unknown_id(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        missing = uuid4()
        with pytest.raises(QuoteNotFound) as caught:
            repo.require(session, missing)
        assert str(missing) in str(caught.value)

    def test_get_with_lines_loads_lines_in_line_order(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.add_lines(
            session,
            quote.id,
            [
                ExtractedLine(line_no=3, product_text="third"),
                ExtractedLine(line_no=1, product_text="first"),
                ExtractedLine(line_no=2, product_text="second"),
            ],
        )
        session.expire_all()

        loaded = repo.get_with_lines(session, quote.id)
        assert loaded is not None
        assert [line.product_text for line in loaded.lines] == ["first", "second", "third"]

    def test_list_by_status_is_ordered_by_virtual_arrival(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        later = repo.create(
            session, new_quote(supplier, received_at=VIRTUAL_EPOCH + timedelta(hours=5))
        )
        earlier = repo.create(session, new_quote(supplier, received_at=VIRTUAL_EPOCH))

        found = repo.list_by_status(session, QuoteStatus.RECEIVED)
        assert [quote.id for quote in found] == [earlier.id, later.id]

    def test_list_by_status_excludes_other_statuses_and_honours_limit(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        stays = repo.create(session, new_quote(supplier))
        moves = repo.create(session, new_quote(supplier))
        repo.transition(session, moves.id, QuoteStatus.EXTRACTED, reason="extracted", payload={})

        received = repo.list_by_status(session, QuoteStatus.RECEIVED)
        assert [quote.id for quote in received] == [stays.id]
        assert [quote.id for quote in repo.list_by_status(session, QuoteStatus.EXTRACTED)] == [
            moves.id
        ]
        assert len(repo.list_by_status(session, QuoteStatus.RECEIVED, 1)) == 1

    def test_list_by_status_rejects_a_non_positive_limit(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        with pytest.raises(ValueError, match="limit must be positive"):
            repo.list_by_status(session, QuoteStatus.RECEIVED, 0)


class TestLines:
    def test_no_extracted_field_is_silently_dropped_on_the_way_to_the_row(self) -> None:
        """Seam I3 and ``quote_line`` carry the same twelve fields.

        ``add_lines`` copies the intersection, so a field added to
        :class:`ExtractedLine` without a column to land in would be dropped
        without a word. This is the test that turns that into a failure —
        the source of the missing column is then either a migration nobody
        wrote or a field that genuinely does not belong on the row, and both
        want a decision rather than silence.
        """
        assert ExtractedLine.extracted_field_names() == EXTRACTED_LINE_COLUMNS

    def test_add_lines_persists_every_shared_field(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        [line] = repo.add_lines(
            session,
            quote.id,
            [
                ExtractedLine(
                    line_no=1,
                    product_text="Amoxicillin 500mg capsules",
                    inn="amoxicillin",
                    strength_value=Decimal("500"),
                    strength_unit="mg",
                    dosage_form=DosageForm.CAPSULE,
                    pack_size=100,
                    quantity=5000,
                    unit_price=Decimal("0.0410"),
                    currency="USD",
                    incoterm=Incoterm.CIP,
                    lead_time_days=45,
                    shelf_life_months=24,
                    source_spans={"unit_price": (61, 67)},
                )
            ],
        )
        session.expire(line)

        assert line.product_text == "Amoxicillin 500mg capsules"
        assert line.strength_value == Decimal("500")
        assert line.dosage_form == "capsule"
        assert line.incoterm == "CIP"
        assert line.unit_price == Decimal("0.0410")
        assert line.currency == "USD"
        assert line.shelf_life_months == 24

    def test_absent_fields_stay_null(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        [line] = repo.add_lines(session, quote.id, [ExtractedLine(product_text="mystery item")])
        session.expire(line)

        # Absence is data (spec §3.5): the NULL set is what gets chased for.
        assert line.unit_price is None
        assert line.quantity is None
        assert line.shelf_life_months is None

    def test_unnumbered_lines_take_the_first_free_numbers(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.add_lines(session, quote.id, [ExtractedLine(line_no=1), ExtractedLine(line_no=3)])
        added = repo.add_lines(session, quote.id, [ExtractedLine(), ExtractedLine()])

        assert [line.line_no for line in added] == [2, 4]

    def test_a_duplicate_line_number_is_refused_before_the_insert(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.add_lines(session, quote.id, [ExtractedLine(line_no=1)])

        with pytest.raises(DuplicateLineNumber):
            repo.add_lines(session, quote.id, [ExtractedLine(line_no=1)])
        # The session is still usable, which is the point of not letting the
        # unique constraint raise: an IntegrityError would have poisoned it.
        assert len(repo.add_lines(session, quote.id, [ExtractedLine()])) == 1

    def test_add_lines_requires_the_quote_to_exist(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        with pytest.raises(QuoteNotFound):
            repo.add_lines(session, uuid4(), [ExtractedLine()])

    def test_add_lines_does_not_move_the_status(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.add_lines(session, quote.id, [ExtractedLine(product_text="x")])

        assert stored_status(session, quote.id) == "RECEIVED"
        assert stored_event_count(session, quote.id) == 0

    def test_update_line_sets_named_fields(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        [line] = repo.add_lines(session, quote.id, [ExtractedLine(line_no=1)])

        repo.update_line(
            session,
            line.id,
            unit_price=Decimal("0.0125"),
            currency="USD",
            confidence=Decimal("0.910"),
            field_confidence={"unit_price": 0.91},
        )
        session.expire(line)

        assert line.unit_price == Decimal("0.0125")
        assert line.confidence == Decimal("0.910")
        assert line.field_confidence == {"unit_price": 0.91}

    def test_update_line_rejects_an_unknown_field_and_writes_nothing(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        [line] = repo.add_lines(session, quote.id, [ExtractedLine(line_no=1)])

        with pytest.raises(UnknownField, match="unit_prise"):
            repo.update_line(session, line.id, unit_price=Decimal("1"), unit_prise=Decimal("2"))
        session.expire(line)
        assert line.unit_price is None

    def test_update_line_refuses_to_renumber_a_line(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        [line] = repo.add_lines(session, quote.id, [ExtractedLine(line_no=1)])

        with pytest.raises(UnknownField):
            repo.update_line(session, line.id, line_no=9)

    def test_update_line_raises_for_an_unknown_line(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        with pytest.raises(QuoteLineNotFound):
            repo.update_line(session, uuid4(), currency="USD")


class TestTransitionWritesExactlyOneEvent:
    def test_a_legal_transition_succeeds_and_writes_one_event(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))

        returned = repo.transition(
            session,
            quote.id,
            QuoteStatus.EXTRACTED,
            reason="extraction succeeded on the first pass",
            payload={"lines": 3},
        )

        assert returned.status is QuoteStatus.EXTRACTED
        assert stored_status(session, quote.id) == "EXTRACTED"
        assert stored_event_count(session, quote.id) == 1

    def test_the_event_records_both_states_the_reason_and_the_payload(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.transition(
            session,
            quote.id,
            QuoteStatus.EXTRACTED,
            reason="extraction succeeded",
            payload={"unit_price": Decimal("0.0410"), "line_id": uuid4()},
        )

        [event] = repo.events(session, quote.id)
        assert event.event_type == QuoteEventType.STATE_CHANGE
        assert event.payload["from"] == "RECEIVED"
        assert event.payload["to"] == "EXTRACTED"
        assert event.payload["reason"] == "extraction succeeded"
        # Decimal survives as a string, not a float: an event that rounded the
        # price it is explaining would be worse than no event.
        assert event.payload["detail"]["unit_price"] == "0.0410"

    def test_each_transition_adds_exactly_one_more_event(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        for index, step in enumerate(
            [QuoteStatus.EXTRACTED, QuoteStatus.ASSESSED, QuoteStatus.ACTIONABLE], start=1
        ):
            repo.transition(session, quote.id, step, reason="step", payload={})
            assert stored_event_count(session, quote.id) == index


class TestTransitionRejectsIllegalEdges:
    @pytest.mark.parametrize(
        ("source", "target"),
        [
            (QuoteStatus.RECEIVED, QuoteStatus.ACCEPTED),
            (QuoteStatus.EXTRACTED, QuoteStatus.RECEIVED),
            (QuoteStatus.ASSESSED, QuoteStatus.ASSESSED),
            (QuoteStatus.ACTIONABLE, QuoteStatus.REJECTED),
            (QuoteStatus.ACCEPTED, QuoteStatus.IN_REVIEW),
        ],
        ids=lambda status: status.value,
    )
    def test_an_illegal_transition_names_both_states(
        self,
        session: Session,
        repo: QuoteRepository,
        source: QuoteStatus,
        target: QuoteStatus,
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        drive_to(repo, session, quote.id, source)

        with pytest.raises(InvalidTransition) as caught:
            repo.transition(session, quote.id, target, reason="not allowed", payload={})

        message = str(caught.value)
        assert source.value in message
        assert target.value in message
        assert caught.value.from_status is source
        assert caught.value.to_status is target

    def test_a_refused_transition_changes_nothing(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))

        with pytest.raises(InvalidTransition):
            repo.transition(session, quote.id, QuoteStatus.ACCEPTED, reason="no", payload={})

        session.flush()
        assert stored_status(session, quote.id) == "RECEIVED"
        assert stored_event_count(session, quote.id) == 0

    @pytest.mark.parametrize("terminal", sorted(TERMINAL_STATUSES), ids=lambda s: s.value)
    def test_a_terminal_status_has_no_way_out(
        self, session: Session, repo: QuoteRepository, terminal: QuoteStatus
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        drive_to(repo, session, quote.id, terminal)

        for target in QuoteStatus:
            with pytest.raises(InvalidTransition):
                repo.transition(session, quote.id, target, reason="after the end", payload={})

    def test_transition_requires_the_quote_to_exist(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        with pytest.raises(QuoteNotFound):
            repo.transition(session, uuid4(), QuoteStatus.EXTRACTED, reason="ghost", payload={})


class TestEveryEdgeOfTheGraph:
    def test_the_parametrised_edges_are_the_whole_graph(self) -> None:
        assert set(ALL_EDGES) == {
            (source, target)
            for source, targets in ALLOWED_TRANSITIONS.items()
            for target in targets
        }
        assert len(ALL_EDGES) == sum(len(targets) for targets in ALLOWED_TRANSITIONS.values())

    @pytest.mark.parametrize(("source", "target"), ALL_EDGES, ids=lambda s: s.value)
    def test_every_allowed_edge_can_be_taken(
        self,
        session: Session,
        repo: QuoteRepository,
        source: QuoteStatus,
        target: QuoteStatus,
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        path = drive_to(repo, session, quote.id, source)

        repo.transition(session, quote.id, target, reason=f"{source} -> {target}", payload={})

        assert stored_status(session, quote.id) == target.value
        # One event per hop, including the ones that set the scene.
        assert stored_event_count(session, quote.id) == len(path) + 1
        assert repo.events(session, quote.id)[-1].payload["from"] == source.value


class TestStatusCannotBeSetAnyOtherWay:
    def test_direct_assignment_to_status_raises(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))

        with pytest.raises(AttributeError):
            quote.status = QuoteStatus.ACCEPTED  # type: ignore[misc]

        assert stored_status(session, quote.id) == "RECEIVED"

    def test_the_repository_is_the_only_writer_of_the_private_column(self) -> None:
        """No file in ``src/`` outside repositories.py assigns ``_status``.

        The read-only property stops the honest mistake; this stops the clever
        one. Without it, a later module could reach past the property with
        ``quote._status = ...`` and move a quote silently, and every other test
        in this class would still pass.
        """
        writers: set[str] = set()
        for path in sorted(SRC_ROOT.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                targets: list[ast.expr] = []
                if isinstance(node, ast.Assign):
                    targets = list(node.targets)
                elif isinstance(node, ast.AugAssign | ast.AnnAssign):
                    targets = [node.target]
                for target in targets:
                    if isinstance(target, ast.Attribute) and target.attr == "_status":
                        writers.add(path.relative_to(SRC_ROOT).as_posix())

        assert writers == {"domain/repositories.py"}


class TestTheEventAndTheStatusChangeShareATransaction:
    """The load-bearing pair. Both tests read back in raw SQL for a reason:
    ``session.get`` would answer from the identity map and report the in-memory
    status of an object whose UPDATE was rolled back minutes ago."""

    def test_a_failure_writing_the_event_rolls_back_the_status_too(
        self, session: Session, repo: QuoteRepository, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Fail the event write *after* PostgreSQL has accepted the status change.

        The sabotage replaces the event's ``event_type`` with a value
        ``ck_quote_event_event_type_allowed`` rejects, and does it from inside
        ``transition``, at the moment the event row is built. ``seen_by_the_db``
        is what makes this test worth having: it records what PostgreSQL held at
        that instant, so the assertions below are not "nothing was ever written"
        but "the database had already taken ``EXTRACTED``, and lost it again when
        the event failed". Two transactions instead of one and the first
        assertion still passes while the last two do not.
        """
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        session.commit()

        seen_by_the_db: list[str] = []

        def sabotaged(**kwargs: Any) -> QuoteEvent:  # noqa: ANN401
            seen_by_the_db.append(stored_status(session, quote.id))
            return QuoteEvent(**{**kwargs, "event_type": "NOT_A_REAL_EVENT_TYPE"})

        monkeypatch.setattr(repositories_module, "QuoteEvent", sabotaged)

        with pytest.raises(IntegrityError, match="event_type_allowed"):
            repo.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="doomed", payload={})
        session.rollback()

        assert seen_by_the_db == ["EXTRACTED"]
        assert stored_status(session, quote.id) == "RECEIVED"
        assert stored_event_count(session, quote.id) == 0

    def test_a_failure_after_a_successful_transition_rolls_back_both(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        """The caller owns the transaction, so the caller's crash undoes both.

        This is the realistic shape of the failure: the transition succeeded and
        the *next* step of the round blew up before anything committed.
        """
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        session.commit()

        class BoomError(RuntimeError):
            pass

        with pytest.raises(BoomError), session.begin_nested():
            repo.transition(
                session, quote.id, QuoteStatus.EXTRACTED, reason="then it crashed", payload={}
            )
            # Both writes are already in the database at this point.
            assert stored_status(session, quote.id) == "EXTRACTED"
            assert stored_event_count(session, quote.id) == 1
            raise BoomError

        assert stored_status(session, quote.id) == "RECEIVED"
        assert stored_event_count(session, quote.id) == 0

    def test_transition_does_not_commit(self, session: Session, repo: QuoteRepository) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        session.commit()

        repo.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="uncommitted", payload={})
        session.rollback()

        # A repository that committed would have made this survive, and with it
        # every guarantee the previous two tests rest on.
        assert stored_status(session, quote.id) == "RECEIVED"
        assert stored_event_count(session, quote.id) == 0


class TestVirtualTimeOnEvents:
    def test_created_at_virtual_comes_from_the_injected_clock(
        self, session: Session, repo: QuoteRepository, virtual_clock: VirtualClock
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        virtual_clock.advance(timedelta(days=2, hours=3))

        repo.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="later", payload={})
        session.expire_all()

        [event] = repo.events(session, quote.id)
        assert event.created_at_virtual == VIRTUAL_EPOCH + timedelta(days=2, hours=3)

    def test_two_events_at_different_virtual_instants_are_distinguishable(
        self, session: Session, repo: QuoteRepository, virtual_clock: VirtualClock
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="first", payload={})
        virtual_clock.advance(timedelta(hours=48))
        repo.transition(session, quote.id, QuoteStatus.ASSESSED, reason="second", payload={})
        session.expire_all()

        first, second = repo.events(session, quote.id)
        assert second.created_at_virtual - first.created_at_virtual == timedelta(hours=48)

    def test_created_at_real_is_wall_time_and_not_the_virtual_clock(
        self, session: Session, repo: QuoteRepository
    ) -> None:
        supplier = make_supplier(session)
        quote = repo.create(session, new_quote(supplier))
        repo.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="now", payload={})
        session.expire_all()

        [event] = repo.events(session, quote.id)
        assert event.created_at_real.tzinfo is not None
        assert event.created_at_virtual == VIRTUAL_EPOCH
        # Real time debugs the system, virtual time reconstructs the business
        # timeline (spec §10.1). They must not be the same reading.
        assert abs(event.created_at_real - datetime.now(UTC)) < timedelta(minutes=5)


class TestSupplierRepository:
    def test_get_and_require(self, session: Session) -> None:
        repo = SupplierRepository()
        supplier = make_supplier(session)

        assert repo.get(session, supplier.id) is supplier
        assert repo.require(session, supplier.id) is supplier
        with pytest.raises(SupplierNotFound):
            repo.require(session, uuid4())

    def test_get_by_email_ignores_case(self, session: Session) -> None:
        repo = SupplierRepository()
        supplier = make_supplier(session, email="Quotes@Hetero.example")

        found = repo.get_by_email(session, "quotes@hetero.example")
        assert found is not None
        assert found.id == supplier.id

    def test_list_all_is_ordered_by_name(self, session: Session) -> None:
        repo = SupplierRepository()
        make_supplier(session, name="Zydus", email="z@example.test")
        make_supplier(session, name="Aurobindo", email="a@example.test")

        assert [s.name for s in repo.list_all(session)] == ["Aurobindo", "Zydus"]


class TestCatalogueRepository:
    def test_find_by_inn_normalised_is_an_equality_match(self, session: Session) -> None:
        from titrate.domain.models import CatalogueProduct

        repo = CatalogueRepository()
        session.add_all(
            [
                CatalogueProduct(inn="Paracetamol", inn_normalised="paracetamol"),
                CatalogueProduct(inn="Paracetamol", inn_normalised="paracetamol"),
                CatalogueProduct(inn="Amoxicillin", inn_normalised="amoxicillin"),
            ]
        )
        session.flush()

        assert len(repo.find_by_inn_normalised(session, "paracetamol")) == 2
        assert len(repo.find_by_inn_normalised(session, "paracetamo")) == 0
        assert repo.count(session) == 3
        assert len(repo.list_all(session, limit=2)) == 2


def test_no_repository_method_opens_its_own_session() -> None:
    """AGENT_CONTRACT: repositories take an explicit session and manage no transaction.

    Enforced structurally rather than by review: no call to ``SessionLocal``,
    ``session_scope``, ``sessionmaker``, ``commit`` or ``rollback`` appears
    anywhere in the module.
    """
    source = (SRC_ROOT / "domain" / "repositories.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"SessionLocal", "session_scope", "sessionmaker", "commit", "rollback", "begin"}
    called: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name in forbidden:
                called.add(str(name))
    assert called == set()


def test_every_repository_method_takes_a_session_first() -> None:
    tree = ast.parse((SRC_ROOT / "domain" / "repositories.py").read_text(encoding="utf-8"))
    checked = 0
    for node in ast.walk(tree):
        if not isinstance(node, ast.ClassDef) or not node.name.endswith("Repository"):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name.startswith("__"):
                continue
            args = [arg.arg for arg in item.args.args]
            assert args[:2] == ["self", "session"], f"{node.name}.{item.name} takes {args}"
            checked += 1
    assert checked >= 10


def test_quote_is_never_constructed_with_a_status() -> None:
    """A Quote(status=...) anywhere in src/ would be a transition without an event."""
    for path in sorted(SRC_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "Quote":
                keywords = {keyword.arg for keyword in node.keywords}
                assert not keywords & {"status", "_status"}, path


def test_the_quote_matches_the_orm_relationship_after_a_transition(
    session: Session, repo: QuoteRepository
) -> None:
    """The returned Quote is the live object, not a detached copy."""
    supplier = make_supplier(session)
    created = repo.create(session, new_quote(supplier))
    returned = repo.transition(
        session, created.id, QuoteStatus.EXTRACTED, reason="same object", payload={}
    )
    assert returned is created
    assert isinstance(returned, Quote)

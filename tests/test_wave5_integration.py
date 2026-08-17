"""Cross-cutting invariants the Wave 5 integration depends on.

Five things are guarded here, each invisible everywhere else until it costs
something.

**The two new tables exist in the MIGRATED database, not just in the metadata.**
``agent_run`` and ``offer`` are declared in ``domain/agent_run_model.py`` and
``domain/offer_model.py``, and a module missing from ``MODEL_MODULES`` in
``alembic/env.py`` does not error — autogenerate emits an empty migration and the
schema drifts silently. That has bitten this project once already, so both are
asserted against ``information_schema`` on a database built by
``alembic upgrade head`` rather than against ``Base.metadata``, which would only
prove the metadata agrees with itself.

**The virtual timestamps have no server default.** spec §6 puts the agent loop on
a virtual clock; ``DEFAULT now()`` on ``started_at_virtual`` would silently
measure the time budget against how long the demo took to run rather than against
how long the buyer has been waiting.

**The ``state`` CHECK is the enum.** Rendering the constraint from
``AgentRunState`` is only worth doing if a drifted copy fails, so both directions
are tested: every member the code can write is accepted, and a state PostgreSQL
does not know is refused.

**``offer.line_id`` is UNIQUE in the database, not only in the executor.** One
line yields one offer, ever. The executor refuses a second one; this asserts that
a caller going around the executor — a script, a fixture, a future branch —
cannot duplicate a commercial commitment either.

**Every revision id fits ``alembic_version.version_num``.** That column is
``varchar(32)``, and Wave 4 discovered the limit at *upgrade* time with a
``StringDataRightTruncation`` from a 37-character id. It is a one-line check that
turns a deployment failure into a test failure.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from alembic.script import ScriptDirectory
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from tests.fixtures_db import alembic_config
from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.offer_model import Offer

WAVE_5_TABLES = (AgentRun.__tablename__, Offer.__tablename__)

# `alembic_version.version_num` is varchar(32); see the module docstring.
MAX_REVISION_ID = 32

SRC = Path(__file__).resolve().parent.parent / "src" / "titrate"

VIRTUAL_START = datetime(2026, 1, 5, 9, tzinfo=UTC)


@pytest.fixture
def quote_id(db_session: Session) -> UUID:
    """A real ``quote`` row: both new tables carry a foreign key to it.

    Raw SQL rather than the repository, because what is under test here is the
    schema, and a test of the schema that first has to satisfy the domain layer
    reports the domain layer's failures as schema failures.
    """
    supplier_id = db_session.execute(
        text(
            "INSERT INTO supplier (name, email, is_approved, persona, persona_seed) "
            "VALUES ('Meridian Generics', :email, true, 'cooperative', 1) RETURNING id"
        ),
        {"email": f"quotes+{uuid4().hex[:8]}@meridian.example"},
    ).scalar_one()
    return UUID(
        str(
            db_session.execute(
                text(
                    "INSERT INTO quote (supplier_id, source_type, source_uri, raw_text, "
                    "received_at) VALUES (:supplier_id, 'pdf', 'file:///q.pdf', 'a quote', "
                    ":received) RETURNING id"
                ),
                {"supplier_id": supplier_id, "received": VIRTUAL_START},
            ).scalar_one()
        )
    )


def _columns(session: Session, table: str) -> dict[str, tuple[str, str]]:
    rows = session.execute(
        text(
            "SELECT column_name, data_type, is_nullable "
            "FROM information_schema.columns WHERE table_name = :table"
        ),
        {"table": table},
    ).all()
    return {name: (data_type, nullable) for name, data_type, nullable in rows}


def _insert_run(session: Session, quote_id: UUID, state: str) -> None:
    session.execute(
        text(
            "INSERT INTO agent_run (quote_id, started_at_virtual, deadline_virtual, state) "
            "VALUES (:quote_id, :started, :deadline, :state)"
        ),
        {
            "quote_id": quote_id,
            "started": VIRTUAL_START,
            "deadline": VIRTUAL_START + timedelta(hours=120),
            "state": state,
        },
    )


@pytest.mark.parametrize("table", WAVE_5_TABLES)
def test_the_wave_5_tables_exist_on_the_migrated_database(db_session: Session, table: str) -> None:
    assert _columns(db_session, table), (
        f"{table} is not in the migrated schema. The usual cause is a module missing from "
        "MODEL_MODULES in alembic/env.py: autogenerate then produces an EMPTY migration "
        "rather than failing."
    )


@pytest.mark.parametrize("column", ["started_at_virtual", "deadline_virtual", "next_wake_virtual"])
def test_the_virtual_timestamps_have_no_server_default(db_session: Session, column: str) -> None:
    default = db_session.execute(
        text(
            "SELECT column_default FROM information_schema.columns "
            "WHERE table_name = 'agent_run' AND column_name = :column"
        ),
        {"column": column},
    ).scalar_one()

    assert default is None, (
        f"agent_run.{column} is virtual time (spec §6) and must be written by a caller holding "
        f"a Clock, not defaulted to wall time: {default}"
    )


@pytest.mark.parametrize("state", list(AgentRunState))
def test_every_run_state_the_code_can_write_is_accepted(
    db_session: Session, quote_id: UUID, state: AgentRunState
) -> None:
    _insert_run(db_session, quote_id, state.value)
    db_session.flush()


def test_a_run_state_postgres_does_not_know_is_refused(db_session: Session, quote_id: UUID) -> None:
    with pytest.raises(IntegrityError) as caught:
        _insert_run(db_session, quote_id, "PAUSED")
        db_session.flush()

    assert "state_allowed" in str(caught.value)
    db_session.rollback()


def test_a_quote_can_have_only_one_run(db_session: Session, quote_id: UUID) -> None:
    """spec §4.1: "how far through the loop is this quotation" is a single fact."""
    _insert_run(db_session, quote_id, AgentRunState.ACTIVE.value)
    db_session.flush()

    with pytest.raises(IntegrityError) as caught:
        _insert_run(db_session, quote_id, AgentRunState.ACTIVE.value)
        db_session.flush()

    assert "uq_agent_run_quote_id" in str(caught.value)
    db_session.rollback()


def test_one_line_can_carry_only_one_offer_in_the_schema(
    db_session: Session, quote_id: UUID
) -> None:
    """The executor refuses a second offer. So must the database."""
    line_id = db_session.execute(
        text(
            "INSERT INTO quote_line (quote_id, line_no, product_text, quantity, unit_price, "
            "currency) VALUES (:quote_id, 1, 'amoxicillin 500 mg', 100, 1.2345, 'EUR') "
            "RETURNING id"
        ),
        {"quote_id": quote_id},
    ).scalar_one()

    for _ in range(2):
        db_session.add(
            Offer(
                quote_id=quote_id,
                line_id=line_id,
                unit_price=Decimal("1.2345"),
                currency="EUR",
                quantity=100,
            )
        )

    with pytest.raises(IntegrityError) as caught:
        db_session.flush()

    assert "uq_offer_line_id" in str(caught.value)
    db_session.rollback()


def test_the_scheduler_sweep_has_its_index(db_session: Session) -> None:
    """spec §4.7 sweeps ``state = 'ACTIVE' AND next_wake_virtual <= now()``.

    Asserted on the column order as well as on the presence: an index on
    ``(next_wake_virtual, state)`` would leave the sweep filtering rather than
    scanning a range, and nothing would notice until the table was large.
    """
    definition = db_session.execute(
        text("SELECT indexdef FROM pg_indexes WHERE indexname = :name"),
        {"name": "ix_agent_run_state_next_wake_virtual"},
    ).scalar_one()

    assert "(state, next_wake_virtual)" in definition


def test_agent_run_state_has_exactly_one_declaration() -> None:
    """The discipline MatchTier is held to, for the same reason.

    The CHECK constraint is rendered from this enum, so a second copy elsewhere
    drifts from the constraint — and the drift surfaces as a rejected INSERT in
    production, for one member, long after the copy was made.
    """
    declaring = sorted(
        path.name for path in SRC.rglob("*.py") if "class AgentRunState" in path.read_text()
    )

    assert declaring == ["agent_run_model.py"]


def test_every_revision_id_fits_the_alembic_version_column() -> None:
    script = ScriptDirectory.from_config(alembic_config())

    too_long = {
        revision.revision: len(revision.revision)
        for revision in script.walk_revisions()
        if len(revision.revision) > MAX_REVISION_ID
    }

    assert not too_long, (
        "alembic_version.version_num is varchar(32); a longer id fails at upgrade time with "
        f"StringDataRightTruncation rather than at revision time: {too_long}"
    )

"""Persistence foundation: engine wiring, migrations, and test isolation.

No domain model exists yet — ``Base.metadata`` is empty and the baseline
migration creates no tables. What is asserted here is the machinery every later
wave stands on: that ``alembic upgrade head`` runs, that ``pg_trgm`` is installed
before anything needs a trigram index, and that ``db_session`` cannot leak a row
into the next test even when the test commits.

The fixtures are imported rather than reached through ``conftest.py`` so this
module is self-sufficient; registering ``tests.fixtures_db`` as a plugin in the
root conftest makes them available everywhere without the import.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import timedelta
from typing import Any

import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from alembic.script import ScriptDirectory
from sqlalchemy import Column, Engine, Integer, MetaData, String, Table, inspect, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import DeclarativeBase, Session
from sqlalchemy.pool import QueuePool

from tests.fixtures_db import (
    _DERIVED_NAME,
    TEST_DATABASE_URL_ENV,
    VIRTUAL_EPOCH,
    XDIST_WORKER_ENV,
    alembic_config,
    database_is_derived,
    db_engine,  # noqa: F401 - imported so the fixture resolves without a conftest edit
    db_session,  # noqa: F401
    resolve_test_database_url,
    upgrade_to_head,
    virtual_clock,  # noqa: F401
)
from titrate.infra.clock import VirtualClock
from titrate.infra.config import load_settings
from titrate.infra.db import (
    NAMING_CONVENTION,
    Base,
    build_engine,
    build_session_factory,
    dispose_engine,
    get_session,
    redact_url,
)

# A table no migration owns, used only to prove the rollback fixture works. It
# lives outside the per-test transaction (created on the engine, not the
# session), because a table created inside that transaction would vanish with it
# and the isolation assertion below would prove nothing.
PROBE_PREFIX = "_titrate_test_"
_probe_metadata = MetaData()
probe_table = Table(
    f"{PROBE_PREFIX}isolation_probe",
    _probe_metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("label", String(64), nullable=False),
)


@pytest.fixture(scope="session")
def probe(db_engine: Engine) -> Iterator[Table]:  # noqa: F811 - fixture injection
    _probe_metadata.create_all(db_engine)
    try:
        yield probe_table
    finally:
        _probe_metadata.drop_all(db_engine)


def _count_probe_rows(session: Session) -> int:
    return int(session.execute(text(f"SELECT count(*) FROM {probe_table.name}")).scalar_one())


# --------------------------------------------------------------------------
# Engine and session wiring — no database required.
# --------------------------------------------------------------------------


def test_base_is_a_sqlalchemy_2_declarative_base() -> None:
    assert issubclass(Base, DeclarativeBase)
    assert Base.metadata.naming_convention == NAMING_CONVENTION


def test_build_engine_uses_the_configured_url_and_pool() -> None:
    settings = load_settings(
        config_file=None,
        database={"url": "postgresql+psycopg://u:p@example.invalid:5432/somedb", "pool_size": 7},
    )
    engine = build_engine(settings)
    try:
        assert engine.url.database == "somedb"
        pool = engine.pool
        assert isinstance(pool, QueuePool)
        assert pool.size() == 7
        assert engine.echo is False
    finally:
        engine.dispose()


def test_build_engine_overrides_win_over_settings() -> None:
    settings = load_settings(
        config_file=None,
        database={"url": "postgresql+psycopg://u:p@example.invalid:5432/somedb", "echo": False},
    )
    engine = build_engine(settings, echo=True)
    try:
        assert engine.echo is True
    finally:
        engine.dispose()


def test_session_factory_produces_unbound_ready_sessions() -> None:
    settings = load_settings(
        config_file=None,
        database={"url": "postgresql+psycopg://u:p@example.invalid:5432/somedb"},
    )
    engine = build_engine(settings)
    try:
        factory = build_session_factory(engine)
        session = factory()
        # No connection is opened until a statement runs, which is what lets the
        # dependency be constructed in tests with no server present.
        assert session.get_bind() is engine
        assert session.expire_on_commit is False
        session.close()
    finally:
        engine.dispose()


def test_get_session_dependency_yields_one_session_and_closes_it() -> None:
    dependency = get_session()
    try:
        session = next(dependency)
        assert isinstance(session, Session)
        with pytest.raises(StopIteration):
            next(dependency)
        assert not session.is_active or session.get_transaction() is None
    finally:
        dependency.close()
        dispose_engine()


def test_redact_url_hides_the_password() -> None:
    redacted = redact_url("postgresql+psycopg://titrate:hunter2@localhost:5432/titrate")
    assert "hunter2" not in redacted
    assert redacted == "postgresql+psycopg://titrate:***@localhost:5432/titrate"


# --------------------------------------------------------------------------
# Alembic wiring — no database required.
# --------------------------------------------------------------------------


def test_alembic_has_exactly_one_head() -> None:
    # Two heads mean two agents autogenerated in parallel; `upgrade head` then
    # fails with a message that explains nothing about the cause.
    script = ScriptDirectory.from_config(alembic_config())
    assert len(script.get_heads()) == 1


def test_baseline_revision_is_the_root_of_the_chain() -> None:
    script = ScriptDirectory.from_config(alembic_config())
    bases = script.get_bases()
    assert bases == ["0001_baseline"]
    assert script.get_revision("0001_baseline").down_revision is None


def test_alembic_ini_carries_no_database_url() -> None:
    # The URL is resolved from settings in env.py. A URL here would be a second
    # source of truth, and in practice a committed credential.
    assert alembic_config().get_main_option("sqlalchemy.url", None) is None


def test_test_database_url_is_never_the_application_database() -> None:
    url = make_url(resolve_test_database_url())
    assert url.database is not None
    assert url.database.endswith("_test")


def test_the_derived_database_name_is_private_to_this_process(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two pytest processes must not resolve the same database.

    This is the Wave 7 fix for the hazard Wave 6 measured: suites sharing one
    database each begin by dropping its ``public`` schema, so the second run
    either blocks behind the first for as long as it lasts or destroys the
    schema out from under it. Asserted by *name*, because that is where the
    isolation comes from — nothing downstream has to cooperate.
    """
    monkeypatch.delenv(TEST_DATABASE_URL_ENV, raising=False)
    monkeypatch.delenv(XDIST_WORKER_ENV, raising=False)
    mine = make_url(resolve_test_database_url()).database
    assert mine is not None
    assert str(os.getpid()) in mine

    monkeypatch.setattr(os, "getpid", lambda: 999999)
    theirs = make_url(resolve_test_database_url()).database
    assert theirs != mine
    # And the guard above still holds for the derived name, not merely for the
    # configured one: the token is infixed, never appended.
    assert theirs is not None and theirs.endswith("_test")


def test_an_xdist_worker_gets_its_own_database_too(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(TEST_DATABASE_URL_ENV, raising=False)
    monkeypatch.setenv(XDIST_WORKER_ENV, "gw3")
    name = make_url(resolve_test_database_url()).database
    assert name is not None
    assert "gw3" in name and name.endswith("_test")


def test_an_explicit_test_database_url_is_used_verbatim_and_never_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Naming a database is how someone says "leave this one alone".

    Both halves matter. A per-process suffix bolted onto a name a human chose
    would defeat the reason they chose it — usually inspecting it after a
    failure — and teardown may only destroy a database this module created.
    """
    chosen = "postgresql+psycopg://titrate:titrate@127.0.0.1:5433/titrate_mine_test"
    monkeypatch.setenv(TEST_DATABASE_URL_ENV, chosen)
    assert resolve_test_database_url() == chosen
    assert database_is_derived() is False

    monkeypatch.delenv(TEST_DATABASE_URL_ENV, raising=False)
    assert database_is_derived() is True


@pytest.mark.parametrize(
    "name",
    [
        "titrate_p32_test",  # a Wave 7 agent's private database
        "titrate_p37alerts_test",  # another one
        "titrate_test",  # the shared database this fix replaces
        "titrate",  # the application database
        "titrate_pytest_test",  # marker present, no pid
    ],
)
def test_the_sweep_never_claims_a_database_a_person_named(name: str) -> None:
    """The stale-database sweep issues ``DROP DATABASE``, so its pattern is a safety rule.

    Every name here existed on the developer machine this fix was written on. A
    looser token — ``p`` followed by digits, say — would have matched
    ``titrate_p32_test`` and swept away an agent's working database.
    """
    assert _DERIVED_NAME.match(name) is None


def test_the_sweep_recognises_the_names_this_module_creates() -> None:
    # The other half: a pattern that matched nothing would leak a database per
    # killed run for ever, and the leak would be invisible.
    for name in ("titrate_pytest_4711_test", "titrate_pytest_gw3_4711_test"):
        match = _DERIVED_NAME.match(name)
        assert match is not None and match.group("pid") == "4711"


# --------------------------------------------------------------------------
# Migrations against a real database.
# --------------------------------------------------------------------------


def test_upgrade_head_leaves_the_database_stamped_at_head(db_engine: Engine) -> None:  # noqa: F811
    script = ScriptDirectory.from_config(alembic_config())
    with db_engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    assert current == script.get_current_head()


def test_upgrade_head_is_idempotent(db_engine: Engine) -> None:  # noqa: F811
    # The session fixture already ran it once; running it again must be a no-op
    # rather than an error, or a re-entered container could not boot.
    with db_engine.begin() as connection:
        upgrade_to_head(connection)
    with db_engine.connect() as connection:
        current = MigrationContext.configure(connection).get_current_revision()
    assert current == ScriptDirectory.from_config(alembic_config()).get_current_head()


def test_pg_trgm_extension_is_installed(db_engine: Engine) -> None:  # noqa: F811
    with db_engine.connect() as connection:
        installed = connection.execute(
            text("SELECT 1 FROM pg_extension WHERE extname = 'pg_trgm'")
        ).scalar()
    assert installed == 1


def test_pg_trgm_similarity_is_callable(db_engine: Engine) -> None:  # noqa: F811
    # The extension existing is not the same as it being usable from this
    # database's search_path, which is what the fuzzy matching tier will need.
    with db_engine.connect() as connection:
        similarity = connection.execute(
            text("SELECT similarity('amoxicillin', 'amoxycillin')")
        ).scalar_one()
    assert 0.0 < float(similarity) < 1.0


def test_migrated_schema_matches_base_metadata(db_engine: Engine) -> None:  # noqa: F811
    """No drift between the ORM metadata and what the migrations actually built.

    Both are empty right now. The assertion earns its place from the next wave
    onward, where it catches a model added without a migration.
    """

    def ignore_probe(
        obj: Any,  # noqa: ANN401
        name: str | None,
        type_: str,
        reflected: bool,
        compare_to: Any,  # noqa: ANN401
    ) -> bool:
        return not (type_ == "table" and str(name).startswith(PROBE_PREFIX))

    with db_engine.connect() as connection:
        context = MigrationContext.configure(
            connection, opts={"compare_type": True, "include_object": ignore_probe}
        )
        diff = compare_metadata(context, Base.metadata)
    assert diff == []


def test_baseline_creates_no_tables_of_its_own(db_engine: Engine) -> None:  # noqa: F811
    tables = set(inspect(db_engine).get_table_names())
    unexpected = {
        name
        for name in tables
        if name != "alembic_version"
        and not name.startswith(PROBE_PREFIX)
        and name not in Base.metadata.tables
    }
    assert unexpected == set()


# --------------------------------------------------------------------------
# The rollback fixture. These three run in order and are order-dependent by
# design: the point is what the second leaves behind for the third.
# --------------------------------------------------------------------------


def test_a_write_is_visible_inside_the_test_that_made_it(
    db_session: Session,  # noqa: F811
    probe: Table,
) -> None:
    db_session.execute(probe.insert().values(label="uncommitted"))
    db_session.flush()
    assert _count_probe_rows(db_session) == 1


def test_a_committed_write_is_visible_inside_the_test_that_made_it(
    db_session: Session,  # noqa: F811
    probe: Table,
) -> None:
    # A real commit, of the kind repositories and the executor will issue. The
    # savepoint join mode is what keeps it from escaping the test.
    db_session.execute(probe.insert().values(label="committed"))
    db_session.commit()
    assert _count_probe_rows(db_session) == 1


def test_neither_write_survived_into_this_test(
    db_session: Session,  # noqa: F811
    probe: Table,
) -> None:
    assert _count_probe_rows(db_session) == 0


def test_rollback_is_visible_from_a_second_connection(
    db_engine: Engine,  # noqa: F811
    probe: Table,
) -> None:
    # Belt and braces: the previous test read through the same session, so prove
    # the rows are absent from the database itself and not merely from that view.
    with db_engine.connect() as connection:
        count = connection.execute(text(f"SELECT count(*) FROM {probe.name}")).scalar_one()
    assert count == 0


# --------------------------------------------------------------------------
# The virtual clock fixture.
# --------------------------------------------------------------------------


def test_virtual_clock_starts_at_the_fixed_epoch(virtual_clock: VirtualClock) -> None:  # noqa: F811
    assert virtual_clock.now() == VIRTUAL_EPOCH
    assert virtual_clock.now().isoformat() == "2026-01-05T09:00:00+00:00"


def test_virtual_clock_does_not_move_on_its_own(virtual_clock: VirtualClock) -> None:  # noqa: F811
    first = virtual_clock.now()
    assert virtual_clock.now() == first
    virtual_clock.advance(timedelta(hours=48))
    assert virtual_clock.now() - first == timedelta(hours=48)


def test_virtual_clock_is_fresh_for_each_test(virtual_clock: VirtualClock) -> None:  # noqa: F811
    # The preceding test advanced its clock by 48 hours; fixtures are
    # function-scoped precisely so that cannot bleed across.
    assert virtual_clock.now() == VIRTUAL_EPOCH

"""Database fixtures, provided as an importable pytest plugin module.

Register once, in the root ``tests/conftest.py``::

    pytest_plugins = ["tests.fixtures_db"]

Three fixtures, and one idea behind all of them: **a test must not be able to
leak a row into the next test.** ``db_session`` therefore never commits to the
database. It hands back a session bound to a connection inside an outer
transaction that is rolled back unconditionally at teardown, with
``join_transaction_mode="create_savepoint"`` so that code under test may call
``session.commit()`` for real — the commit releases a SAVEPOINT, the outer
transaction still disappears. Suite order-independence is a property of the
fixture, not of anyone's discipline.

The schema is built by running ``alembic upgrade head``, not
``Base.metadata.create_all``. The tests then exercise the same migration path
production does, and a model added without a migration fails here rather than on
deploy.

If PostgreSQL is unreachable, ``db_engine`` skips with the command that starts
it. Skipping is the honest outcome: these tests assert on real PostgreSQL
behaviour (``pg_trgm``, transactional DDL) that no in-memory substitute provides.

**Every connection this module opens carries a ``lock_timeout``, and it is there
because of a specific Wave 6 failure.** Three test modules issued
``CREATE TABLE ... checkfirst=True`` for tables whose migration had not landed
yet, from *inside* test transactions. Two such transactions overlapping — one
module-scoped fixture holding one open while a later test issued the same DDL —
blocked each other on ``transactionid`` with nothing to break the tie, and
because PostgreSQL waits for a lock forever by default and pytest is
single-threaded, the suite simply stopped. It produced no output, no failure and
no timeout; one run was killed after 2h20m. The same shape appears across
processes, where any session's ``DROP SCHEMA public CASCADE`` queues behind a
wedged peer on the shared ``titrate_test`` database.

The real fix was migration ``0007``, which made that DDL unnecessary. The timeout
is the second line: a lock this suite cannot take within
:data:`LOCK_TIMEOUT` is a bug, and a bug should fail in seconds with a message
naming the lock rather than hang until someone thinks to open ``pg_stat_activity``.
Nothing here legitimately waits on a lock — the one test that exercises
contention uses ``SELECT ... FOR UPDATE SKIP LOCKED``, which by definition never
waits.

Running several agents' suites at once against one database still serialises them
at ``_reset_schema``. Set ``TITRATE_TEST_DATABASE_URL`` to a private database per
agent when that matters; note that
``tests/infra/test_db.py::test_test_database_url_is_never_the_application_database``
requires the name to **end** in ``_test``, so ``titrate_p31_test`` is accepted
where ``titrate_test_p31`` is not.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import Engine, create_engine, text
from sqlalchemy.engine import URL, Connection, make_url
from sqlalchemy.exc import OperationalError
from sqlalchemy.orm import Session
from sqlalchemy.pool import NullPool

from titrate.infra.clock import VirtualClock
from titrate.infra.config import ConfigurationError, load_settings
from titrate.infra.db import redact_url

__all__ = [
    "ALEMBIC_INI",
    "VIRTUAL_EPOCH",
    "db_engine",
    "db_session",
    "resolve_test_database_url",
    "upgrade_to_head",
    "virtual_clock",
]

REPO_ROOT = Path(__file__).resolve().parent.parent
ALEMBIC_INI = REPO_ROOT / "alembic.ini"
ALEMBIC_SCRIPTS = REPO_ROOT / "alembic"
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"

# The instant the whole simulated world starts from. Fixed, and shared by every
# test that needs a clock, so recorded traces and expected timestamps line up.
VIRTUAL_EPOCH = datetime(2026, 1, 5, 9, 0, 0, tzinfo=UTC)

TEST_DB_SUFFIX = "_test"
TEST_DATABASE_URL_ENV = "TITRATE_TEST_DATABASE_URL"

# Generous enough that no honest statement in this suite reaches it — the whole
# migrated schema builds in under a second — and short enough that a lock this
# suite cannot take is reported while someone is still watching. See the module
# docstring for the failure this exists to make visible.
LOCK_TIMEOUT = "30s"
_LOCK_TIMEOUT_OPTION = f"-c lock_timeout={LOCK_TIMEOUT}"

# Connected to only in order to CREATE DATABASE; every PostgreSQL install has it.
MAINTENANCE_DATABASE = "postgres"

_START_HINT = "start it with: docker compose up -d db"

# A server that answers but rejects us is a different problem from no server at
# all, and on a developer machine it is almost always the same one: a natively
# installed PostgreSQL holding 127.0.0.1:5432, so connections never reach the
# container. Saying so beats making the reader diagnose it from a driver error.
_CONFLICT_MARKERS = ("does not exist", "authentication", "password")
_CONFLICT_HINT = (
    "something is listening on that address but it is not this project's database "
    "(another PostgreSQL may already hold the port). Point the suite at the container with "
    "TITRATE_TEST_DATABASE_URL=postgresql+psycopg://titrate:titrate@<host>:<port>/titrate_test"
)


class DatabaseUnavailableError(RuntimeError):
    """Raised when the configured PostgreSQL server cannot be reached."""


def resolve_test_database_url() -> str:
    """The URL of the throwaway database this suite owns.

    Derived from the application URL by appending ``_test`` to the database name,
    so no configuration on any machine — laptop, container, CI — can point the
    suite at a database holding real data. ``TITRATE_TEST_DATABASE_URL`` overrides.
    """
    explicit = os.environ.get(TEST_DATABASE_URL_ENV)
    if explicit:
        return explicit
    try:
        configured = load_settings(config_file=CONFIG_FILE).database.url
    except ConfigurationError as exc:  # pragma: no cover - conftest always sets it
        pytest.skip(f"database URL is not configured: {exc}")
    url = make_url(configured)
    name = url.database or "titrate"
    if not name.endswith(TEST_DB_SUFFIX):
        url = url.set(database=name + TEST_DB_SUFFIX)
    return url.render_as_string(hide_password=False)


def _quote_identifier(name: str) -> str:
    # CREATE DATABASE takes no bind parameters, so the name is interpolated. It
    # comes from configuration rather than user input, but an embedded quote
    # would still be a broken statement, so reject it rather than escape it.
    if '"' in name or "\x00" in name:
        raise ValueError(f"unusable database name: {name!r}")
    return f'"{name}"'


def _ensure_database(url: URL) -> None:
    """Create the test database if it does not exist yet.

    Raises :class:`DatabaseUnavailableError` if the server itself cannot be reached,
    which the fixture turns into a skip.
    """
    name = url.database
    if not name:
        raise DatabaseUnavailableError(f"no database name in {redact_url(url)}")
    admin = create_engine(
        url.set(database=MAINTENANCE_DATABASE),
        isolation_level="AUTOCOMMIT",
        poolclass=NullPool,
        connect_args={"connect_timeout": 5, "options": _LOCK_TIMEOUT_OPTION},
    )
    try:
        with admin.connect() as connection:
            exists = connection.execute(
                text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": name}
            ).scalar()
            if not exists:
                connection.execute(text(f"CREATE DATABASE {_quote_identifier(name)}"))
    except OperationalError as exc:
        detail = str(exc.orig)
        hint = _CONFLICT_HINT if any(m in detail for m in _CONFLICT_MARKERS) else _START_HINT
        raise DatabaseUnavailableError(
            f"no usable PostgreSQL at {redact_url(url)} — {hint}\n  {detail}"
        ) from exc
    finally:
        admin.dispose()


def _reset_schema(engine: Engine) -> None:
    """Drop and recreate ``public``, so the session starts at a known-empty database.

    Without this a schema left behind by an earlier, differently-migrated run
    would make ``alembic upgrade head`` fail on objects that already exist, and
    the failure would look like a bug in the migration rather than stale state.
    """
    with engine.begin() as connection:
        connection.execute(text("DROP SCHEMA IF EXISTS public CASCADE"))
        connection.execute(text("CREATE SCHEMA public"))


def alembic_config(connection: Connection | None = None) -> Config:
    """An Alembic config pointed at this repository, optionally reusing a connection.

    ``script_location`` is made absolute so migrations run identically whatever
    the working directory is, and logging is left alone so Alembic does not
    reconfigure pytest's handlers.
    """
    config = Config(str(ALEMBIC_INI))
    config.set_main_option("script_location", str(ALEMBIC_SCRIPTS))
    config.attributes["configure_logger"] = False
    if connection is not None:
        config.attributes["connection"] = connection
    return config


def upgrade_to_head(connection: Connection) -> None:
    """Run ``alembic upgrade head`` on an existing connection."""
    command.upgrade(alembic_config(connection), "head")


@pytest.fixture(scope="session")
def db_engine() -> Iterator[Engine]:
    """Engine on a migrated, empty test database. Built once for the whole session."""
    url = make_url(resolve_test_database_url())
    try:
        _ensure_database(url)
    except DatabaseUnavailableError as exc:
        pytest.skip(str(exc))

    engine = create_engine(
        url,
        pool_pre_ping=True,
        future=True,
        connect_args={"options": _LOCK_TIMEOUT_OPTION},
    )
    try:
        _reset_schema(engine)
        with engine.begin() as connection:
            upgrade_to_head(connection)
        yield engine
    finally:
        engine.dispose()


@pytest.fixture
def db_session(db_engine: Engine) -> Iterator[Session]:
    """A session whose every write is rolled back when the test ends.

    Code under test may commit: ``join_transaction_mode="create_savepoint"``
    turns that into a SAVEPOINT release inside the outer transaction, which is
    still rolled back here.
    """
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        join_transaction_mode="create_savepoint",
        expire_on_commit=False,
        future=True,
    )
    try:
        yield session
    finally:
        session.close()
        if transaction.is_active:
            transaction.rollback()
        connection.close()


@pytest.fixture
def virtual_clock() -> VirtualClock:
    """A clock frozen at 2026-01-05T09:00:00Z until a test advances it."""
    return VirtualClock(VIRTUAL_EPOCH)

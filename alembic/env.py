"""Alembic environment.

Two decisions worth stating, because both differ from the file `alembic init`
generates:

1.  The database URL is resolved from :mod:`titrate.infra.config`, never from
    ``alembic.ini``. One resolution path means the migration runner and the
    application can never disagree about which database they are pointed at, and
    no credential is ever written to a tracked file.

2.  ``config.attributes["connection"]`` is honoured, so the test fixtures can run
    ``alembic upgrade head`` against a connection they already own instead of
    letting Alembic open a second one against a different URL.
"""

from __future__ import annotations

import importlib
import importlib.util
from logging.config import fileConfig

from alembic import context
from sqlalchemy import Connection, engine_from_config, pool

from titrate.infra.config import ConfigurationError, load_settings
from titrate.infra.db import Base

config = context.config

# Callers that already own the logging configuration (pytest, the demo driver)
# set configure_logger=False rather than having fileConfig stamp on their handlers.
if config.config_file_name is not None and config.attributes.get("configure_logger", True):
    fileConfig(config.config_file_name)

# Modules holding ORM models, imported so that Base.metadata is populated before
# autogenerate compares it against the database. Absent modules are skipped, so
# this file works against a checkout predating any of them. EVERY module that
# declares a table must be listed: a missing entry does not error, it silently
# produces an empty migration and a schema that drifts.
MODEL_MODULES: tuple[str, ...] = (
    "titrate.domain.models",
    "titrate.domain.price_models",
    "titrate.domain.events_model",
    "titrate.domain.agent_run_model",
    "titrate.domain.offer_model",
    "titrate.domain.task_models",
    "titrate.domain.correction_model",
    "titrate.domain.alert_model",
    "titrate.decision.risk.finding_model",
    "titrate.enrichment.matching.embedding_model",
)

for module_name in MODEL_MODULES:
    if importlib.util.find_spec(module_name) is not None:
        importlib.import_module(module_name)

target_metadata = Base.metadata


def _database_url() -> str:
    """Resolve the URL: ``-x db_url=...`` first, then application settings."""
    override = context.get_x_argument(as_dictionary=True).get("db_url")
    if override:
        return str(override)
    try:
        return load_settings().database.url
    except ConfigurationError as exc:
        raise ConfigurationError(
            f"{exc}\nAlembic reads the database URL from titrate settings, not alembic.ini. "
            "Set DATABASE__URL, or pass -x db_url=... for a one-off run."
        ) from exc


def _configure(**kwargs: object) -> None:
    context.configure(
        target_metadata=target_metadata,
        # Type changes are a real source of silent drift (numeric(14,4) widened,
        # text -> varchar); comparing them costs nothing at autogenerate time.
        compare_type=True,
        compare_server_default=True,
        include_schemas=False,
        **kwargs,
    )


def run_migrations_offline() -> None:
    """Emit SQL to stdout without a DBAPI connection (``alembic upgrade head --sql``)."""
    _configure(
        url=_database_url(),
        literal_binds=True,
        dialect_opts={"paramstyle": "named"},
    )
    with context.begin_transaction():
        context.run_migrations()


def _run(connection: Connection) -> None:
    _configure(connection=connection)
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Run migrations against a live connection."""
    existing = config.attributes.get("connection")
    if isinstance(existing, Connection):
        _run(existing)
        return

    section = config.get_section(config.config_ini_section, {})
    section["sqlalchemy.url"] = _database_url()
    connectable = engine_from_config(section, prefix="sqlalchemy.", poolclass=pool.NullPool)
    try:
        with connectable.connect() as connection:
            _run(connection)
    finally:
        connectable.dispose()


if context.is_offline_mode():
    run_migrations_offline()
else:
    run_migrations_online()

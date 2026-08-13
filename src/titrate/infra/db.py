"""SQLAlchemy 2.x engine, session factory and the FastAPI session dependency.

No domain model exists yet — ``Base.metadata`` is deliberately empty at this
point in the build. This module only establishes the declarative base that the
next wave's tables attach to, plus the connection machinery Alembic and the test
fixtures share.

Engine and session factory are built lazily from :func:`titrate.infra.config.get_settings`
rather than at import time. A module-level engine constructed on import would
open a pool during test collection and would make ``import titrate.infra.db``
fail on any machine without a database, which is exactly the coupling the
settings singleton exists to avoid.
"""

from __future__ import annotations

from collections.abc import Generator, Iterator
from contextlib import contextmanager
from functools import lru_cache
from typing import Any

from sqlalchemy import Engine, MetaData, create_engine
from sqlalchemy.engine import URL, make_url
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from titrate.infra.config import Settings, get_settings

__all__ = [
    "NAMING_CONVENTION",
    "Base",
    "SessionLocal",
    "build_engine",
    "build_session_factory",
    "dispose_engine",
    "get_engine",
    "get_session",
    "get_session_factory",
    "redact_url",
    "session_scope",
]

# Deterministic constraint and index names. Without this, Alembic autogenerate
# emits unnamed constraints that PostgreSQL then names for us, and a later
# migration that wants to drop one has nothing stable to refer to.
NAMING_CONVENTION: dict[str, str] = {
    "ix": "ix_%(table_name)s_%(column_0_N_name)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_N_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for every ORM model in the project.

    ``metadata`` is what ``alembic/env.py`` autogenerates against, so a model
    that does not subclass this base is invisible to migrations.
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def build_engine(settings: Settings, **overrides: Any) -> Engine:  # noqa: ANN401
    """Construct an :class:`~sqlalchemy.Engine` from settings.

    ``pool_pre_ping`` is on because the demo and the Celery workers hold
    connections across long virtual-time jumps, and a connection recycled by the
    server in the meantime should surface as a reconnect rather than an error.
    """
    kwargs: dict[str, Any] = {
        "echo": settings.database.echo,
        "pool_size": settings.database.pool_size,
        "pool_pre_ping": True,
        "future": True,
    }
    kwargs.update(overrides)
    return create_engine(settings.database.url, **kwargs)


def build_session_factory(engine: Engine) -> sessionmaker[Session]:
    """Bind a session factory to ``engine``.

    ``expire_on_commit=False`` so an object stays readable after the request's
    session commits; the alternative is a lazy refresh against a closed session.
    """
    return sessionmaker(bind=engine, expire_on_commit=False, autoflush=False, future=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the process-wide engine, building it on first use."""
    return build_engine(get_settings())


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the process-wide session factory, building it on first use."""
    return build_session_factory(get_engine())


def SessionLocal() -> Session:  # noqa: N802
    """Open a new :class:`~sqlalchemy.orm.Session` on the process-wide engine.

    Named for the conventional SQLAlchemy factory rather than in snake_case so
    that it reads the way every SQLAlchemy tutorial and later maintainer expects.
    """
    return get_session_factory()()


def dispose_engine() -> None:
    """Drop the cached engine and factory, closing the pool.

    Used by tests and by anything that reconfigures the database URL mid-process.
    Application code should never need it.
    """
    if get_engine.cache_info().currsize:
        get_engine().dispose()
    get_session_factory.cache_clear()
    get_engine.cache_clear()


def get_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a request-scoped session.

    The dependency never commits. A route that writes commits explicitly, so the
    transaction boundary is visible at the call site rather than implied by
    whether the response happened to raise.
    """
    session = SessionLocal()
    try:
        yield session
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@contextmanager
def session_scope(factory: sessionmaker[Session] | None = None) -> Iterator[Session]:
    """Context-manager form for non-HTTP callers (Celery tasks, CLI, seeding).

    Commits on clean exit, rolls back on exception. Not a FastAPI dependency:
    use :func:`get_session` there so the framework owns the lifecycle.
    """
    session = (factory or get_session_factory())()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def redact_url(url: str | URL) -> str:
    """Render a database URL with the password masked, safe for logs and errors."""
    return make_url(url).render_as_string(hide_password=True)

"""Shared test fixtures.

The environment defaults below are applied at import time, not in a fixture,
because ``tests/`` modules import ``titrate.main`` at collection time and the app
resolves configuration at startup.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Database fixtures (``db_engine``, ``db_session``, ``virtual_clock``) live in
# their own module so the agent that wrote them did not have to edit this file.
# Registered here, they are available to every test without an import.
pytest_plugins = ["tests.fixtures_db"]

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"

# Port 5433, not 5432: a natively installed PostgreSQL commonly already holds
# 5432 on a developer machine, and a published container port loses that race
# silently — connections reach the wrong server and fail on a missing role.
# docker-compose.yml publishes the same ${POSTGRES_PORT:-5433}.
#
# ``db_engine`` does not connect to this URL directly; it appends ``_test`` to
# the database name (see tests/fixtures_db.resolve_test_database_url), so the
# suite can never be pointed at a database holding real data.
DEFAULT_DATABASE_URL = "postgresql+psycopg://titrate:titrate@localhost:5433/titrate"

os.environ.setdefault("TITRATE_CONFIG_FILE", str(CONFIG_FILE))
os.environ.setdefault("DATABASE__URL", DEFAULT_DATABASE_URL)
os.environ.setdefault("ENVIRONMENT", "test")
# Not setdefault: replay is not negotiable. A live call from the suite would be
# non-deterministic and billed, so the mode is forced regardless of the developer's
# shell or a .env file.
os.environ["LLM__MODE"] = "replay"

from titrate.infra.config import Settings, load_settings, reset_settings_cache  # noqa: E402
from titrate.infra.embeddings.base import EmbeddingClient  # noqa: E402
from titrate.infra.embeddings.factory import build_embedding_client  # noqa: E402
from titrate.infra.llm.base import LLMClient  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402

REQUIRE_DATABASE_ENV = "TITRATE_REQUIRE_DATABASE"


def pytest_sessionstart(session: pytest.Session) -> None:
    """Refuse to run at all if a database was promised and is not there.

    ``db_engine`` skips when PostgreSQL is unreachable, which is the right
    behaviour on a laptop that has not run ``docker compose up -d db``. It is the
    wrong behaviour in CI, where a misconfigured service container would produce
    a green build in which none of the persistence tests actually ran. Setting
    ``TITRATE_REQUIRE_DATABASE`` converts that quiet skip into a loud failure
    before the first test executes.
    """
    if os.environ.get(REQUIRE_DATABASE_ENV) not in {"1", "true", "yes"}:
        return

    # Imported here rather than at module scope so the check costs nothing —
    # and drags in no driver — on the ordinary path where the flag is unset.
    from sqlalchemy import create_engine
    from sqlalchemy.engine import make_url
    from sqlalchemy.exc import SQLAlchemyError
    from sqlalchemy.pool import NullPool

    from tests.fixtures_db import MAINTENANCE_DATABASE, resolve_test_database_url

    url = make_url(resolve_test_database_url()).set(database=MAINTENANCE_DATABASE)
    engine = create_engine(url, poolclass=NullPool, connect_args={"connect_timeout": 5})
    try:
        with engine.connect():
            pass
    except SQLAlchemyError as exc:
        raise pytest.UsageError(
            f"{REQUIRE_DATABASE_ENV} is set but PostgreSQL is unreachable at "
            f"{url.render_as_string(hide_password=True)}: {exc}"
        ) from exc
    finally:
        engine.dispose()


@pytest.fixture(autouse=True)
def _isolated_settings_cache() -> Iterator[None]:
    """Give every test a clean settings singleton in both directions."""
    reset_settings_cache()
    yield
    reset_settings_cache()


@pytest.fixture
def settings() -> Settings:
    """Loaded settings with the LLM forced into replay mode."""
    loaded = load_settings(config_file=CONFIG_FILE)
    assert loaded.llm.mode == "replay", (
        "the test suite must never run against a live model; "
        f"llm.mode resolved to {loaded.llm.mode!r}"
    )
    return loaded


@pytest.fixture
def llm_client(settings: Settings) -> LLMClient:
    """The configured LLM stack, which the forced replay mode pins to fixtures.

    ``build_llm_client`` returns ``ReplayLLMClient`` before it looks at the
    provider or the key, so this fixture cannot open a socket.
    """
    return build_llm_client(settings)


@pytest.fixture
def embedding_client(settings: Settings) -> EmbeddingClient:
    """The configured embedding stack, likewise pinned to replay by ``llm.mode``."""
    return build_embedding_client(settings)

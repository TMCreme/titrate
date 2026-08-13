"""The walking skeleton: the app starts and answers."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from titrate.infra.config import ConfigurationError
from titrate.main import app, create_app


def test_health_returns_ok() -> None:
    with TestClient(app) as client:
        response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_startup_resolves_settings() -> None:
    with TestClient(app) as client:
        client.get("/health")
    assert app.state.settings.llm.mode == "replay"


def test_startup_fails_fast_on_bad_config(monkeypatch: pytest.MonkeyPatch) -> None:
    """A missing database URL must break startup, not surface as a 500 later."""
    monkeypatch.delenv("DATABASE__URL", raising=False)
    monkeypatch.setenv("TITRATE_CONFIG_FILE", "config/default.yaml")

    with pytest.raises(ConfigurationError, match="database.url"), TestClient(create_app()):
        pass  # pragma: no cover - lifespan raises before the body runs

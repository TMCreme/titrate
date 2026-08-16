"""Configuration loading, precedence, and loud failure on missing required keys."""

from __future__ import annotations

from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
import yaml

from titrate.infra.config import (
    DEFAULT_EFFORT,
    DEFAULT_MODELS,
    PURPOSES,
    ConfigurationError,
    Settings,
    get_settings,
    load_settings,
    reset_settings_cache,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_CONFIG = REPO_ROOT / "config" / "default.yaml"

MINIMAL_YAML: dict[str, Any] = {
    "environment": "yaml-env",
    "database": {"url": "postgresql+psycopg://u:p@localhost:5432/from_yaml", "pool_size": 9},
    "confidence": {"auto_accept_min": 0.77},
    "agent": {"rounds_budget": 7},
}


def load(config_file: Path, **overrides: Any) -> Settings:
    """Load settings with the developer's real .env deliberately out of the picture.

    ``_env_file=None`` is pydantic-settings' own switch for disabling the dotenv
    source; without it these tests would pass or fail depending on whose machine
    they run on.
    """
    return load_settings(config_file=config_file, _env_file=None, **overrides)


@pytest.fixture
def yaml_file(tmp_path: Path) -> Path:
    path = tmp_path / "settings.yaml"
    path.write_text(yaml.safe_dump(MINIMAL_YAML))
    return path


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Start each test from a known environment rather than the developer's shell."""
    for var in (
        "DATABASE__URL",
        "DATABASE__POOL_SIZE",
        "ENVIRONMENT",
        "AGENT__ROUNDS_BUDGET",
        "CONFIDENCE__AUTO_ACCEPT_MIN",
        "LLM__API_KEY",
        "ANTHROPIC_API_KEY",
        "VOYAGE_API_KEY",
    ):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("LLM__MODE", "replay")


def test_loads_from_yaml(yaml_file: Path) -> None:
    settings = load(yaml_file)

    assert settings.environment == "yaml-env"
    assert settings.database.url.endswith("/from_yaml")
    assert settings.database.pool_size == 9
    assert settings.agent.rounds_budget == 7
    assert settings.confidence.auto_accept_min == Decimal("0.77")


def test_env_overrides_yaml(yaml_file: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE__URL", "postgresql+psycopg://u:p@localhost:5432/from_env")
    monkeypatch.setenv("AGENT__ROUNDS_BUDGET", "5")

    settings = load(yaml_file)

    assert settings.database.url.endswith("/from_env")
    assert settings.agent.rounds_budget == 5
    # Untouched YAML values survive the overlay rather than being replaced wholesale.
    assert settings.database.pool_size == 9
    assert settings.confidence.auto_accept_min == Decimal("0.77")


def test_explicit_overrides_beat_environment(
    yaml_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ENVIRONMENT", "from-env")
    assert load(yaml_file, environment="explicit").environment == "explicit"


def test_missing_database_url_raises_naming_the_key(tmp_path: Path) -> None:
    empty = tmp_path / "empty.yaml"
    empty.write_text("{}\n")

    with pytest.raises(ConfigurationError) as excinfo:
        load(empty)

    message = str(excinfo.value)
    assert "database.url" in message
    assert "DATABASE__URL" in message


def test_missing_api_key_raises_naming_the_key_when_not_replaying(yaml_file: Path) -> None:
    with pytest.raises(ConfigurationError) as excinfo:
        load(yaml_file, llm={"mode": "live"})

    message = str(excinfo.value)
    assert "llm.api_key" in message
    assert "ANTHROPIC_API_KEY" in message


def test_replay_mode_needs_no_api_key(yaml_file: Path) -> None:
    settings = load(yaml_file)
    assert settings.llm.mode == "replay"
    assert settings.llm.api_key is None


def test_require_api_key_names_the_key_when_absent(yaml_file: Path) -> None:
    settings = load(yaml_file)
    with pytest.raises(ConfigurationError, match="ANTHROPIC_API_KEY"):
        settings.require_api_key()


def test_anthropic_api_key_env_var_folds_into_llm_settings(
    yaml_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-not-real")
    monkeypatch.setenv("LLM__MODE", "record")

    settings = load(yaml_file)

    assert settings.llm.api_key is not None
    assert settings.require_api_key() == "sk-test-not-real"
    # SecretStr keeps the value out of logs and tracebacks.
    assert "sk-test-not-real" not in repr(settings.llm)


def test_missing_config_file_raises(tmp_path: Path) -> None:
    with pytest.raises(ConfigurationError, match="config file not found"):
        load(tmp_path / "nope.yaml")


def test_every_purpose_has_a_model_and_an_effort(yaml_file: Path) -> None:
    settings = load(yaml_file)

    assert set(settings.llm.models) == set(PURPOSES)
    assert set(settings.llm.effort) == set(PURPOSES)
    for purpose in PURPOSES:
        assert settings.llm.model_for(purpose) == DEFAULT_MODELS[purpose]
        assert settings.llm.effort_for(purpose) == DEFAULT_EFFORT[purpose]


def test_repo_default_yaml_matches_the_contract_defaults() -> None:
    """config/default.yaml is the committed source of truth for AGENT_CONTRACT §3."""
    settings = load(REPO_CONFIG, database={"url": "postgresql+psycopg://u:p@h:5432/d"})

    assert settings.llm.effort_for("extraction") == "low"
    assert settings.llm.effort_for("extraction_repair") == "medium"
    assert settings.llm.effort_for("adjudication") == "low"
    assert settings.llm.effort_for("consensus") == "medium"
    assert settings.llm.effort_for("drafting") == "low"
    assert settings.llm.effort_for("simulation") == "low"
    assert settings.llm.effort_for("generation") == "medium"
    # AGENT_CONTRACT §3: five purposes on Opus, and simulation/generation on
    # Haiku as a budget decision — in both the model supplies wording, never
    # judgement. Pinned per purpose rather than "all Opus" so a downgrade of
    # extraction, the project's quality claim, cannot pass unnoticed.
    assert settings.llm.model_for("extraction") == "claude-opus-5"
    assert settings.llm.model_for("extraction_repair") == "claude-opus-5"
    assert settings.llm.model_for("adjudication") == "claude-opus-5"
    assert settings.llm.model_for("consensus") == "claude-opus-5"
    assert settings.llm.model_for("drafting") == "claude-sonnet-5"
    assert settings.llm.model_for("simulation") == "claude-haiku-4-5"
    assert settings.llm.model_for("generation") == "claude-haiku-4-5"
    assert settings.embedding.provider == "hashing"
    assert settings.confidence.consensus_fields == ["unit_price", "quantity", "strength_value"]


def test_no_temperature_field_anywhere() -> None:
    """temperature / top_p / top_k are HTTP 400 on claude-opus-5. They must not exist."""
    settings = load(REPO_CONFIG, database={"url": "postgresql+psycopg://u:p@h:5432/d"})

    def keys_of(node: object) -> list[str]:
        if not isinstance(node, dict):
            return []
        found = [str(key) for key in node]
        for value in node.values():
            found.extend(keys_of(value))
        return found

    names = {key.lower() for key in keys_of(settings.model_dump())}
    assert not names & {"temperature", "top_p", "top_k"}


def test_partial_purpose_override_keeps_the_other_defaults(yaml_file: Path) -> None:
    settings = load(yaml_file, llm={"models": {"extraction": "claude-haiku-4-5"}})

    assert settings.llm.model_for("extraction") == "claude-haiku-4-5"
    assert settings.llm.model_for("drafting") == "claude-sonnet-5"


def test_unknown_purpose_key_is_rejected(yaml_file: Path) -> None:
    with pytest.raises(ConfigurationError, match="unknown purpose"):
        load(yaml_file, llm={"models": {"summarisation": "claude-opus-5"}})


def test_invalid_effort_level_is_rejected(yaml_file: Path) -> None:
    with pytest.raises(ConfigurationError, match="invalid effort level"):
        load(yaml_file, llm={"effort": {"extraction": "blazing"}})


def test_get_settings_is_a_cached_singleton(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("DATABASE__URL", "postgresql+psycopg://u:p@localhost:5432/singleton")
    monkeypatch.setenv("TITRATE_CONFIG_FILE", str(REPO_CONFIG))
    reset_settings_cache()

    first = get_settings()
    assert get_settings() is first

    reset_settings_cache()
    assert get_settings() is not first

"""Typed application configuration.

Every tunable in the specification lives here so that later layers reference
configuration rather than inventing constants. Precedence, highest first:

    explicit overrides  >  process environment  >  .env  >  YAML overlay  >  defaults

Nested values use the ``__`` delimiter, e.g. ``CONFIDENCE__AUTO_ACCEPT_MIN=0.9``.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from decimal import Decimal
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, SecretStr, ValidationError, model_validator
from pydantic.fields import FieldInfo
from pydantic_core import ErrorDetails
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

__all__ = [
    "AgentSettings",
    "AlertSettings",
    "BudgetSettings",
    "ConfidenceSettings",
    "ConfigurationError",
    "DatabaseSettings",
    "EmbeddingSettings",
    "LLMMode",
    "LLMSettings",
    "Purpose",
    "RedisSettings",
    "RiskSettings",
    "Settings",
    "get_settings",
    "load_settings",
    "reset_settings_cache",
]

# Kept in sync by hand with AGENT_CONTRACT.md §3 and infra/llm/base.py's Purpose.
# Duplicated rather than imported because infra/llm does not exist yet and config
# must not grow a dependency on it in either direction.
Purpose = Literal[
    "extraction",
    "extraction_repair",
    "adjudication",
    "consensus",
    "drafting",
    "simulation",
    "generation",
]

PURPOSES: tuple[str, ...] = (
    "extraction",
    "extraction_repair",
    "adjudication",
    "consensus",
    "drafting",
    "simulation",
    "generation",
)

Effort = Literal["low", "medium", "high", "xhigh", "max"]
LLMMode = Literal["live", "record", "replay"]

# AGENT_CONTRACT §3. The two Haiku entries are a budget decision, not a quality
# judgement: for simulation and generation the model supplies wording, never
# judgement, and the saving is what keeps a re-record inside the §3.1 ceiling.
DEFAULT_MODELS: dict[str, str] = {
    "extraction": "claude-opus-5",
    "extraction_repair": "claude-opus-5",
    "adjudication": "claude-opus-5",
    "consensus": "claude-opus-5",
    # Sonnet, not Opus: the draft is prose, and the expensive failure — an
    # invented price — is caught by a deterministic guard and a human approval
    # step rather than by model judgement. See AGENT_CONTRACT section 3.1.
    "drafting": "claude-sonnet-5",
    "simulation": "claude-haiku-4-5",
    "generation": "claude-haiku-4-5",
}

DEFAULT_EFFORT: dict[str, str] = {
    "extraction": "low",
    "extraction_repair": "medium",
    "adjudication": "low",
    "consensus": "medium",
    "drafting": "low",
    "simulation": "low",
    "generation": "medium",
}

_DEFAULT_CONFIG_FILE = Path("config/default.yaml")
_CONFIG_FILE_ENV_VAR = "TITRATE_CONFIG_FILE"

# Set only by ``load_settings(config_file=...)`` inside a context manager. Not
# mutable application state: it exists so the YAML source, which pydantic
# constructs for us, can see an explicitly requested path.
_config_file_override: Path | None = None


class ConfigurationError(RuntimeError):
    """Raised at startup when configuration is missing or invalid."""


class DatabaseSettings(BaseModel):
    """PostgreSQL connection. ``url`` has no default: it must be supplied."""

    url: str
    echo: bool = False
    pool_size: int = Field(default=5, ge=1)


class RedisSettings(BaseModel):
    url: str = "redis://localhost:6379/0"


class LLMSettings(BaseModel):
    """Model provider configuration.

    There is deliberately no ``temperature`` field anywhere in this file.
    ``temperature``/``top_p``/``top_k`` are HTTP 400 on claude-opus-5; determinism
    comes from ``effort`` plus the record/replay layer (AGENT_CONTRACT §2 I2).
    """

    provider: str = "anthropic"
    model_id: str = "claude-opus-5"
    api_key: SecretStr | None = None
    mode: LLMMode = "replay"
    fixtures_dir: Path = Path("fixtures/llm")
    max_tokens: int = Field(default=16000, ge=1)
    models: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_MODELS))
    effort: dict[str, str] = Field(default_factory=lambda: dict(DEFAULT_EFFORT))

    @model_validator(mode="after")
    def _fill_and_check_purpose_maps(self) -> LLMSettings:
        for name, mapping, fallback in (
            ("models", self.models, DEFAULT_MODELS),
            ("effort", self.effort, DEFAULT_EFFORT),
        ):
            for purpose in PURPOSES:
                mapping.setdefault(purpose, fallback[purpose])
            unknown = sorted(set(mapping) - set(PURPOSES))
            if unknown:
                raise ValueError(f"llm.{name} has unknown purpose key(s): {', '.join(unknown)}")
        bad_effort = sorted(
            {v for v in self.effort.values() if v not in ("low", "medium", "high", "xhigh", "max")}
        )
        if bad_effort:
            raise ValueError(f"llm.effort has invalid effort level(s): {', '.join(bad_effort)}")
        return self

    def model_for(self, purpose: str) -> str:
        return self.models[purpose]

    def effort_for(self, purpose: str) -> str:
        return self.effort[purpose]


class EmbeddingSettings(BaseModel):
    """Embeddings are a separate seam: Anthropic has no embeddings API.

    ``hashing`` is the default because it is free, offline and reproducible.
    """

    provider: Literal["hashing", "voyage", "local"] = "hashing"
    model_id: str = "hashing-char-tfidf-v1"
    dimensions: int = Field(default=512, ge=8)
    api_key: SecretStr | None = None


class AgentSettings(BaseModel):
    rounds_budget: int = Field(default=3, ge=0)
    time_budget_hours: int = Field(default=120, ge=1)
    chase_interval_hours: int = Field(default=48, ge=1)
    no_progress_limit: int = Field(default=2, ge=1)


class ConfidenceSettings(BaseModel):
    auto_accept_min: Decimal = Decimal("0.85")
    fuzzy_threshold: Decimal = Decimal("0.88")
    embedding_threshold: Decimal = Decimal("0.82")
    ambiguity_delta: Decimal = Decimal("0.03")
    consensus_fields: list[str] = Field(
        default_factory=lambda: ["unit_price", "quantity", "strength_value"]
    )
    #: spec §3.5's required set, which that section opens by calling
    #: "configurable". ``decision/confidence.py`` may not read settings (it is
    #: the pure layer), so it mirrors this list as ``DEFAULT_REQUIRED_FIELDS``
    #: and takes ``required_fields`` as a keyword; the composition root passes
    #: this value. A test pins the two lists against each other, so a change
    #: here that the pure default does not follow fails the suite rather than
    #: producing two definitions of "actionable".
    required_fields: list[str] = Field(
        default_factory=lambda: [
            "inn",
            "strength_value",
            "strength_unit",
            "dosage_form",
            "pack_size",
            "quantity",
            "unit_price",
            "currency",
            "incoterm",
            "shelf_life_months",
        ]
    )


class RiskSettings(BaseModel):
    min_shelf_life_months: int = 24
    price_band_sigma: Decimal = Decimal("2.5")
    quantity_multiple_limit: int = 100
    max_lead_time_days: int = 180


class AlertSettings(BaseModel):
    """Where a fired alert goes besides the ``alert`` table (spec §10.3).

    ``webhook_url`` is unset by default and that is the intended production
    default as well as the CI one: the table is the record and the log is the
    notification, so an unconfigured deployment loses nothing. A webhook is an
    addition, never the only copy — :mod:`titrate.telemetry.alerts` writes the
    row first and fans out afterwards, so a sink that fails loses a
    notification and never a fact.

    Declared here rather than in ``telemetry/alerts.py`` because configuration
    is layer 1 and telemetry is layer 6; the detector reads it back by
    ``getattr`` so it keeps working against a checkout that predates this class.
    """

    webhook_url: str | None = None
    webhook_timeout_seconds: float = Field(default=5.0, gt=0)


class BudgetSettings(BaseModel):
    """The recording budget's hard ceiling (AGENT_CONTRACT §3.1).

    ``ceiling_usd`` is ``Decimal`` because its only use is a boundary comparison
    — ``spent + estimated > ceiling`` — which is exactly where a binary float
    compares wrong. The ledger sits beside the fixtures whose cost it accounts
    for and is committed, so the balance survives a clean checkout.
    """

    ceiling_usd: Decimal = Decimal("10.00")
    # ``None`` means "beside the fixtures whose cost it accounts for", i.e.
    # ``llm.fixtures_dir / .ledger.json`` — which resolves to the contract's
    # fixtures/llm/.ledger.json with the default fixtures_dir. Deriving rather
    # than pinning is deliberate: a run pointed at a different fixtures_dir must
    # not keep booking its spend against the ledger of a corpus it is not
    # writing. Set this only to put the ledger somewhere else on purpose.
    ledger_path: Path | None = None


class _YamlSettingsSource(PydanticBaseSettingsSource):
    """Overlay source reading the YAML file resolved by ``_resolve_config_file``."""

    def get_field_value(self, field: FieldInfo, field_name: str) -> tuple[Any, str, bool]:
        raise NotImplementedError  # pragma: no cover - pydantic only calls __call__

    def __call__(self) -> dict[str, Any]:
        path = _resolve_config_file()
        if path is None:
            return {}
        if not path.is_file():
            raise ConfigurationError(f"config file not found: {path}")
        loaded = yaml.safe_load(path.read_text()) or {}
        if not isinstance(loaded, dict):
            raise ConfigurationError(f"config file {path} must contain a YAML mapping at the root")
        return loaded


def _resolve_config_file() -> Path | None:
    if _config_file_override is not None:
        return _config_file_override
    from_env = os.environ.get(_CONFIG_FILE_ENV_VAR)
    if from_env:
        return Path(from_env)
    return _DEFAULT_CONFIG_FILE if _DEFAULT_CONFIG_FILE.is_file() else None


class Settings(BaseSettings):
    """Root settings object. Construct via :func:`get_settings` or :func:`load_settings`."""

    model_config = SettingsConfigDict(
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    app_name: str = "titrate"
    environment: str = "local"

    # Convenience aliases so the conventional provider env vars work unprefixed.
    # Folded into llm.api_key / embedding.api_key by the validator below.
    anthropic_api_key: SecretStr | None = None
    voyage_api_key: SecretStr | None = None

    database: DatabaseSettings
    redis: RedisSettings = Field(default_factory=RedisSettings)
    llm: LLMSettings = Field(default_factory=LLMSettings)
    embedding: EmbeddingSettings = Field(default_factory=EmbeddingSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)
    confidence: ConfidenceSettings = Field(default_factory=ConfidenceSettings)
    risk: RiskSettings = Field(default_factory=RiskSettings)
    alerts: AlertSettings = Field(default_factory=AlertSettings)
    budget: BudgetSettings = Field(default_factory=BudgetSettings)

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            _YamlSettingsSource(settings_cls),
            file_secret_settings,
        )

    @model_validator(mode="after")
    def _resolve_keys(self) -> Settings:
        # Alias folding and the required-key check live in one validator because
        # the check depends on the folding having already happened.
        if self.llm.api_key is None and self.anthropic_api_key is not None:
            self.llm.api_key = self.anthropic_api_key
        if self.embedding.api_key is None and self.voyage_api_key is not None:
            self.embedding.api_key = self.voyage_api_key

        # In replay mode no request can reach the provider, so a key is genuinely
        # not required — that is what lets CI run with no secrets at all.
        if self.llm.mode != "replay" and self.llm.api_key is None:
            raise ValueError(
                "missing required configuration: llm.api_key "
                "(set ANTHROPIC_API_KEY or LLM__API_KEY) — required when llm.mode is "
                f"{self.llm.mode!r}"
            )
        return self

    def require_api_key(self) -> str:
        """Return the provider key, raising a named error if it is absent."""
        if self.llm.api_key is None:
            raise ConfigurationError(
                "missing required configuration: llm.api_key (set ANTHROPIC_API_KEY)"
            )
        return self.llm.api_key.get_secret_value()


@contextmanager
def _config_file_scope(config_file: Path | None) -> Iterator[None]:
    global _config_file_override
    previous = _config_file_override
    if config_file is not None:
        _config_file_override = Path(config_file)
    try:
        yield
    finally:
        _config_file_override = previous


def _required_leaves(annotation: Any, prefix: tuple[str, ...]) -> list[tuple[str, ...]]:  # noqa: ANN401
    """Expand a missing nested model into the concrete keys the operator must set.

    Pydantic reports an absent ``database`` section as one error on ``database``,
    which tells nobody which variable to export.
    """
    if isinstance(annotation, type) and issubclass(annotation, BaseModel):
        leaves = [
            leaf
            for name, field in annotation.model_fields.items()
            if field.is_required()
            for leaf in _required_leaves(field.annotation, (*prefix, name))
        ]
        if leaves:
            return leaves
    return [prefix]


def _expand(loc: tuple[Any, ...]) -> list[tuple[str, ...]]:
    annotation: Any = Settings
    for part in loc:
        if not (isinstance(annotation, type) and issubclass(annotation, BaseModel)):
            return [tuple(str(p) for p in loc)]
        field = annotation.model_fields.get(str(part))
        if field is None:
            return [tuple(str(p) for p in loc)]
        annotation = field.annotation
    return _required_leaves(annotation, tuple(str(part) for part in loc))


def _describe(error: ErrorDetails) -> str:
    loc = tuple(error["loc"])
    paths = _expand(loc) if error["type"] == "missing" else [tuple(str(p) for p in loc)]
    named = ", ".join(f"{'.'.join(path)} (env {'__'.join(path).upper()})" for path in paths if path)
    return f"{named}: {error['msg']}" if named else str(error["msg"])


def load_settings(*, config_file: Path | None = None, **overrides: Any) -> Settings:  # noqa: ANN401
    """Build a fresh :class:`Settings`, raising :class:`ConfigurationError` on bad input.

    ``overrides`` are highest precedence and exist for tests and for the CLI.
    """
    with _config_file_scope(config_file):
        try:
            return Settings(**overrides)
        except ValidationError as exc:
            details = "; ".join(_describe(error) for error in exc.errors())
            raise ConfigurationError(f"invalid configuration: {details}") from exc


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings singleton."""
    return load_settings()


def reset_settings_cache() -> None:
    """Drop the cached singleton. Tests use this; application code should not."""
    get_settings.cache_clear()

"""Assemble the embedding client from configuration.

Provider selection follows AGENT_CONTRACT §4: ``hashing`` is the default, and a
present ``VOYAGE_API_KEY`` promotes the *default* to Voyage automatically. An
explicit ``embedding.provider`` in config always wins, so the promotion can never
override a deliberate choice.

The same record/replay decorators as the LLM seam wrap whatever is selected, so
CI never calls an embedding provider either.
"""

from __future__ import annotations

from pathlib import Path

from titrate.infra.config import Settings
from titrate.infra.embeddings.base import (
    EmbeddingClient,
    EmbeddingError,
    RecordingEmbeddingClient,
    ReplayEmbeddingClient,
)
from titrate.infra.embeddings.hashing_embedder import HashingEmbeddingClient
from titrate.infra.embeddings.local_embedder import LocalEmbeddingClient
from titrate.infra.embeddings.voyage_embedder import VoyageEmbeddingClient

__all__ = ["build_embedding_client", "resolve_provider"]

#: Where embedding fixtures live, relative to the LLM fixtures directory's parent.
EMBEDDING_FIXTURE_DIRNAME = "embeddings"


def resolve_provider(settings: Settings) -> str:
    """The provider actually used, after the Voyage auto-promotion."""
    configured = settings.embedding.provider
    if configured == "hashing" and settings.embedding.api_key is not None:
        return "voyage"
    return configured


def build_embedding_client(
    settings: Settings, *, fixtures_dir: Path | None = None
) -> EmbeddingClient:
    """Return the embedding stack ``llm.mode`` and ``embedding.provider`` ask for."""
    directory = fixtures_dir or _default_fixtures_dir(settings)
    model_id = _model_id(settings)

    if settings.llm.mode == "replay":
        return ReplayEmbeddingClient(model_id=model_id, fixtures_dir=directory)

    inner = _build_provider(settings)
    if settings.llm.mode == "record":
        return RecordingEmbeddingClient(inner, model_id=model_id, fixtures_dir=directory)
    return inner


def _default_fixtures_dir(settings: Settings) -> Path:
    return Path(settings.llm.fixtures_dir).parent / EMBEDDING_FIXTURE_DIRNAME


def _model_id(settings: Settings) -> str:
    """The model id stored alongside every cached vector.

    ``catalogue_embedding.model_id`` exists so that switching adapters
    invalidates the cache cleanly instead of mixing two vector spaces, which
    means the id must reflect the *resolved* provider, not the configured one.
    """
    provider = resolve_provider(settings)
    configured = settings.embedding.model_id
    if provider == "hashing":
        return configured
    if provider == "voyage":
        return configured if configured.startswith("voyage") else "voyage-3"
    return configured if "/" in configured else "sentence-transformers/all-MiniLM-L6-v2"


def _build_provider(settings: Settings) -> EmbeddingClient:
    provider = resolve_provider(settings)
    model_id = _model_id(settings)

    if provider == "hashing":
        return HashingEmbeddingClient(model_id=model_id, dimensions=settings.embedding.dimensions)
    if provider == "voyage":
        if settings.embedding.api_key is None:
            raise EmbeddingError(
                "embedding.provider is 'voyage' but no key is configured "
                "(set VOYAGE_API_KEY or EMBEDDING__API_KEY)"
            )
        return VoyageEmbeddingClient(
            api_key=settings.embedding.api_key.get_secret_value(), model_id=model_id
        )
    if provider == "local":
        return LocalEmbeddingClient(model_id=model_id)

    raise EmbeddingError(
        f"unknown embedding.provider: {provider!r} (expected hashing, voyage or local)"
    )

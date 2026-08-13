"""Embeddings — a separate seam because Anthropic has no embeddings API.

``from titrate.infra.embeddings import EmbeddingClient, build_embedding_client``
is the whole public surface. The default adapter is lexical, not semantic; see
:mod:`titrate.infra.embeddings.hashing_embedder` for why.
"""

from __future__ import annotations

from titrate.infra.embeddings.base import (
    EmbeddingClient,
    EmbeddingError,
    EmbeddingResult,
    RecordingEmbeddingClient,
    ReplayEmbeddingClient,
    WarmableEmbeddingClient,
    embedding_fixture_path,
    embedding_request_hash,
)
from titrate.infra.embeddings.factory import build_embedding_client, resolve_provider
from titrate.infra.embeddings.hashing_embedder import HashingEmbeddingClient
from titrate.infra.embeddings.local_embedder import LocalEmbeddingClient
from titrate.infra.embeddings.voyage_embedder import VoyageEmbeddingClient

__all__ = [
    "EmbeddingClient",
    "EmbeddingError",
    "EmbeddingResult",
    "HashingEmbeddingClient",
    "LocalEmbeddingClient",
    "RecordingEmbeddingClient",
    "ReplayEmbeddingClient",
    "VoyageEmbeddingClient",
    "WarmableEmbeddingClient",
    "build_embedding_client",
    "embedding_fixture_path",
    "embedding_request_hash",
    "resolve_provider",
]

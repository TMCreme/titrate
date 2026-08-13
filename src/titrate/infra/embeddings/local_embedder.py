"""Local sentence-transformers adapter, behind the optional ``[semantic]`` extra.

``sentence_transformers`` is imported **inside** the methods, not at module
scope, so importing this module — which ``infra.embeddings`` does eagerly — costs
nothing and the default Docker image stays small. Only a deployment that
actually selects ``embedding.provider: local`` needs the dependency.
"""

from __future__ import annotations

import importlib
import time
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from titrate.infra.embeddings.base import (
    EmbeddingError,
    EmbeddingResult,
    elapsed_ms,
    embedding_call,
)

__all__ = ["DEFAULT_MODEL_ID", "LocalEmbeddingClient"]

DEFAULT_MODEL_ID = "sentence-transformers/all-MiniLM-L6-v2"


class LocalEmbeddingClient:
    """MiniLM sentence embeddings computed in-process."""

    def __init__(self, *, model_id: str = DEFAULT_MODEL_ID) -> None:
        self._model_id = model_id
        self._model: Any | None = None

    @property
    def model_id(self) -> str:
        return self._model_id

    async def warm_up(self, *, corpus: Sequence[str]) -> None:
        """Load the weights. Nothing is fitted — the model is already trained."""
        self._load()

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult:
        model = self._load()
        started = time.perf_counter()
        encoded = model.encode(list(texts), normalize_embeddings=True)
        vectors = [[float(value) for value in row] for row in encoded]
        return vectors, embedding_call(
            model_id=self._model_id,
            purpose=purpose,
            prompt_tokens=0,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_ms(started),
        )

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            # importlib rather than a bare `from sentence_transformers import ...`:
            # the package is an optional extra with no type stubs, so a static
            # import would fail typechecking in the default install where it is
            # legitimately absent.
            module = importlib.import_module("sentence_transformers")
        except ImportError as exc:
            raise EmbeddingError(
                "embedding.provider is 'local' but sentence-transformers is not "
                "installed; install the optional extra: pip install -e '.[semantic]'"
            ) from exc
        self._model = module.SentenceTransformer(self._model_id)
        return self._model

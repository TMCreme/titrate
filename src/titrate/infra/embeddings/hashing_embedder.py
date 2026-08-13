"""The default embedding adapter: deterministic character-n-gram TF-IDF.

Free, offline and reproducible. ``analyzer="char_wb"`` with 3-5 grams is chosen
because the failure mode this tier exists to absorb is *spelling*, not synonymy —
"Amoxycillin" against "Amoxicillin", "Paracetemol" against "Paracetamol".
Character n-grams score those pairs highly; a word-level vectoriser scores them
zero.

The vectoriser is fitted **once**, at warm-up, over the catalogue corpus, and is
transform-only afterwards. Fitting per query would make every vector depend on
the query set and quietly invalidate the cached catalogue vectors.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from titrate.infra.embeddings.base import (
    EmbeddingError,
    EmbeddingResult,
    elapsed_ms,
    embedding_call,
)

__all__ = ["DEFAULT_MODEL_ID", "HashingEmbeddingClient"]

DEFAULT_MODEL_ID = "hashing-char-tfidf-v1"


class HashingEmbeddingClient:
    """Lexical vectoriser over the catalogue. Not a semantic model."""

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MODEL_ID,
        dimensions: int = 512,
        ngram_range: tuple[int, int] = (3, 5),
    ) -> None:
        self._model_id = model_id
        self._dimensions = dimensions
        self._vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=ngram_range,
            # Bounding the feature count gives every vector the same width without
            # a dimensionality reduction step, which would introduce a random seed.
            max_features=dimensions,
            lowercase=True,
            sublinear_tf=True,
            dtype=np.float64,
        )
        self._fitted = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def dimensions(self) -> int:
        return self._dimensions

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    async def warm_up(self, *, corpus: Sequence[str]) -> None:
        """Fit the vocabulary over the catalogue. Idempotent per corpus."""
        documents = [text for text in corpus if text and text.strip()]
        if not documents:
            raise EmbeddingError("cannot fit the hashing embedder on an empty corpus")
        self._vectorizer.fit(documents)
        self._fitted = True

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult:
        if not self._fitted:
            raise EmbeddingError(
                "hashing embedder used before warm_up(); fit it over the catalogue "
                "once at start-up rather than per query"
            )
        started = time.perf_counter()
        matrix = self._vectorizer.transform(texts).toarray()
        vectors = [self._pad(row) for row in matrix]
        return vectors, embedding_call(
            model_id=self._model_id,
            purpose=purpose,
            # Offline and free: there are no provider tokens to report and no cost
            # to attribute, and inventing a token count would corrupt spec §10.2.
            prompt_tokens=0,
            cost_usd=Decimal("0"),
            latency_ms=elapsed_ms(started),
        )

    def _pad(self, row: np.ndarray) -> list[float]:
        values = [float(v) for v in row]
        if len(values) < self._dimensions:
            values.extend([0.0] * (self._dimensions - len(values)))
        return values

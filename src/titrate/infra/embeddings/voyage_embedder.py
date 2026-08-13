"""Voyage AI adapter — used when a ``VOYAGE_API_KEY`` is configured.

Voyage is Anthropic's recommended embeddings partner. It is reached over plain
HTTP rather than through a vendor SDK: one POST does not justify another
dependency, and keeping it here means the default install stays provider-free.
"""

from __future__ import annotations

import time
from decimal import Decimal
from typing import Any

import httpx

from titrate.infra.embeddings.base import (
    EmbeddingError,
    EmbeddingResult,
    elapsed_ms,
    embedding_call,
)

__all__ = ["DEFAULT_MODEL_ID", "VOYAGE_ENDPOINT", "VoyageEmbeddingClient"]

VOYAGE_ENDPOINT = "https://api.voyageai.com/v1/embeddings"
DEFAULT_MODEL_ID = "voyage-3"


class VoyageEmbeddingClient:
    """Hosted embeddings. Only reachable in ``live``/``record`` mode."""

    def __init__(
        self,
        *,
        api_key: str,
        model_id: str = DEFAULT_MODEL_ID,
        endpoint: str = VOYAGE_ENDPOINT,
        timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if not api_key:
            raise EmbeddingError("VoyageEmbeddingClient requires an API key")
        self._api_key = api_key
        self._model_id = model_id
        self._endpoint = endpoint
        self._timeout = timeout_seconds
        self._transport = transport

    @property
    def model_id(self) -> str:
        return self._model_id

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult:
        started = time.perf_counter()
        async with httpx.AsyncClient(timeout=self._timeout, transport=self._transport) as client:
            response = await client.post(
                self._endpoint,
                headers={"Authorization": f"Bearer {self._api_key}"},
                json={"model": self._model_id, "input": texts},
            )
        if response.status_code >= 400:
            raise EmbeddingError(
                f"voyage embeddings failed with HTTP {response.status_code}: {response.text[:200]}"
            )
        payload: dict[str, Any] = response.json()
        vectors = _extract_vectors(payload, expected=len(texts))
        usage = payload.get("usage") or {}
        return vectors, embedding_call(
            model_id=self._model_id,
            purpose=purpose,
            prompt_tokens=int(usage.get("total_tokens") or 0),
            # AGENT_CONTRACT §3's pricing table covers chat models only. Rather
            # than invent a rate, embedding spend is reported as zero and the
            # token count is recorded so it can be priced later if it matters.
            cost_usd=Decimal("0"),
            latency_ms=elapsed_ms(started),
        )


def _extract_vectors(payload: dict[str, Any], *, expected: int) -> list[list[float]]:
    rows = payload.get("data")
    if not isinstance(rows, list) or len(rows) != expected:
        raise EmbeddingError(
            f"voyage returned {len(rows) if isinstance(rows, list) else 'no'} embeddings "
            f"for {expected} input(s)"
        )
    ordered = sorted(rows, key=lambda row: int(row.get("index", 0)))
    return [[float(v) for v in row["embedding"]] for row in ordered]

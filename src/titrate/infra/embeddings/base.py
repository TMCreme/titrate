"""Integration seam I4-adjacent: the embedding client (AGENT_CONTRACT §4).

Anthropic has no embeddings API, so this is a separate, provider-agnostic seam
whose default costs nothing and needs no extra key. The default adapter is a
lexical char-n-gram TF-IDF vectoriser, not a semantic model — a deliberate
cost/complexity trade for a 200-product catalogue, and one the README states
plainly rather than implying semantic matching the system does not do.

Record and replay live here rather than in their own modules because the
embedding decorators are twenty lines each and share this file's protocol.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, cast, runtime_checkable

from titrate.infra.llm.base import ModelCall, Purpose, model_call_from_dict, model_call_to_dict
from titrate.infra.llm.errors import ReplayMissError
from titrate.infra.llm.hashing import request_hash

__all__ = [
    "EmbeddingClient",
    "EmbeddingError",
    "EmbeddingResult",
    "RecordingEmbeddingClient",
    "ReplayEmbeddingClient",
    "WarmableEmbeddingClient",
    "embedding_call",
    "embedding_fixture_path",
    "embedding_request_hash",
    "elapsed_ms",
]

EmbeddingResult = tuple[list[list[float]], ModelCall]


class EmbeddingError(RuntimeError):
    """An embedding client could not serve a request."""


@runtime_checkable
class EmbeddingClient(Protocol):
    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult: ...


@runtime_checkable
class WarmableEmbeddingClient(Protocol):
    """Adapters that must see a corpus before they can transform anything."""

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult: ...

    async def warm_up(self, *, corpus: Sequence[str]) -> None: ...


def elapsed_ms(started: float) -> int:
    """Duration since a ``time.perf_counter()`` mark, in milliseconds."""
    return int((time.perf_counter() - started) * 1000)


def embedding_call(
    *,
    model_id: str,
    purpose: str,
    prompt_tokens: int,
    cost_usd: Any,
    latency_ms: int,
) -> ModelCall:
    """Build the :class:`ModelCall` the seam's return type requires.

    ``ModelCall.purpose`` is typed as the seven chat purposes; embedding purposes
    ("catalogue_warmup", "query", ...) are outside that literal but the contract
    fixes both the field's type and this method's ``purpose: str``. The cast is
    the seam of that contradiction, kept in one place rather than at call sites.
    """
    return ModelCall(
        prompt_tokens=prompt_tokens,
        completion_tokens=0,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        model_id=model_id,
        purpose=cast("Purpose", purpose),
    )


def embedding_request_hash(*, model_id: str, texts: Sequence[str]) -> str:
    """Hash an embedding request. Order matters — the vectors come back ordered."""
    return request_hash("embed", "", "\n".join(texts), None, "n/a", model_id)


def embedding_fixture_path(fixtures_dir: Path, purpose: str, digest: str) -> Path:
    return Path(fixtures_dir) / purpose / f"{digest}.json"


class RecordingEmbeddingClient:
    """Delegates, then writes the vectors to a fixture. First recording wins."""

    def __init__(
        self,
        inner: EmbeddingClient,
        *,
        model_id: str,
        fixtures_dir: Path,
    ) -> None:
        self._inner = inner
        self._model_id = model_id
        self._fixtures_dir = Path(fixtures_dir)

    async def warm_up(self, *, corpus: Sequence[str]) -> None:
        if isinstance(self._inner, WarmableEmbeddingClient):
            await self._inner.warm_up(corpus=corpus)

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult:
        vectors, call = await self._inner.embed(texts=texts, purpose=purpose)
        digest = embedding_request_hash(model_id=self._model_id, texts=texts)
        path = embedding_fixture_path(self._fixtures_dir, purpose, digest)
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            document = {
                "hash": digest,
                "request": {"model_id": self._model_id, "purpose": purpose, "texts": list(texts)},
                "response": {"vectors": vectors, "call": model_call_to_dict(call)},
            }
            try:
                with path.open("x", encoding="utf-8") as handle:
                    json.dump(document, handle, ensure_ascii=False, sort_keys=True)
                    handle.write("\n")
            except FileExistsError:
                pass
        return vectors, call


class ReplayEmbeddingClient:
    """Serves recorded vectors. Never calls a provider, never fits a vectoriser."""

    def __init__(self, *, model_id: str, fixtures_dir: Path) -> None:
        self._model_id = model_id
        self._fixtures_dir = Path(fixtures_dir)

    async def warm_up(self, *, corpus: Sequence[str]) -> None:
        """No-op: a replayed vector space was already fitted when it was recorded."""

    async def embed(self, *, texts: list[str], purpose: str) -> EmbeddingResult:
        digest = embedding_request_hash(model_id=self._model_id, texts=texts)
        path = embedding_fixture_path(self._fixtures_dir, purpose, digest)
        if not path.is_file():
            raise ReplayMissError(
                request_hash=digest,
                purpose=purpose,
                user="\n".join(texts),
                fixture_path=str(path),
            )
        document = json.loads(path.read_text(encoding="utf-8"))
        vectors = [[float(v) for v in row] for row in document["response"]["vectors"]]
        return vectors, model_call_from_dict(document["response"]["call"])

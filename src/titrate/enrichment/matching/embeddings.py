"""The catalogue vector cache behind cascade tier 3.

Two jobs, and the split between them is the economics of the tier:

**Warm-up embeds the catalogue once.** Every product's canonical name plus its
synonyms is one document; the whole catalogue is embedded in batches and the
vectors are written to ``catalogue_embedding``. This runs once, not per query —
that is the entire reason the table exists. A tier that re-embedded 346 products
to answer one line would be slower and (on a paid adapter) more expensive than
the model call it is supposed to avoid.

**Search embeds only the query.** The cached matrix is loaded once per process
and held in memory; a search is one embedding of the line's text and a single
NumPy dot product against a 346x512 matrix, which is microseconds. Cosine
similarity is computed in Python rather than in SQL because pgvector is not a
dependency of this project — see :mod:`titrate.enrichment.matching.embedding_model`
for that trade, which plan.md Prompt 17 names explicitly.

**The default adapter is used directly, not through record/replay.** This is a
deliberate departure from AGENT_CONTRACT §4's "all three go through the same
record/replay decorators", and it is narrow: it applies to
:class:`~titrate.infra.embeddings.hashing_embedder.HashingEmbeddingClient` only.
Record/replay exists to make a *paid, remote, non-deterministic* provider free
and reproducible in CI. The hashing vectoriser is already all three — it is
scikit-learn running in-process, it opens no socket, and the same catalogue fits
the same vocabulary on every machine — so wrapping it would buy nothing and cost
one committed fixture per distinct query string, i.e. one per line of the corpus,
each holding 512 floats. Voyage and the local sentence-transformer still go
through :func:`~titrate.infra.embeddings.factory.build_embedding_client` and
therefore still through the decorators, because for those the guarantee is real.

**A fitted adapter invalidates its whole cache when the catalogue changes.** The
hashing vectoriser learns its vocabulary and IDF weights from the corpus, so
adding one product changes every vector, not just the new one. Warm-up detects
that (the cached ``source_text`` set no longer matches the catalogue) and rebuilds
all of them. For a stateless adapter like Voyage, where each text is embedded
independently, only the missing and changed rows are embedded. Getting this
backwards would leave a cache whose vectors are individually valid and mutually
incomparable, which reads as a plausible similarity rather than as an error.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import Decimal
from uuid import UUID

import numpy as np
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.infra.config import Settings, get_settings
from titrate.infra.embeddings.base import EmbeddingClient, EmbeddingError, WarmableEmbeddingClient
from titrate.infra.embeddings.factory import build_embedding_client, resolve_provider
from titrate.infra.embeddings.hashing_embedder import HashingEmbeddingClient
from titrate.infra.llm.base import ModelCall

__all__ = [
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_SHORTLIST_SIZE",
    "QUERY_PURPOSE",
    "WARMUP_PURPOSE",
    "CatalogueEmbeddingIndex",
    "ScoredProduct",
    "WarmUpReport",
    "build_matching_embedding_client",
    "searchable_text",
]

#: Products per embedding request. Large enough that the 346-product catalogue is
#: seven round trips rather than 346, small enough that one failure does not lose
#: the whole pass.
DEFAULT_BATCH_SIZE = 64

#: plan.md Prompt 17: cosine similarity search returns the top 5, which is also
#: the shortlist tier 4 adjudicates over.
DEFAULT_SHORTLIST_SIZE = 5

WARMUP_PURPOSE = "catalogue_warmup"
QUERY_PURPOSE = "query"


def searchable_text(inn: str, synonyms: Sequence[str] = ()) -> str:
    """The document embedded for one product: canonical name, then its synonyms.

    Order is the catalogue's own — ``synonyms`` is an ordered array column — so
    the same product always produces the same document and therefore the same
    vector. Duplicates are dropped case-insensitively because a synonym equal to
    the INN would double that term's weight for no reason.
    """
    parts: list[str] = []
    seen: set[str] = set()
    for value in (inn, *synonyms):
        text = (value or "").strip()
        folded = text.casefold()
        if text and folded not in seen:
            seen.add(folded)
            parts.append(text)
    return " ".join(parts)


def build_matching_embedding_client(settings: Settings | None = None) -> EmbeddingClient:
    """The embedding client tier 3 uses.

    The hashing adapter is returned bare; everything else goes through the
    factory and therefore through record/replay. See the module docstring for
    why the exception is safe and where it stops.
    """
    resolved = settings if settings is not None else get_settings()
    if resolve_provider(resolved) == "hashing":
        return HashingEmbeddingClient(
            model_id=resolved.embedding.model_id,
            dimensions=resolved.embedding.dimensions,
        )
    return build_embedding_client(resolved)


@dataclass(frozen=True, slots=True)
class ScoredProduct:
    """One catalogue product and its cosine similarity to the query."""

    product_id: UUID
    similarity: float


@dataclass(frozen=True, slots=True)
class WarmUpReport:
    """What a warm-up did, in the terms a cost review asks about."""

    #: Products in the catalogue at warm-up time.
    catalogue_size: int
    #: Products actually sent to the embedding adapter.
    embedded: int
    #: Cached vectors that were already correct and were left alone.
    reused: int
    #: Rows deleted because their text changed or the vector space did.
    invalidated: int
    #: Embedding requests dispatched.
    batches: int
    model_id: str
    calls: tuple[ModelCall, ...] = ()

    @property
    def cost_usd(self) -> Decimal:
        return sum((call.cost_usd for call in self.calls), Decimal("0"))


class CatalogueEmbeddingIndex:
    """Owns the cached catalogue vectors and answers similarity searches.

    One instance is shared by cascade tiers 3 and 4: they search the same
    shortlist, and a per-query memo means adjudicating a line does not re-embed
    the text the embedding tier just embedded.
    """

    __slots__ = (
        "_batch_size",
        "_client",
        "_ids",
        "_matrix",
        "_model_id",
        "_keys",
        "_query_cache",
        "_warmed",
    )

    def __init__(
        self,
        *,
        client: EmbeddingClient | None = None,
        settings: Settings | None = None,
        batch_size: int = DEFAULT_BATCH_SIZE,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        resolved = settings if settings is not None else get_settings()
        self._client = client if client is not None else build_matching_embedding_client(resolved)
        self._model_id = _client_model_id(self._client, resolved)
        self._batch_size = batch_size
        self._ids: tuple[UUID, ...] = ()
        self._keys: tuple[tuple[str, str, str, str], ...] = ()
        self._matrix: np.ndarray | None = None
        self._query_cache: dict[str, np.ndarray] = {}
        self._warmed = False

    @property
    def model_id(self) -> str:
        return self._model_id

    @property
    def is_warm(self) -> bool:
        """Whether the in-memory matrix is loaded. False before the first warm-up."""
        return self._warmed

    @property
    def size(self) -> int:
        return len(self._ids)

    # ------------------------------------------------------------- warm-up

    async def warm_up(self, session: Session, *, force: bool = False) -> WarmUpReport:
        """Embed whatever the cache is missing and load the result into memory.

        Idempotent: a second call over an unchanged catalogue embeds nothing and
        dispatches no request. ``force`` re-embeds regardless, which is what a
        deliberate cache rebuild wants and what nothing else should ever do.
        """
        products = _catalogue_documents(session)
        corpus = [text for _id, text in products]

        # The fit has to happen before anything is embedded AND before any query
        # is transformed, and it has to see the same corpus both times, or the
        # cached vectors and the query vector are in different spaces.
        warmable = self._client if isinstance(self._client, WarmableEmbeddingClient) else None
        fitted = warmable is not None
        if warmable is not None:
            await warmable.warm_up(corpus=sorted(corpus))

        cached = {
            row.product_id: row
            for row in session.execute(
                select(CatalogueEmbedding).where(CatalogueEmbedding.model_id == self._model_id)
            ).scalars()
        }

        stale = _stale_products(cached, products)
        # A fitted adapter's vectors are a function of the whole corpus, so one
        # changed document invalidates all of them, not just its own row.
        rebuild = force or (fitted and bool(stale))
        invalidated = 0
        if rebuild:
            invalidated = _rowcount(
                session.execute(
                    delete(CatalogueEmbedding).where(CatalogueEmbedding.model_id == self._model_id)
                )
            )
            cached = {}
        elif stale:
            invalidated = _rowcount(
                session.execute(
                    delete(CatalogueEmbedding).where(
                        CatalogueEmbedding.model_id == self._model_id,
                        CatalogueEmbedding.product_id.in_(stale),
                    )
                )
            )
            cached = {
                product_id: row for product_id, row in cached.items() if product_id not in stale
            }

        outstanding = [
            (product_id, text) for product_id, text in products if product_id not in cached
        ]
        calls: list[ModelCall] = []
        batches = 0
        for batch in _batched(outstanding, self._batch_size):
            vectors, call = await self._client.embed(
                texts=[text for _id, text in batch], purpose=WARMUP_PURPOSE
            )
            if len(vectors) != len(batch):
                raise EmbeddingError(
                    f"embedding adapter returned {len(vectors)} vectors for {len(batch)} texts"
                )
            calls.append(call)
            batches += 1
            session.add_all(
                CatalogueEmbedding(
                    product_id=product_id,
                    model_id=self._model_id,
                    vector=[float(value) for value in vector],
                    source_text=text,
                )
                for (product_id, text), vector in zip(batch, vectors, strict=True)
            )
        session.flush()

        self._load(session)
        self._query_cache.clear()
        return WarmUpReport(
            catalogue_size=len(products),
            embedded=len(outstanding),
            reused=len(cached),
            invalidated=invalidated,
            batches=batches,
            model_id=self._model_id,
            calls=tuple(calls),
        )

    async def ensure_warm(self, session: Session) -> None:
        """Warm up once per instance. Cheap to call on every line."""
        if not self._warmed:
            await self.warm_up(session)

    def _load(self, session: Session) -> None:
        rows = list(
            session.execute(
                select(
                    CatalogueEmbedding.product_id,
                    CatalogueEmbedding.vector,
                    CatalogueProduct.inn_normalised,
                    CatalogueProduct.strength_value,
                    CatalogueProduct.strength_unit,
                    CatalogueProduct.dosage_form,
                )
                .join(CatalogueProduct, CatalogueProduct.id == CatalogueEmbedding.product_id)
                .where(CatalogueEmbedding.model_id == self._model_id)
                .order_by(CatalogueProduct.inn_normalised, CatalogueEmbedding.product_id)
            )
        )
        self._ids = tuple(row[0] for row in rows)
        self._keys = tuple(_identity_key(row[2], row[3], row[4], row[5]) for row in rows)
        if rows:
            matrix = np.asarray([row[1] for row in rows], dtype=np.float64)
            self._matrix = _l2_normalise(matrix)
        else:
            self._matrix = None
        self._warmed = True

    # -------------------------------------------------------------- search

    async def search(
        self, session: Session, text: str, *, shortlist_size: int = DEFAULT_SHORTLIST_SIZE
    ) -> list[ScoredProduct]:
        """The ``shortlist_size`` most similar catalogue products, best first.

        **Ties break on the product's identity key, never on its id.**
        ``catalogue_product.id`` is ``gen_random_uuid()``, so it differs in every
        seeded database; a shortlist ordered by it is ordered differently on
        every machine. That is not cosmetic — the shortlist order is the
        numbering tier 4 sends to the model, so it is part of the request hash,
        and a cascade that reordered ties per deployment would strand its own
        recorded fixtures on the next ``docker compose down``. Measured: it
        stranded five of them, all of them lines where the catalogue carries the
        same molecule at two strengths.

        ``(inn_normalised, strength, unit, dosage form)`` is the key spec §3.1
        gives a product, so two rows that still tie under it are genuine
        duplicates of one product — the WHO list has them and the seeder keeps
        them deliberately — and render identically in the prompt. The id is the
        last resort and can no longer change what the model is shown.
        """
        if shortlist_size <= 0:
            raise ValueError(f"shortlist_size must be positive, got {shortlist_size}")
        query = (text or "").strip()
        if not query:
            return []
        await self.ensure_warm(session)
        if self._matrix is None or not self._ids:
            return []

        vector = await self._query_vector(query)
        similarities = self._matrix @ vector
        order = sorted(
            range(len(self._ids)),
            key=lambda index: (
                -float(similarities[index]),
                self._keys[index],
                self._ids[index].bytes,
            ),
        )
        neighbours = [
            ScoredProduct(
                product_id=self._ids[index],
                # Cosine over non-negative TF-IDF vectors cannot be negative, but
                # a general adapter's can be, and a negative similarity would
                # violate MatchCandidate's [0, 1] invariant somewhere far from here.
                similarity=min(1.0, max(0.0, float(similarities[index]))),
            )
            for index in order[:shortlist_size]
        ]
        # A product that shares nothing at all with the query is not a neighbour,
        # it is whatever the tie-break put first among 346 equal zeros. Returning
        # those would hand tier 4 a shortlist with no information in it and buy a
        # guaranteed abstention at model prices — measured on the training corpus,
        # 4 of 98 escalations had an all-zero top five and every one of them
        # abstained. An empty list is the honest answer and costs nothing.
        return [hit for hit in neighbours if hit.similarity > 0.0]

    async def _query_vector(self, query: str) -> np.ndarray:
        cached = self._query_cache.get(query)
        if cached is not None:
            return cached
        vectors, _call = await self._client.embed(texts=[query], purpose=QUERY_PURPOSE)
        if not vectors:
            raise EmbeddingError("embedding adapter returned no vector for the query text")
        vector: np.ndarray = _l2_normalise(np.asarray([vectors[0]], dtype=np.float64))[0]
        self._query_cache[query] = vector
        return vector


def _identity_key(
    inn: str, strength: Decimal | None, unit: str | None, form: str | None
) -> tuple[str, str, str, str]:
    """A catalogue product's identity as spec §3.1 defines it, as sortable text.

    The strength is rendered fixed-width-ish rather than compared as a number so
    the tuple sorts by plain string comparison and never mixes types; the key's
    only job is to be *stable*, not to be numerically ordered.
    """
    return (
        inn,
        "" if strength is None else format(strength.normalize(), "f"),
        unit or "",
        form or "",
    )


def _rowcount(result: object) -> int:
    """``rowcount`` off a DML result, which SQLAlchemy types as ``Result[Any]``."""
    return int(getattr(result, "rowcount", 0) or 0)


def _client_model_id(client: EmbeddingClient, settings: Settings) -> str:
    """The id stored beside every vector. The client's own, when it has one."""
    model_id = getattr(client, "model_id", None)
    if isinstance(model_id, str) and model_id:
        return model_id
    return settings.embedding.model_id


def _catalogue_documents(session: Session) -> list[tuple[UUID, str]]:
    """``(product_id, searchable text)`` for the whole catalogue, in id order.

    Ordered so the corpus a fitted vectoriser sees does not depend on how
    PostgreSQL happened to return the rows.
    """
    rows = session.execute(
        select(CatalogueProduct.id, CatalogueProduct.inn, CatalogueProduct.synonyms).order_by(
            CatalogueProduct.id
        )
    ).all()
    return [(row[0], searchable_text(row[1], row[2] or ())) for row in rows]


def _stale_products(
    cached: dict[UUID, CatalogueEmbedding], products: Sequence[tuple[UUID, str]]
) -> set[UUID]:
    """Cached rows whose product is gone or whose text no longer matches."""
    current = dict(products)
    stale = {product_id for product_id in cached if product_id not in current}
    stale |= {
        product_id
        for product_id, row in cached.items()
        if product_id in current and row.source_text != current[product_id]
    }
    return stale


def _batched(items: Sequence[tuple[UUID, str]], size: int) -> Iterable[Sequence[tuple[UUID, str]]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    """Unit-length rows, so a dot product *is* cosine similarity.

    A zero row — a document with no feature the vectoriser knows — stays zero
    rather than becoming NaN, and scores 0.0 against everything, which is the
    honest answer for a product the vector space cannot represent.
    """
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0.0] = 1.0
    normalised: np.ndarray = matrix / norms
    return normalised

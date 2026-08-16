"""The ``catalogue_embedding`` table — one cached vector per catalogue product.

The table lives here rather than in :mod:`titrate.domain.models` because it is
not domain data. Nothing in the domain has an opinion about vectors: the
catalogue is the product list, and this is a *derived cache* belonging to cascade
tier 3, invalidated and rebuilt whenever the embedding adapter changes. Layer 3
may import layer 1, so the declarative base is reachable from here, and putting
the table beside the tier that owns it means deleting the tier deletes its cache
rather than leaving an orphan table in the domain.

Three decisions, each of which would be a bug if made the other way:

**``model_id`` sits on every row.** AGENT_CONTRACT §4 requires it. Two adapters
produce vectors in two unrelated spaces, and cosine similarity between them is a
number rather than an error — it looks exactly like a weak match. Reads are
therefore always filtered by ``model_id``, so switching adapters *misses the
cache* instead of silently mixing spaces.

**Vectors are ``double precision[]``, not pgvector.** pgvector is an extension
this project does not require, and plan.md Prompt 17 names the trade explicitly:
at 346 products the whole cache is roughly 1.4 MB and one cosine pass in NumPy
over the loaded matrix takes under a millisecond, so an ANN index buys nothing
and would cost an extension in every deployment and every CI container. This is
the acceptable-at-this-size branch of that decision, and it is written down here
rather than only in the wave report because the next person to look will be
looking at a bigger catalogue.

**One row per (product, model).** The unique constraint is what makes warm-up
idempotent: a second warm-up inserts nothing rather than doubling the cache, and
a search that found two vectors for one product would weigh it twice.
"""

from __future__ import annotations

from datetime import datetime
from uuid import UUID

from sqlalchemy import DOUBLE_PRECISION, DateTime, ForeignKey, Index, Text, UniqueConstraint, Uuid
from sqlalchemy import func as sql_func
from sqlalchemy import text as sql_text
from sqlalchemy.dialects.postgresql import ARRAY
from sqlalchemy.orm import Mapped, mapped_column

from titrate.infra.db import Base

__all__ = ["CatalogueEmbedding"]

_UUID_PK = sql_text("gen_random_uuid()")


class CatalogueEmbedding(Base):
    """A cached embedding of one catalogue product's searchable text."""

    __tablename__ = "catalogue_embedding"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    product_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("catalogue_product.id", ondelete="CASCADE"), nullable=False
    )
    #: The embedding adapter that produced ``vector``. Never null: a vector whose
    #: space is unknown is not usable, only deletable.
    model_id: Mapped[str] = mapped_column(Text, nullable=False)
    vector: Mapped[list[float]] = mapped_column(ARRAY(DOUBLE_PRECISION), nullable=False)
    #: The text that was embedded — canonical name plus synonyms. Stored so a
    #: stale cache is diagnosable without re-deriving what went into it, and so a
    #: warm-up can tell "this product changed" from "this product is missing".
    source_text: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=sql_func.now()
    )

    __table_args__ = (
        UniqueConstraint(
            "product_id", "model_id", name="uq_catalogue_embedding_product_id_model_id"
        ),
        Index("ix_catalogue_embedding_model_id", "model_id"),
    )

    def __repr__(self) -> str:
        return f"<CatalogueEmbedding {self.product_id} {self.model_id!r} dim={len(self.vector)}>"

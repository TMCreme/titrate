"""Cascade tier 4 — one model call, over a shortlist of five, with an abstention.

This is the only tier that costs money, and every decision in this module is
about making sure it is earned and that what it buys is a *judgement* rather than
a guess.

**It sees five candidates and nothing else.** The model is not asked to recall a
catalogue, or to reason about a molecule; it is asked which of five named
products, if any, is the thing the supplier printed. That is the question a
lexical vectoriser cannot answer — "Panadol" is paracetamol and no amount of
character overlap says so — and it is small enough to answer from the shortlist
alone.

**Abstention is a first-class answer, not an error path.** ``choice`` is
``int | None`` and the system prompt says plainly that returning null is the
correct answer when none of the five is genuinely the same product. Spec §8.1 has
a ``PRODUCT_NOT_IN_CATALOGUE`` rule and the corpus plants that anomaly
deliberately; a tier that always picked its best guess would convert every one of
those into a wrong match at confidence 0.60, and the risk rule that exists to
catch them would never fire. An unmatched line is a fact the system acts on. A
plausible wrong one is not detectable at all.

**The schema is two required fields.** WAVE_3_REPORT §3 records the cost of
getting this wrong: a structured-output schema whose fields are all
optional-with-defaults emits no ``required`` entry, and ``claude-opus-5`` answers
``400 invalid_request_error: Schema is too complex`` before generating a token —
which fails *every* call of a paid pass identically. Both fields here are
required-and-nullable, and there are only two of them.

**An out-of-range choice is an abstention, not a crash.** The model is
constrained to an integer, not to the range; a 6 against a shortlist of 5 means
it did not answer the question, and the honest reading of an answer that does not
name a candidate is that no candidate was named.
"""

from __future__ import annotations

from collections.abc import Sequence
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.schemas import ExtractedLine
from titrate.enrichment.matching.embedding_tier import query_text
from titrate.enrichment.matching.embeddings import DEFAULT_SHORTLIST_SIZE, CatalogueEmbeddingIndex
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.llm.base import LLMClient, ModelCall

__all__ = [
    "ADJUDICATION_SIMILARITY",
    "ADJUDICATION_SYSTEM_PROMPT",
    "AdjudicationTier",
    "Adjudication",
    "build_adjudication_prompt",
]

#: Seam I4 and spec §7.1: a match a model asserted scores a fixed 0.60. Fixed
#: because there is nothing to measure — the model did not return a distance, and
#: inventing one from its own confidence is exactly what spec §7 forbids.
ADJUDICATION_SIMILARITY = 0.60


class Adjudication(BaseModel):
    """The model's answer: one candidate, or none."""

    model_config = ConfigDict(extra="forbid")

    choice: int | None = Field(
        description=(
            "The number of the candidate that is the same product as the quoted item, "
            "or null if none of them is."
        )
    )
    reason: str = Field(
        description=(
            "One short sentence naming what decided it: the words in the quoted text and "
            "the candidate they identify, or what rules every candidate out."
        )
    )


ADJUDICATION_SYSTEM_PROMPT = """\
You identify pharmaceutical products. A buyer has received a supplier quotation \
line, and a search has narrowed a product catalogue down to a few candidates. \
Say which candidate, if any, is the same product as the quoted item.

The quoted text may be a brand name (Panadol is paracetamol), an abbreviation, a \
misspelling, or the product written with its strength and dosage form attached. \
Any of those can still be the same product as a candidate.

Two products are the same only if they are the same active ingredient at the \
same strength in the same dosage form. A different strength is a different \
product. A different dosage form is a different product. A single molecule is \
not the same product as a combination that contains it.

If none of the candidates is genuinely the same product, return null. Returning \
null is a correct and expected answer, not a failure: quotations routinely name \
products this catalogue does not carry, and the buyer's system handles an \
unmatched line by asking a human. A wrong match is not handled at all, because \
it looks exactly like a right one. Do not pick the closest candidate when none \
of them matches."""


def build_adjudication_prompt(line: ExtractedLine, products: Sequence[CatalogueProduct]) -> str:
    """The user turn: what the supplier wrote, then the numbered shortlist.

    Pure and stable — no clock, no ordering that depends on how rows came back —
    because the request is hashed to address its recorded fixture.
    """
    quoted = [f"Quoted product text: {line.product_text or '(none stated)'}"]
    if line.inn:
        quoted.append(f"Quoted INN: {line.inn}")
    if line.strength_value is not None or line.strength_unit:
        strength = f"{line.strength_value or ''}{line.strength_unit or ''}".strip()
        quoted.append(f"Quoted strength: {strength}")
    if line.dosage_form is not None:
        quoted.append(f"Quoted dosage form: {line.dosage_form.value}")
    if line.pack_size is not None:
        quoted.append(f"Quoted pack size: {line.pack_size}")

    candidates = [
        f"{index}. {_describe(product)}" for index, product in enumerate(products, start=1)
    ]
    return "\n".join(
        [
            *quoted,
            "",
            "Catalogue candidates:",
            *candidates,
            "",
            f"Which candidate is the same product? Answer with a number from 1 to "
            f"{len(products)}, or null if none of them is.",
        ]
    )


def _describe(product: CatalogueProduct) -> str:
    """One catalogue product, as the model sees it.

    Synonyms are included and capped: they are how a brand name is recognised at
    all, and the cap keeps a product with a long synonym list from crowding the
    other four out of the prompt.
    """
    strength = ""
    if product.strength_value is not None:
        rendered = format(product.strength_value.normalize(), "f")
        strength = f" {rendered}{product.strength_unit or ''}"
    form = f" {product.dosage_form}" if product.dosage_form else ""
    synonyms = ", ".join(product.synonyms[:6]) if product.synonyms else ""
    tail = f" (also known as: {synonyms})" if synonyms else ""
    return f"{product.inn}{strength}{form}{tail}"


class AdjudicationTier:
    """Tier 4. One structured call over the embedding tier's top five."""

    tier = MatchTier.LLM

    __slots__ = ("_calls", "_index", "_llm", "_shortlist_size")

    def __init__(
        self,
        llm: LLMClient,
        index: CatalogueEmbeddingIndex,
        *,
        shortlist_size: int = DEFAULT_SHORTLIST_SIZE,
    ) -> None:
        if shortlist_size <= 0:
            raise ValueError(f"shortlist_size must be positive, got {shortlist_size}")
        self._llm = llm
        self._index = index
        self._shortlist_size = shortlist_size
        self._calls: list[ModelCall] = []

    @property
    def calls(self) -> tuple[ModelCall, ...]:
        """Every model call this tier has made, in order."""
        return tuple(self._calls)

    def drain_calls(self) -> tuple[ModelCall, ...]:
        """The calls made since the last drain, and reset.

        The cascade drains after each line so a trace can attribute cost to the
        line that caused it. An aggregate cannot answer "which line cost a model
        call", which is the only question worth asking about this tier.
        """
        drained = tuple(self._calls)
        self._calls.clear()
        return drained

    async def acandidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        """The same shortlist tier 3 searched, rebuilt from the memoised query.

        No second embedding is dispatched: the index caches the query vector, so
        this is a dot product against a matrix already in memory. The tier scores
        its candidates at the embedding similarity because that is the number the
        shortlist was built from; the *result* it returns scores a fixed 0.60,
        which is the model's assertion and a different quantity entirely.
        """
        text = query_text(line)
        if not text:
            return []
        scored = await self._index.search(session, text, shortlist_size=self._shortlist_size)
        return [
            MatchCandidate(
                product_id=hit.product_id, similarity=hit.similarity, tier=MatchTier.EMBEDDING
            )
            for hit in scored
        ]

    async def aselect(
        self,
        session: Session,
        line: ExtractedLine,
        candidates: Sequence[MatchCandidate],
    ) -> MatchResult | None:
        """Ask the model to pick one of ``candidates``, or ``None`` if it abstains.

        Makes no call at all on an empty shortlist: there is nothing to choose
        between, and paying to be told so is the one thing this tier must never do.
        """
        if not candidates:
            return None
        products = _load_products(session, [candidate.product_id for candidate in candidates])
        if not products:
            return None

        result = await self._llm.structured(
            system=ADJUDICATION_SYSTEM_PROMPT,
            user=build_adjudication_prompt(line, products),
            schema=Adjudication,
            purpose="adjudication",
        )
        self._calls.append(result.call)
        answer = result.value
        choice = answer.choice if isinstance(answer, Adjudication) else None
        if choice is None or not 1 <= choice <= len(products):
            return None
        return MatchResult(
            product_id=products[choice - 1].id,
            tier=MatchTier.LLM,
            similarity=ADJUDICATION_SIMILARITY,
            candidates_considered=len(candidates),
        )


def _load_products(session: Session, ids: Sequence[UUID]) -> list[CatalogueProduct]:
    """The shortlisted products, in the shortlist's order.

    The order is the model's numbering, so it is restored explicitly rather than
    left to whatever order the ``IN`` clause returns — an answer of "3" against a
    reordered list is a wrong match that nothing downstream could detect.
    """
    if not ids:
        return []
    rows = {
        product.id: product
        for product in session.execute(
            select(CatalogueProduct).where(CatalogueProduct.id.in_(list(ids)))
        ).scalars()
    }
    return [rows[product_id] for product_id in ids if product_id in rows]

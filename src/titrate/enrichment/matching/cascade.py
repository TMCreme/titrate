"""The matching cascade (spec §7.2): cheap deterministic tiers first, first hit wins.

``MatchingCascade`` runs its tiers in order and returns the first result a tier
produces. Nothing further is consulted after a hit — that is the entire economics
of the design, and it is a property of this loop rather than of each tier's good
behaviour: tier 4 costs a model call, and a tier-1 hit must never pay for one.
``tests/test_cascade_economics.py`` asserts the consequence over the training
corpus, which is where the claim is either true or is a story.

All four tiers exist now (plan.md Prompts 16 and 17), so
:data:`IMPLEMENTED_TIERS` names all four and :data:`PENDING_TIERS` is empty. The
two constants are kept rather than deleted: they were the mechanism by which the
absent tiers stayed *absent* instead of being stubbed to ``MatchTier.NONE``, and
a stub would have been indistinguishable, at every call site and in every event
payload, from a real cascade that genuinely found nothing.

**Sync and async tiers, and why both.** Tiers 1 and 2 are database queries and
are synchronous. Tier 3 embeds a query and tier 4 calls a model; both are
asynchronous. Rather than make the cheap tiers pretend to be coroutines — they
are not, and a synchronous caller of a purely deterministic matcher is a
reasonable thing to be — the cascade accepts either kind and exposes two entry
points:

* :meth:`MatchingCascade.match` — synchronous, and **raises** if the tier list
  holds an asynchronous tier. It does not skip it. Silently omitting tier 4 from
  a sync caller would be the same failure the stub-tier discussion above is
  about: the expensive tiers suppressed, and the metric that would show it
  reading zero and looking healthy.
* :meth:`MatchingCascade.match_traced` / :meth:`MatchingCascade.amatch` —
  asynchronous, runs every tier, and is what the pipeline uses.

**The default cascade is the two tiers that need no collaborator.**
``MatchingCascade()`` with no arguments builds exact and fuzzy, because tiers 3
and 4 need an embedding index bound to a database and an LLM client, and a
no-argument constructor that conjured a model client would make a model call
reachable from a default. :func:`build_cascade` assembles all four explicitly,
which is the only way to get one.

**Every line produces a trace.** :class:`MatchTrace` records which tiers were
attempted, how many candidates each weighed, whether it resolved, how long it
took and what it cost. plan.md Prompt 17 asks for a trace event per line; there
is no ``telemetry/events.py`` yet (seam I8 lands later), so the trace is handed
to an injected sink rather than written to a table, and the sink the eval scorer
passes is what produces ``eval/baselines/matching.json``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any, Protocol, cast, runtime_checkable

from sqlalchemy.orm import Session

from titrate.domain.schemas import ExtractedLine
from titrate.enrichment.matching.embeddings import DEFAULT_SHORTLIST_SIZE, CatalogueEmbeddingIndex
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import FuzzyMatcher
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier
from titrate.infra.config import Settings
from titrate.infra.llm.base import LLMClient, ModelCall

__all__ = [
    "IMPLEMENTED_TIERS",
    "PENDING_TIERS",
    "AsyncMatchStrategy",
    "CallReporting",
    "MatchStrategy",
    "MatchTrace",
    "MatchingCascade",
    "TierAttempt",
    "TraceSink",
    "build_cascade",
]

# Every tier spec §7.2 describes now exists, in cascade order.
IMPLEMENTED_TIERS: tuple[MatchTier, ...] = (
    MatchTier.EXACT,
    MatchTier.FUZZY,
    MatchTier.EMBEDDING,
    MatchTier.LLM,
)

# Nothing is pending. Kept as an empty tuple rather than deleted so that the
# invariant the pair encodes — a tier is either implemented or named as absent,
# never stubbed — survives the next tier somebody wants to add.
PENDING_TIERS: tuple[MatchTier, ...] = ()


@runtime_checkable
class MatchStrategy(Protocol):
    """One synchronous tier of the cascade.

    Split into ``candidates`` and ``select`` rather than a single ``match`` so the
    cascade can report how many products were weighed even when none was chosen.
    "Eleven candidates, none good enough" and "nothing to look at" are different
    diagnoses of an unmatched line, and ``candidates_considered`` is where the
    difference is recorded.
    """

    tier: MatchTier

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]: ...

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None: ...


@runtime_checkable
class AsyncMatchStrategy(Protocol):
    """One asynchronous tier — one that embeds, or calls a model.

    ``aselect`` takes the session and the line as well as the candidates, which
    the synchronous form does not need: tier 4 has to describe the quoted item to
    a model, and a tier that could only see scores could not do that.
    """

    tier: MatchTier

    async def acandidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]: ...

    async def aselect(
        self, session: Session, line: ExtractedLine, candidates: Sequence[MatchCandidate]
    ) -> MatchResult | None: ...


@runtime_checkable
class CallReporting(Protocol):
    """A tier that spends money and can say how much, per line."""

    def drain_calls(self) -> tuple[ModelCall, ...]: ...


@dataclass(frozen=True, slots=True)
class TierAttempt:
    """One tier's turn at one line."""

    tier: MatchTier
    candidates_considered: int
    resolved: bool
    similarity: float | None
    latency_ms: int
    calls: tuple[ModelCall, ...] = ()

    @property
    def cost_usd(self) -> Decimal:
        return sum((call.cost_usd for call in self.calls), Decimal("0"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "tier": self.tier.value,
            "candidates_considered": self.candidates_considered,
            "resolved": self.resolved,
            "similarity": self.similarity,
            "latency_ms": self.latency_ms,
            "calls": [
                {
                    "purpose": call.purpose,
                    "model_id": call.model_id,
                    "cost_usd": str(call.cost_usd),
                    "latency_ms": call.latency_ms,
                }
                for call in self.calls
            ],
        }


@dataclass(frozen=True, slots=True)
class MatchTrace:
    """What matching one line did — plan.md Prompt 17's per-line trace event.

    ``attempts`` is every tier that ran, in order, so "resolved at FUZZY" and
    "resolved at FUZZY after EXACT weighed nine products" are distinguishable, and
    so a tier that is never reached is visibly never reached rather than absent
    for an unknown reason.
    """

    result: MatchResult
    attempts: tuple[TierAttempt, ...]
    latency_ms: int
    line_no: int | None = None
    product_text: str | None = None

    @property
    def tiers_attempted(self) -> tuple[MatchTier, ...]:
        return tuple(attempt.tier for attempt in self.attempts)

    @property
    def resolved_by(self) -> MatchTier:
        """The tier that produced the result — ``NONE`` when every tier declined."""
        return self.result.tier

    @property
    def calls(self) -> tuple[ModelCall, ...]:
        return tuple(call for attempt in self.attempts for call in attempt.calls)

    @property
    def cost_usd(self) -> Decimal:
        return sum((call.cost_usd for call in self.calls), Decimal("0"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "product_text": self.product_text,
            "tier": self.result.tier.value,
            "product_id": None if self.result.product_id is None else str(self.result.product_id),
            "similarity": self.result.similarity,
            "candidates_considered": self.result.candidates_considered,
            "latency_ms": self.latency_ms,
            "attempts": [attempt.to_dict() for attempt in self.attempts],
        }


#: Where a trace goes. A plain callable, so the eval scorer appends to a list and
#: the pipeline will write an event, without either of them being the other's
#: dependency.
TraceSink = Callable[[MatchTrace], None]


@dataclass
class _Run:
    """Mutable bookkeeping for one line, kept out of the loop body."""

    attempts: list[TierAttempt] = field(default_factory=list)
    considered: int = 0


class MatchingCascade:
    """Runs the tiers in order and returns the first hit."""

    __slots__ = ("_tiers", "_trace")

    def __init__(
        self,
        *,
        tiers: Sequence[MatchStrategy | AsyncMatchStrategy] | None = None,
        settings: Settings | None = None,
        trace: TraceSink | None = None,
    ) -> None:
        self._tiers: tuple[MatchStrategy | AsyncMatchStrategy, ...] = (
            tuple(tiers) if tiers is not None else _default_tiers(settings)
        )
        self._trace = trace

    @property
    def tiers(self) -> tuple[MatchStrategy | AsyncMatchStrategy, ...]:
        return self._tiers

    @property
    def is_async(self) -> bool:
        """Whether any tier needs awaiting — i.e. whether :meth:`match` can be used."""
        return any(_is_async(tier) for tier in self._tiers)

    def match(self, session: Session, line: ExtractedLine) -> MatchResult:
        """Match one quote line synchronously.

        Always returns a ``MatchResult``: tier ``NONE`` with a null product when
        every tier declined, carrying the total number of candidates the whole
        cascade weighed.

        Raises ``TypeError`` if the cascade holds an asynchronous tier. Running
        the cheap tiers and quietly dropping the expensive ones would report a
        cascade that resolved nothing where in truth it was never asked.
        """
        if self.is_async:
            pending = [tier.tier.value for tier in self._tiers if _is_async(tier)]
            raise TypeError(
                f"this cascade holds asynchronous tier(s) {pending} and cannot be run "
                "synchronously; await cascade.amatch(session, line) instead. Skipping them "
                "would report an unmatched line that no expensive tier ever saw."
            )
        run = _Run()
        started = time.perf_counter()
        for tier in self._tiers:
            sync_tier = cast("MatchStrategy", tier)
            tier_started = time.perf_counter()
            candidates = sync_tier.candidates(session, line)
            result = sync_tier.select(candidates)
            self._record(run, sync_tier.tier, candidates, result, tier_started, ())
            if result is not None:
                return self._finish(result, run, line, started)
        return self._finish(MatchResult.unmatched(run.considered), run, line, started)

    async def amatch(self, session: Session, line: ExtractedLine) -> MatchResult:
        """Match one quote line, awaiting the tiers that need it."""
        result, _trace = await self.match_traced(session, line)
        return result

    async def match_traced(
        self, session: Session, line: ExtractedLine
    ) -> tuple[MatchResult, MatchTrace]:
        """Match one line and hand back its trace as well as its result.

        The trace is emitted to the sink *and* returned, so a caller that wants
        the numbers does not have to install a sink to get them.
        """
        run = _Run()
        started = time.perf_counter()
        for tier in self._tiers:
            tier_started = time.perf_counter()
            candidates: Sequence[MatchCandidate]
            result: MatchResult | None
            if _is_async(tier):
                async_tier = cast("AsyncMatchStrategy", tier)
                candidates = await async_tier.acandidates(session, line)
                result = await async_tier.aselect(session, line, candidates)
            else:
                sync_tier = cast("MatchStrategy", tier)
                candidates = sync_tier.candidates(session, line)
                result = sync_tier.select(candidates)
            calls = tier.drain_calls() if isinstance(tier, CallReporting) else ()
            self._record(run, tier.tier, candidates, result, tier_started, calls)
            if result is not None:
                return self._emit(result, run, line, started)
        return self._emit(MatchResult.unmatched(run.considered), run, line, started)

    # ------------------------------------------------------------- internals

    def _record(
        self,
        run: _Run,
        tier: MatchTier,
        candidates: Sequence[MatchCandidate],
        result: MatchResult | None,
        started: float,
        calls: tuple[ModelCall, ...],
    ) -> None:
        run.considered += len(candidates)
        run.attempts.append(
            TierAttempt(
                tier=tier,
                candidates_considered=len(candidates),
                resolved=result is not None,
                similarity=None if result is None else result.similarity,
                latency_ms=_elapsed_ms(started),
                calls=calls,
            )
        )

    def _build_trace(
        self, result: MatchResult, run: _Run, line: ExtractedLine, started: float
    ) -> MatchTrace:
        return MatchTrace(
            result=result,
            attempts=tuple(run.attempts),
            latency_ms=_elapsed_ms(started),
            line_no=line.line_no,
            product_text=line.product_text,
        )

    def _finish(
        self, result: MatchResult, run: _Run, line: ExtractedLine, started: float
    ) -> MatchResult:
        if self._trace is not None:
            self._trace(self._build_trace(result, run, line, started))
        return result

    def _emit(
        self, result: MatchResult, run: _Run, line: ExtractedLine, started: float
    ) -> tuple[MatchResult, MatchTrace]:
        trace = self._build_trace(result, run, line, started)
        if self._trace is not None:
            self._trace(trace)
        return result, trace


def _is_async(tier: MatchStrategy | AsyncMatchStrategy) -> bool:
    """Structural, not nominal: a tier is asynchronous if it has ``acandidates``.

    ``isinstance`` against the runtime-checkable protocol would also accept a
    synchronous tier that happened to define the name, which is precisely the
    ambiguity ``match`` must not resolve by guessing.
    """
    return callable(getattr(tier, "acandidates", None))


def _elapsed_ms(started: float) -> int:
    return int((time.perf_counter() - started) * 1000)


def _default_tiers(settings: Settings | None) -> tuple[MatchStrategy | AsyncMatchStrategy, ...]:
    """The tiers a no-argument cascade runs: the two that need no collaborator."""
    return (ExactMatcher(), FuzzyMatcher(settings=settings))


def build_cascade(
    *,
    llm: LLMClient,
    index: CatalogueEmbeddingIndex,
    settings: Settings | None = None,
    trace: TraceSink | None = None,
    shortlist_size: int | None = None,
) -> MatchingCascade:
    """The full four-tier cascade.

    ``index`` is a
    :class:`~titrate.enrichment.matching.embeddings.CatalogueEmbeddingIndex`, and
    the *same* instance is given to tiers 3 and 4 on purpose: tier 4's shortlist
    is tier 3's search, and the index memoises the query vector, so escalating a
    line to the model embeds nothing a second time.

    Imported inside the function because :mod:`titrate.enrichment.matching.embedding_tier`
    and :mod:`titrate.enrichment.matching.adjudication` both import the protocol
    definitions above; the alternative is a third module holding two dataclasses.
    """
    from titrate.enrichment.matching.adjudication import AdjudicationTier
    from titrate.enrichment.matching.embedding_tier import EmbeddingTier

    size = DEFAULT_SHORTLIST_SIZE if shortlist_size is None else shortlist_size
    return MatchingCascade(
        tiers=(
            ExactMatcher(),
            FuzzyMatcher(settings=settings),
            EmbeddingTier(index, settings=settings, shortlist_size=size),
            AdjudicationTier(llm, index, shortlist_size=size),
        ),
        trace=trace,
    )

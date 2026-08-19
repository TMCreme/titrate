"""The composition root — plan.md Prompt 31. A path on disk in, a decided quote out.

Everything below this module was built against a docstring. This is where the
pieces meet, and it is deliberately the *only* place that knows the whole
sequence: ingest, extract, repair, match, score, assess risk, start the run,
decide. Nothing else in ``src/`` may call all six, because a second caller is a
second opinion about the order and the order is the contract.

Four joins WAVE_5_REPORT §7.1 listed as missing are closed here, and each one is
a wire rather than a mechanism — every mechanism already existed and had no
caller:

**1. The confidence scorer (§7.1 seam 1).** ``enrichment/pipeline.py`` is layer 3
and ``decision/confidence.py`` is layer 4, so the pipeline takes a
:class:`~titrate.enrichment.pipeline.LineScorer` as a parameter and someone has
to pass one. Until now nobody did, so ``quote_line.confidence`` was NULL on every
row in the project — and a NULL is not confident, so **every quotation in an
end-to-end run would have escalated ``LOW_CONFIDENCE``**. :func:`confidence_scorer`
is that eight-line adapter, and it lives at layer 5 where importing both layers
is legal.

**2. EXTRACTED -> ASSESSED (previously unowned).** ``ingest_and_extract`` leaves a
quotation at ``EXTRACTED``; spec §3.4 draws exactly one edge out of it, to
``ASSESSED``; and every executor branch transitions from ``ASSESSED`` or later.
Nothing walked that edge. :func:`assess_quote` does, and it walks it *after*
writing the risk findings, because ``ASSESSED`` means "the risk rules have run
over this", not "time passed".

**3. Risk evaluation at intake (§7.1, implied by seam 2).**
``decision.risk.engine.evaluate`` and ``persist`` existed with no production
caller: the only thing evaluating risk was ``AgentExecutor._reevaluate_risk``,
which runs *after a reply*. A quotation that never got a reply therefore had no
risk findings at all and ``RISK_BLOCKING`` was unreachable on round 1.

**4. The drafter into the executor (§7.2).** ``AgentExecutor`` takes ``drafter``
with no default on purpose — spec §4.5's boundary is the model, the prompt and
the guard together, and an executor that built its own would make "which model
wrote to this supplier" unanswerable at the call site. :func:`build_executor` is
the call site, and it is *here* rather than in the executor for exactly that
reason.

**What this module does not do.** It runs **one** round. Driving the loop to a
terminal state is the scheduler's job and the demo driver's
(:func:`build_scheduler`), because a quotation's second round happens at a
virtual instant this function has no business choosing.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping
from pathlib import Path
from typing import cast
from uuid import UUID

from sqlalchemy.orm import Session

from titrate.decision.confidence import (
    ConsensusOutcome,
    Provenance,
    field_confidence,
    line_confidence,
    match_confidence,
)
from titrate.decision.risk.context import build_context
from titrate.decision.risk.engine import evaluate
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.rules import RiskThresholds
from titrate.decision.risk.types import RiskReport
from titrate.domain.enums import QuoteStatus
from titrate.domain.models import Quote
from titrate.domain.repositories import QuoteRepository
from titrate.enrichment.extraction.consensus import ConsensusService
from titrate.enrichment.matching.cascade import MatchingCascade, build_cascade
from titrate.enrichment.matching.embeddings import CatalogueEmbeddingIndex
from titrate.enrichment.matching.types import MatchResult
from titrate.enrichment.pipeline import LineScore, LineScorer, ingest_and_extract
from titrate.infra.clock import Clock, VirtualClock
from titrate.infra.config import Settings
from titrate.infra.llm.base import LLMClient
from titrate.infra.llm.factory import build_llm_client
from titrate.orchestration.demo_driver import DEFAULT_MAX_ITERATIONS, DemoDriver
from titrate.orchestration.drafting import ChaseDrafter
from titrate.orchestration.executor import AgentExecutor, Drafter, RoundOutcome
from titrate.orchestration.scheduler import ChaseSource, Scheduler, SimulatedSupplier
from titrate.simulation.recording import ConversationSource
from titrate.simulation.simulator import SupplierSimulator

__all__ = [
    "ASSESSED_REASON",
    "ProcessedQuote",
    "assess_quote",
    "build_demo_driver",
    "build_executor",
    "build_matching_cascade",
    "build_scheduler",
    "confidence_scorer",
    "process_quote",
]

#: The transition reason ``EXTRACTED -> ASSESSED`` carries. Spelled here and
#: nowhere else, so a query for "quotes the risk rules have run over" has one
#: string to match.
ASSESSED_REASON = "risk_evaluated"


class ProcessedQuote:
    """One quotation, taken from a file to a decided first round.

    A plain object rather than a frozen dataclass because ``quote`` is a live
    ORM row whose status the caller is expected to re-read after the driver has
    run; freezing the container would suggest the contents are frozen too.
    """

    __slots__ = ("quote", "report", "round")

    def __init__(self, quote: Quote, report: RiskReport, round_: RoundOutcome) -> None:
        self.quote = quote
        self.report = report
        self.round = round_

    @property
    def quote_id(self) -> UUID:
        return self.quote.id


# ------------------------------------------------------------------ the adapters


def confidence_scorer(settings: Settings) -> LineScorer:
    """The adapter the pipeline has been asking for since Wave 4.

    Eight lines, and they are the whole of the coupling between layers 3 and 4:
    everything else about the scoring rule stays inside
    ``decision/confidence.py``, where it is unit-tested against no database at
    all. ``required_fields`` comes from settings rather than from the pure
    module's mirror of it, so the shipped YAML is what decides which fields make
    a line actionable (spec §3.5).
    """
    required = frozenset(settings.confidence.required_fields)

    def score(
        *,
        match: MatchResult,
        provenance: Mapping[str, str],
        consensus: Mapping[str, str],
    ) -> LineScore:
        return line_confidence(
            match_confidence(match),
            {name: field_confidence(cast(Provenance, label)) for name, label in provenance.items()},
            {name: ConsensusOutcome(value) for name, value in consensus.items()},
            required_fields=required,
        )

    return score


def build_executor(
    *,
    clock: Clock,
    settings: Settings,
    llm: LLMClient | None = None,
    quotes: QuoteRepository | None = None,
    drafter: Drafter | None = None,
) -> AgentExecutor:
    """An executor that can actually chase — spec §4.5's boundary, assembled once.

    The drafter is constructed *here*, at the composition root, and handed in.
    ``AgentExecutor`` deliberately has no default for it: an executor that
    conjured its own ``ChaseDrafter`` would make "which model wrote to this
    supplier" a question with no answer at the call site, and spec §4.5's
    autonomy boundary is the model, the prompt and the guard together.

    ``drafter`` overrides that, and the override is *here* rather than a switch
    inside the executor for the same reason: an evaluation that counts how many
    chases a corpus produces needs a free stand-in, and the choice of who writes
    to a supplier must be visible in one line at the composition root instead of
    being a flag anyone downstream can set.
    """
    if drafter is None:
        client = llm if llm is not None else build_llm_client(settings)
        drafter = ChaseDrafter(client)
    return AgentExecutor(clock=clock, settings=settings, quotes=quotes, drafter=drafter)


async def build_matching_cascade(
    session: Session,
    *,
    settings: Settings,
    llm: LLMClient,
    index: CatalogueEmbeddingIndex | None = None,
) -> MatchingCascade:
    """All four tiers, warmed — and the wire without which two thirds of the corpus blocks.

    ``MatchingCascade()`` with no arguments is tiers 1 and 2 only, the two that
    need no collaborator, and that is what ``enrichment/pipeline.py`` defaults to
    (WAVE_4_REPORT §8). It is the right default for a module that must not be
    able to spend money by accident, and it is the **wrong** thing for an
    end-to-end run: measured over the 90 training quotes, a two-tier cascade
    leaves 99 lines unmatched, ``PRODUCT_NOT_IN_CATALOGUE`` blocks **59 of 90
    quotations**, and the outcome distribution is a measurement of the cascade
    rather than of the agent.

    With tiers 3 and 4 that falls to 6 quotations. The escalation is free on
    replay: ``fixtures/llm/adjudication/`` holds exactly the calls a train-split
    pass makes (WAVE_5_REPORT §7.3), so this costs $0.00 against the committed
    fixtures and roughly $0.60 against a live key — which is why the caller
    hands in the client and can therefore hand in a replay-only one.
    """
    resolved = index if index is not None else CatalogueEmbeddingIndex(settings=settings)
    if not resolved.is_warm:
        await resolved.warm_up(session)
    return build_cascade(llm=llm, index=resolved, settings=settings)


def build_scheduler(
    *,
    clock: Clock,
    settings: Settings,
    executor: AgentExecutor,
    supplier: ConversationSource | None = None,
    chases: ChaseSource | None = None,
    batch_limit: int | None = None,
) -> Scheduler:
    """The sweep, wired to a simulated supplier — WAVE_5_REPORT §7.1 seams 4 and 6.

    ``chases``, ``ingest`` and ``history`` default to the executor: it satisfies
    ``ChaseSource`` (the chase prose lives on ``approval_task``, which is the
    only place we wrote it down), ``ReplyIngestor`` (``ingest_reply`` is spec
    §4.6's merge), and ``thread_for`` reconstructs the correspondence the
    ``contradictory`` persona needs in order to revise a price it can only know
    about from its own earlier turn.

    ``chases`` is a parameter and not a hardcoded ``executor`` because
    ``dispatch.ApprovedChaseSource`` is the *other* implementation and it is the
    one that makes spec §4.5's approval step load-bearing: it returns ``None``
    for a draft nobody approved, so the simulated supplier is never asked.
    ``scripts/demo.py`` builds a ``Scheduler`` by hand today for want of this
    parameter. The default is unchanged, deliberately — swapping it invalidates
    ``fixtures/conversations/``, which is a re-recording decision with a price
    on it (WAVE_7_REPORT §5.3).

    ``supplier`` defaults to ``SupplierSimulator(llm=None)`` — the free path.
    The persona's *structure* is seeded RNG (seam I7) and only the wording comes
    from a model, so a run against the free path takes exactly the same
    decisions as one against Haiku and costs nothing to reproduce. See
    ``scripts/run_corpus.py`` for why the seven recorded conversations cannot be
    replayed here.
    """
    source = supplier if supplier is not None else SupplierSimulator()
    return Scheduler(
        clock=clock,
        settings=settings,
        rounds=executor,
        gateway=SimulatedSupplier(
            source,
            chases=chases if chases is not None else executor,
            ingest=executor,
            history=executor.thread_for,
        ),
        batch_limit=batch_limit,
    )


def build_demo_driver(
    scheduler: Scheduler,
    *,
    clock: VirtualClock,
    quote_ids: Collection[UUID] | None = None,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> DemoDriver:
    """:class:`DemoDriver`, scoped to the quotations this run owns.

    ``quote_ids`` is passed through rather than defaulted away: a corpus run
    shares a database with whatever else is in it, and an unscoped driver's
    stopping condition belongs to somebody else's rows.
    """
    return DemoDriver(scheduler, clock=clock, quote_ids=quote_ids, max_iterations=max_iterations)


# ------------------------------------------------------------------- the sequence


def assess_quote(
    session: Session,
    quote_id: UUID,
    *,
    clock: Clock,
    settings: Settings,
    quotes: QuoteRepository | None = None,
) -> RiskReport:
    """Run spec §8's rules over a freshly extracted quotation and move it to ``ASSESSED``.

    The edge nobody owned. ``ingest_and_extract`` leaves the quotation at
    ``EXTRACTED``; ``ALLOWED_TRANSITIONS[EXTRACTED]`` is the single element
    ``{ASSESSED}``; and every executor branch starts from ``ASSESSED`` or later
    (``_ACCEPT_PATH`` has no ``EXTRACTED`` key, ``AWAITING_SUPPLIER`` and
    ``IN_REVIEW`` are not reachable from it). Without this the very first round
    of the very first quotation raises ``InvalidTransition``.

    The findings are written **before** the transition, in the same flush, for
    the reason the whole system writes evidence before status: ``ASSESSED`` is a
    claim that the rules have run, and a status that can exist without its
    evidence is a status that means nothing.

    A quotation already at ``IN_REVIEW`` — extraction failed twice — is still
    evaluated and is **not** moved. It is with a human, and spec §3.4's
    ``IN_REVIEW -> ASSESSED`` edge belongs to the reviewer's correction (§9.3),
    not to us.
    """
    repository = quotes if quotes is not None else QuoteRepository(clock)
    at = clock.now()
    context = build_context(
        session,
        quote_id=quote_id,
        as_of=at,
        # The configured thresholds, not the pure layer's defaults, and for the
        # same reason the executor passes them on re-evaluation: a deployment
        # that raised min_shelf_life_months must not have intake obey it and
        # every later evaluation ignore it.
        thresholds=RiskThresholds.from_settings(settings.risk),
    )
    report = evaluate(context)
    persist_risk(report, session, quote_id=quote_id, evaluated_at_virtual=at)
    session.flush()

    quote = session.get(Quote, quote_id)
    if quote is not None and quote.status is QuoteStatus.EXTRACTED:
        repository.transition(
            session,
            quote_id,
            QuoteStatus.ASSESSED,
            reason=ASSESSED_REASON,
            payload={
                "findings": len(report),
                "blocking": len(report.blocking()),
                "advisory": len(report.advisory()),
                "rule_codes": sorted({finding.rule_code for finding in report}),
                "evaluated_at_virtual": at.isoformat(),
            },
        )
    return report


async def process_quote(
    session: Session,
    path: str | Path,
    *,
    clock: Clock,
    settings: Settings,
    executor: AgentExecutor,
    llm: LLMClient | None = None,
    cascade: MatchingCascade | None = None,
    consensus: ConsensusService | None = None,
    quotes: QuoteRepository | None = None,
) -> ProcessedQuote:
    """plan.md Prompt 31 item 1, in the order the prompt names.

    ingest -> extract -> validate/repair -> match -> score confidence ->
    evaluate risk -> start the agent run -> execute the first round.

    ``executor`` is required rather than built here: a caller that processes
    ninety quotations must not construct ninety drafters, and — more
    importantly — which drafter wrote to a supplier has to be decided once, by
    the caller, and be the same for every quotation in a measured run.

    Commits are the executor's (spec §4.4 step 3 requires the decision to be
    durable before its execution). Everything before the round is left for the
    caller to commit, which the executor's first commit does.
    """
    quote = await ingest_and_extract(
        path,
        session,
        clock=clock,
        settings=settings,
        llm=llm,
        quotes=quotes,
        cascade=cascade,
        consensus=consensus,
        scorer=confidence_scorer(settings),
    )
    report = assess_quote(session, quote.id, clock=clock, settings=settings, quotes=quotes)
    # start_run happens inside run_round: it starts the run before it builds the
    # state, so round 1 is measured against the same deadline every later round
    # is. Doing it here as well would start it against a different instant.
    outcome = executor.run_round(session, quote.id)
    return ProcessedQuote(quote, report, outcome)

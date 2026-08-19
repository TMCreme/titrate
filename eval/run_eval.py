#!/usr/bin/env python3
"""The evaluation harness — spec §10.4, plan.md Prompt 38.

    python -m eval.run_eval                       # train split + every golden set
    python -m eval.run_eval --golden-only         # no database, no pipeline run
    python -m eval.run_eval --check               # same, but say so in the exit code
    python -m eval.run_eval --commit              # rewrite the baseline, after asking

One run does four things: replays every golden set, replays the whole pipeline
over a named split, computes all ten of spec §10.2's metrics **through
``telemetry.metrics.compute_dashboard``** rather than recomputing them, and
prints the delta against ``eval/baselines/eval.json`` with an exit code attached.

------------------------------------------------------------------------------
It cannot bill. That is structural, not careful.
------------------------------------------------------------------------------

plan.md item 4 asks the run to "assert zero live model calls occur and fail
loudly if any are attempted". Four independent mechanisms, each of which would
have to fail for a cent to be spent, and every one of them is *reported* at the
end of the run rather than trusted silently:

1. **``LLM__MODE`` is forced to ``replay`` in the environment before settings are
   loaded**, and the resolved mode is asserted afterwards. ``build_llm_client``
   returns :class:`~titrate.infra.llm.replay.ReplayLLMClient` before it looks at
   the provider or the key, and that class has no client to dispatch to.
2. **The provider SDK must never be imported.** ``factory._build_live`` imports
   ``anthropic`` lazily, so "the adapter module was not imported during this
   run" is a genuine proof that no request object was ever constructed. The run
   records ``sys.modules`` before and after and fails on a new provider import.
3. **A network guard is installed for the duration of the run.**
   :class:`NetworkGuard` patches ``socket`` so that a connection to anything but
   the configured database endpoint raises :class:`LiveCallAttempted`. It is not
   a mock of the model client — it sits under every library in the process, so a
   call through an HTTP client nobody thought about is caught too.
4. **The lifetime ledger must not move.** ``fixtures/llm/.ledger.json`` is read
   before and after; replay never writes to it, so any movement means something
   dispatched. This is the check that would catch a future client that found a
   way around the other three.

The drafter is the free stand-in for the same reason (``scripts/run_corpus.py``
proved it outcome-identical to ``claude-sonnet-5`` over all 90 train
quotations): a drafting fixture miss in replay mode is an *error*, and a harness
that errors on a corpus it is supposed to measure is a harness nobody runs.

------------------------------------------------------------------------------
``--split holdout``
------------------------------------------------------------------------------

Accepted, and it does not extract anything. The holdout has never been through a
model, so in replay mode every one of its 30 quotations misses its extraction
fixture and is skipped with a message naming the command that would record them.
The sequence, which is the whole point of the split, is:

    1. ``LLM__MODE=record python scripts/record_extraction.py --split holdout``
       — the one paid step, ~$1.89 at the measured $0.063/quote.
    2. ``python -m eval.run_eval --split holdout`` — free, replays what step 1
       recorded, and reports the only honest measurement this project gets.

Step 2 may be run as often as you like; step 1 exactly once. Nothing in this
file can perform step 1.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import socket
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from types import ModuleType, TracebackType
from typing import Any, Final, TextIO

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:  # run straight from a checkout
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from sqlalchemy import select  # noqa: E402
from sqlalchemy.engine import make_url  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from eval.append_golden import (  # noqa: E402
    CorrectionGolden,
    load_correction_cases,
    score_correction_cases,
)
from eval.delta import (  # noqa: E402
    Comparison,
    MetricValue,
    Tolerance,
    baseline_values,
    compare,
    failures,
    render_table,
)
from eval.golden import (  # noqa: E402
    ConversationCase,
    ExtractionCase,
    MatchingCase,
    PolicyCase,
    load_conversation_cases,
    load_extraction_cases,
    load_matching_cases,
    load_policy_cases,
)
from eval.score_extraction import (  # noqa: E402
    HoldoutCommitRefusedError,
    ManifestTruthQuote,
    ensure_committable,
)
from eval.score_matching import (  # noqa: E402
    build_scoring_cascade,
    build_truth_index,
    ensure_catalogue,
)
from eval.scoring.extraction import CorpusScore, score_extraction  # noqa: E402
from titrate.decision.agent_types import Accept, Action, Chase, Escalate  # noqa: E402
from titrate.decision.policy import select_action  # noqa: E402
from titrate.domain.enums import PersonaName  # noqa: E402
from titrate.domain.events_model import QuoteEvent  # noqa: E402
from titrate.domain.schemas import ExtractedLine  # noqa: E402
from titrate.enrichment.extraction.service import ExtractionService  # noqa: E402
from titrate.enrichment.ingestion.service import ingest  # noqa: E402
from titrate.enrichment.matching.embeddings import CatalogueEmbeddingIndex  # noqa: E402
from titrate.enrichment.matching.types import MatchTier  # noqa: E402
from titrate.infra.clock import VirtualClock  # noqa: E402
from titrate.infra.config import Settings, load_settings  # noqa: E402
from titrate.infra.llm.budget import BudgetLedger  # noqa: E402
from titrate.infra.llm.errors import ReplayMissError  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402
from titrate.simulation.recording import (  # noqa: E402
    SCRIPTED_START,
    Conversation,
    ConversationReplayer,
    run_scripted_conversation,
    without_model_call,
)
from titrate.simulation.simulator import SupplierSimulator  # noqa: E402
from titrate.telemetry.metrics import Dashboard, Rate, Window, compute_dashboard  # noqa: E402
from titrate.telemetry.trace import TracedEvent  # noqa: E402

CONFIG_FILE: Final = REPO_ROOT / "config" / "default.yaml"
DEFAULT_BASELINE: Final = REPO_ROOT / "eval" / "baselines" / "eval.json"
SPLITS: Final[tuple[str, ...]] = ("train", "holdout")

#: Metrics that wobble between machines and must never fail a build. Wall-clock
#: latency on a laptop with a cold page cache is not a property of the agent.
NEUTRAL_TOLERANCES: Final[Mapping[str, Decimal]] = {
    "metrics.p50_latency_ms": Decimal("1000"),
    "metrics.p95_latency_ms": Decimal("1000"),
}


# ============================================================ offline enforcement


class LiveCallAttempted(RuntimeError):  # noqa: N818 - it is a statement of fact, not an Error
    """Something tried to open a socket the evaluation run is not allowed to open."""


class NetworkGuard:
    """Blocks every outbound connection except the configured database endpoint.

    Patches ``socket.socket.connect``, ``connect_ex`` and
    ``socket.create_connection`` for the duration of a run. Deliberately placed
    under the whole process rather than around the LLM client: the thing worth
    proving is not "the client we know about did not dispatch" but "nothing in
    this process reached the network", and only the socket layer can say that.

    AF_UNIX is allowed through — a local PostgreSQL socket is not a provider —
    and so is the database's own host and port, resolved *before* the patch goes
    on so the resolution itself is not blocked.
    """

    def __init__(self, allowed: Iterable[tuple[str, int]] = ()) -> None:
        self._allowed = {(str(host), int(port)) for host, port in allowed}
        self.attempts: list[str] = []
        self._original: dict[str, Any] = {}

    @classmethod
    def for_database(cls, url: str) -> NetworkGuard:
        """Allow exactly the endpoint ``url`` names, and its resolved addresses."""
        parsed = make_url(url)
        port = int(parsed.port or 5432)
        allowed: set[tuple[str, int]] = {("127.0.0.1", port), ("::1", port), ("localhost", port)}
        host = parsed.host
        if host:
            allowed.add((host, port))
            try:
                for info in socket.getaddrinfo(host, port, proto=socket.IPPROTO_TCP):
                    address = info[4]
                    allowed.add((str(address[0]), int(address[1])))
            except OSError:  # pragma: no cover - unresolvable host, run will fail anyway
                pass
        return cls(allowed)

    def allows(self, address: Any) -> bool:  # noqa: ANN401 - socket addresses are untyped
        if not isinstance(address, tuple) or len(address) < 2:
            # AF_UNIX (a path) and anything exotic: not a provider call.
            return True
        return (str(address[0]), int(address[1])) in self._allowed

    def __enter__(self) -> NetworkGuard:
        guard = self

        original_connect = socket.socket.connect
        original_connect_ex = socket.socket.connect_ex
        original_create = socket.create_connection
        self._original = {
            "connect": original_connect,
            "connect_ex": original_connect_ex,
            "create_connection": original_create,
        }

        def connect(sock: socket.socket, address: Any) -> Any:  # noqa: ANN401
            guard._check(address)
            return original_connect(sock, address)

        def connect_ex(sock: socket.socket, address: Any) -> Any:  # noqa: ANN401
            guard._check(address)
            return original_connect_ex(sock, address)

        def create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            guard._check(address)
            return original_create(address, *args, **kwargs)

        socket.socket.connect = connect  # type: ignore[method-assign, assignment]
        socket.socket.connect_ex = connect_ex  # type: ignore[method-assign, assignment]
        socket.create_connection = create_connection
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        socket.socket.connect = self._original["connect"]  # type: ignore[method-assign]
        socket.socket.connect_ex = self._original["connect_ex"]  # type: ignore[method-assign]

        socket.create_connection = self._original["create_connection"]

    def _check(self, address: Any) -> None:  # noqa: ANN401
        if self.allows(address):
            return
        self.attempts.append(repr(address))
        raise LiveCallAttempted(
            f"the evaluation harness tried to open a connection to {address!r}. It runs "
            "offline by construction: every model call is served from fixtures/llm/ and the "
            "only endpoint it may reach is the database. Nothing was sent."
        )


@dataclass(frozen=True, slots=True)
class OfflineProof:
    """What the four mechanisms observed. Printed on every run, pass or fail."""

    llm_mode: str
    provider_modules_imported: tuple[str, ...]
    blocked_attempts: tuple[str, ...]
    ledger_before: Decimal
    ledger_after: Decimal

    @property
    def ledger_moved(self) -> Decimal:
        return self.ledger_after - self.ledger_before

    @property
    def clean(self) -> bool:
        return (
            self.llm_mode == "replay"
            and not self.provider_modules_imported
            and not self.blocked_attempts
            and self.ledger_moved == 0
        )

    def render(self) -> list[str]:
        mode_note = "" if self.llm_mode == "replay" else "   <- NOT REPLAY"
        imported = ", ".join(self.provider_modules_imported) or "no"
        return [
            "offline proof",
            f"  llm.mode                    {self.llm_mode}{mode_note}",
            f"  provider SDK imported       {imported}",
            f"  connections blocked         {len(self.blocked_attempts)}",
            f"  lifetime ledger             ${self.ledger_before:.6f} -> "
            f"${self.ledger_after:.6f} (moved ${self.ledger_moved:.6f})",
        ]


#: Modules whose import means a request object could have been built.
PROVIDER_MODULES: Final[tuple[str, ...]] = (
    "anthropic",
    "titrate.infra.llm.anthropic_adapter",
)


def newly_imported_provider_modules(before: frozenset[str]) -> tuple[str, ...]:
    return tuple(
        name
        for name in PROVIDER_MODULES
        if name in sys.modules and name not in before and sys.modules[name] is not None
    )


def force_replay_settings() -> Settings:
    """Force ``replay`` in the environment *and* in the loaded object, then check.

    Both, not either. The environment variable is what any settings object built
    elsewhere in the process — inside ``run_corpus``, inside a repository — will
    see; the explicit override is what this run holds. A run whose two halves
    disagreed about the mode would be exactly the hole this function exists to
    close.
    """
    os.environ["LLM__MODE"] = "replay"
    settings = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    if settings.llm.mode != "replay":
        raise LiveCallAttempted(
            f"llm.mode resolved to {settings.llm.mode!r} after being forced to 'replay'. "
            "Refusing to run: this harness must be incapable of dispatching."
        )
    return settings


# ================================================================== golden sets


@dataclass(frozen=True, slots=True)
class PolicyGolden:
    """Every exported matrix case, replayed outside pytest."""

    cases: int
    agreed: int
    disagreements: tuple[str, ...]

    @property
    def agreement(self) -> Decimal | None:
        if not self.cases:
            return None
        return (Decimal(self.agreed) / Decimal(self.cases)).quantize(Decimal("0.0001"))


def action_identity(action: Action) -> tuple[Any, ...]:
    """What the matrix actually asserts about an action.

    Kind, escalation reason and — for a chase — the fields it names.
    ``Escalate.detail`` is excluded: the findings it carries are evidence for the
    review UI, and pinning them in a golden set would turn a change in what the
    reviewer is shown into a policy regression.
    """
    match action:
        case Accept():
            return ("accept",)
        case Chase(fields=fields):
            named = tuple(sorted((line, tuple(sorted(names))) for line, names in fields.items()))
            return ("chase", named)
        case Escalate(reason=reason):
            return ("escalate", reason.value)
    return ("abandon", getattr(action, "reason", None))


def run_policy_golden(cases: Sequence[PolicyCase]) -> PolicyGolden:
    """Pure: no database, no fixtures, no clock. This is the whole point of I5."""
    agreed = 0
    disagreements: list[str] = []
    for case in cases:
        now = datetime.fromisoformat(case.now)
        produced = select_action(case.state, now)
        if action_identity(produced) == action_identity(case.expected):
            agreed += 1
        else:
            disagreements.append(
                f"{case.case_id} [{case.label}]: expected "
                f"{action_identity(case.expected)}, got {action_identity(produced)}"
            )
    return PolicyGolden(cases=len(cases), agreed=agreed, disagreements=tuple(disagreements))


@dataclass(frozen=True, slots=True)
class ExtractionGolden:
    """The golden extraction set, scored by the corpus scorer."""

    cases: int
    scored: int
    skipped: tuple[tuple[str, str], ...]
    totals: CorpusScore | None

    def value(self, name: str) -> Decimal | None:
        if self.totals is None:
            return None
        raw = getattr(self.totals, name, None)
        return None if raw is None else Decimal(str(raw))


async def run_extraction_golden(
    cases: Sequence[ExtractionCase], *, llm: Any, limit: int | None = None
) -> ExtractionGolden:
    """Re-ingest and re-extract every golden source, then score against its truth.

    Every model call is a replayed fixture, so this measures the *committed*
    extraction rather than a new one — which is what a regression harness wants:
    if the prompt, the schema mapping or the validation changes, the fixture
    still holds the same model output and the score moves for a reason inside
    this repository.
    """
    selected = list(cases if limit is None else cases[:limit])
    service = ExtractionService(llm)
    clock = VirtualClock(SCRIPTED_START)
    scores = []
    skipped: list[tuple[str, str]] = []

    for case in selected:
        source = case.absolute_source
        if not source.is_file():
            skipped.append((case.case_id, f"source missing at {source}"))
            continue
        try:
            outcome = await service.extract(ingest(source, clock=clock))
        except ReplayMissError as error:
            skipped.append((case.case_id, f"no extraction fixture ({error.request_hash})"))
            continue
        truth = ManifestTruthQuote.from_dict(case.truth_record())
        scores.append(score_extraction(outcome.document, truth, quote_id=case.quote_id))

    totals = CorpusScore.from_scores(tuple(scores)) if scores else None
    return ExtractionGolden(
        cases=len(selected), scored=len(scores), skipped=tuple(skipped), totals=totals
    )


@dataclass(frozen=True, slots=True)
class MatchingGolden:
    """Where each golden product text resolved, and whether it was right."""

    cases: int
    scored: int
    correct: int
    unresolvable: tuple[str, ...]
    unadjudicated: tuple[str, ...]
    by_tier: Mapping[str, int]
    misses: tuple[str, ...]

    @property
    def accuracy(self) -> Decimal | None:
        if not self.scored:
            return None
        return (Decimal(self.correct) / Decimal(self.scored)).quantize(Decimal("0.0001"))


async def run_matching_golden(
    session: Session,
    cases: Sequence[MatchingCase],
    *,
    settings: Settings,
    llm: Any,
    limit: int | None = None,
) -> MatchingGolden:
    """Run the whole four-tier cascade over each distinct golden product text.

    The full cascade including adjudication: tier 4 replays
    ``fixtures/llm/adjudication/`` and a miss raises rather than dispatching, so
    this is free and a fixture gap is visible instead of expensive.
    """
    selected = list(cases if limit is None else cases[:limit])
    ensure_catalogue(session, seed=True)
    index = CatalogueEmbeddingIndex(settings=settings)
    await index.warm_up(session)
    cascade = build_scoring_cascade(settings=settings, index=index, stop_after="llm", llm=llm)
    truth_index = build_truth_index(session)

    correct = 0
    scored = 0
    unresolvable: list[str] = []
    unadjudicated: list[str] = []
    misses: list[str] = []
    by_tier: dict[str, int] = {tier.value: 0 for tier in MatchTier}

    for case in selected:
        expected = truth_index.expected(case.catalogue_key)
        if not expected:
            # The catalogue this database holds has no product for the key the
            # generator wrote. That is a seeding problem, not a cascade result,
            # and scoring it either way would be a lie in one direction.
            unresolvable.append(case.case_id)
            continue
        # The extractor's own line, verbatim. Not the generator's ground truth:
        # feeding the cascade a normalised INN nobody wrote on the page would
        # hand the answer to the tier being measured, and the tier-4 fixtures
        # were recorded against these prompts and no others.
        line = ExtractedLine.model_validate(dict(case.line))
        try:
            result = await cascade.amatch(session, line)
        except ReplayMissError as error:
            unadjudicated.append(f"{case.case_id}: no adjudication fixture ({error.request_hash})")
            continue
        by_tier[result.tier.value] = by_tier.get(result.tier.value, 0) + 1
        scored += 1
        if result.product_id in expected:
            correct += 1
        else:
            misses.append(
                f"{case.case_id} {case.product_text!r} ({case.naming_style}) -> "
                f"{result.tier.value}, expected {case.catalogue_key}"
            )

    return MatchingGolden(
        cases=len(selected),
        scored=scored,
        correct=correct,
        unresolvable=tuple(unresolvable),
        unadjudicated=tuple(unadjudicated),
        by_tier=dict(sorted(by_tier.items())),
        misses=tuple(misses),
    )


@dataclass(frozen=True, slots=True)
class ConversationGolden:
    """Each frozen trace, reproduced from the simulator and from the replayer."""

    cases: int
    agreed: int
    divergences: tuple[str, ...]

    @property
    def agreement(self) -> Decimal | None:
        if not self.cases:
            return None
        return (Decimal(self.agreed) / Decimal(self.cases)).quantize(Decimal("0.0001"))


async def run_conversation_golden(
    cases: Sequence[ConversationCase], *, llm: Any, golden_root: Path | None = None
) -> ConversationGolden:
    """Re-run each persona against the LLM fixtures and diff the frozen trace.

    Two comparisons per case, and the first is the load-bearing one:

    * the **simulator**, driven by ``run_scripted_conversation`` over replayed
      ``simulation`` fixtures, must reproduce the recorded outcomes exactly — so
      a change to persona RNG, to ``FIELD_CUES`` or to the reply parser fails
      here rather than silently changing what seven personas do; and
    * the **replayer** reading the golden copy must serve the same thing, which
      is what the agent loop does in CI.
    """
    simulator = SupplierSimulator(llm)
    # Built from the index rather than from ``ConversationReplayer.from_dir``:
    # that classmethod globs ``*.json``, and this directory also holds the
    # ``cases.json`` index, which is not a conversation.
    frozen_by_case: dict[str, Conversation] = {}
    divergences: list[str] = []
    for case in cases:
        path = case.path(root=golden_root)
        if path.is_file():
            frozen_by_case[case.case_id] = Conversation.load(path)
        else:
            divergences.append(f"{case.case_id}: missing golden trace at {path}")
    replayer = ConversationReplayer(frozen_by_case.values())
    agreed = 0

    for case in cases:
        frozen = frozen_by_case.get(case.case_id)
        if frozen is None:
            continue
        recorded = tuple(without_model_call(turn.outcome) for turn in frozen.turns)
        persona = PersonaName(case.persona)

        clock = VirtualClock(SCRIPTED_START)
        try:
            fresh = await run_scripted_conversation(
                simulator, persona=persona, seed=case.seed, clock=clock
            )
        except ReplayMissError as error:
            divergences.append(f"{case.case_id}: no simulation fixture ({error.request_hash})")
            continue
        if tuple(without_model_call(outcome) for outcome in fresh) != recorded:
            divergences.append(f"{case.case_id}: the simulator no longer reproduces the trace")
            continue

        clock = VirtualClock(SCRIPTED_START)
        served = await run_scripted_conversation(
            replayer, persona=persona, seed=case.seed, clock=clock
        )
        if served != recorded:
            divergences.append(f"{case.case_id}: the replayer disagrees with the golden trace")
            continue
        agreed += 1

    return ConversationGolden(cases=len(cases), agreed=agreed, divergences=tuple(divergences))


# ============================================================== the pipeline run


def _load_run_corpus() -> ModuleType:
    """Import ``scripts/run_corpus.py`` by path.

    The end-to-end run belongs to that script — it is the thing Wave 6 measured
    the committed baseline with — and re-implementing the composition here would
    give the harness a second pipeline that could disagree with the one the
    project actually ships. ``scripts/`` is not a package, hence the path
    import; the alternative is a copy, and a copy is worse.
    """
    path = REPO_ROOT / "scripts" / "run_corpus.py"
    spec = importlib.util.spec_from_file_location("titrate_run_corpus", path)
    if spec is None or spec.loader is None:  # pragma: no cover - a missing script
        raise RuntimeError(f"cannot import the corpus runner at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault("titrate_run_corpus", module)
    spec.loader.exec_module(module)
    return module


@dataclass(slots=True)
class PipelineRun:
    """One split through the whole loop, plus the dashboard computed from its trace."""

    split: str
    processed: int
    quotes_in_split: int
    skipped: tuple[tuple[str, str], ...]
    outcomes: Mapping[str, int]
    escalation_reasons: Mapping[str, int]
    dashboard: Dashboard | None
    events: int
    wall_seconds: float = 0.0

    @property
    def ran(self) -> bool:
        return self.processed > 0


def read_events(session: Session) -> tuple[TracedEvent, ...]:
    """Every ``quote_event`` row of this transaction, in the trace's total order.

    Ordered by ``created_at_real`` then id, which is the order
    :meth:`TraceReader.events` establishes for one quotation — the metrics
    module groups by quotation itself, so reading the whole table once is both
    correct and one query instead of ninety.
    """
    rows = session.execute(select(QuoteEvent).order_by(QuoteEvent.created_at_real, QuoteEvent.id))
    return tuple(TracedEvent.of(row) for row in rows.scalars())


async def run_pipeline(
    session: Session,
    *,
    split: str,
    settings: Settings,
    limit: int | None,
    out: TextIO,
) -> PipelineRun:
    """Replay the whole split end to end and compute the §10.2 dashboard over it."""
    corpus = _load_run_corpus()
    client = corpus.build_client(settings, replay_only=True, max_spend=Decimal("0"))
    result = await corpus.run_corpus(
        session,
        split=split,
        limit=limit,
        offset=0,
        client=client,
        settings=settings,
        # The free stand-in. See the module docstring: a replay-only real drafter
        # errors on the first chase of any split whose drafts were never bought,
        # which includes the holdout.
        drafter="stand-in",
        out=out,
    )
    events = read_events(session)
    dashboard = (
        compute_dashboard(
            events,
            now=result.ended_virtual,
            window=Window.ALL,
            auto_accept_min=settings.confidence.auto_accept_min,
        )
        if events
        else None
    )
    return PipelineRun(
        split=split,
        processed=len(result.results),
        quotes_in_split=result.quotes_in_split,
        skipped=tuple(result.skipped),
        outcomes=result.outcomes(),
        escalation_reasons=result.escalation_reasons(),
        dashboard=dashboard,
        events=len(events),
        wall_seconds=result.wall_seconds,
    )


# ==================================================================== the metrics


def _rate_value(rate: Rate) -> Decimal | None:
    return rate.rate


def _basis(numerator: int, denominator: int, noun: str) -> str:
    return f"{numerator} of {denominator} {noun}"


def golden_metrics(
    policy: PolicyGolden,
    extraction: ExtractionGolden,
    matching: MatchingGolden | None,
    conversations: ConversationGolden,
    corrections: CorrectionGolden | None = None,
) -> list[MetricValue]:
    """The golden sets as numbers. These are the gate.

    Spec §10.4 names field extraction accuracy and the confidently-wrong rate as
    the two that fail a build. Extraction accuracy is measured *here*, against
    ground truth, because that is where ground truth lives — the trace-derived
    figure in the dashboard below is the production half of the same question
    and has no ground truth in an autonomous run.
    """
    metrics = [
        MetricValue(
            key="golden.policy.agreement",
            label="policy matrix agreement",
            value=policy.agreement,
            kind="percent",
            direction="higher_is_better",
            gate=True,
            basis=_basis(policy.agreed, policy.cases, "exported matrix cases replayed"),
        ),
        MetricValue(
            key="golden.extraction.f1",
            label="extraction f1 (golden)",
            value=extraction.value("f1"),
            kind="percent",
            direction="higher_is_better",
            gate=True,
            basis=_basis(extraction.scored, extraction.cases, "golden documents re-extracted"),
        ),
        MetricValue(
            key="golden.extraction.precision",
            label="extraction precision (golden)",
            value=extraction.value("precision"),
            kind="percent",
            direction="higher_is_better",
            gate=True,
        ),
        MetricValue(
            key="golden.extraction.recall",
            label="extraction recall (golden)",
            value=extraction.value("recall"),
            kind="percent",
            direction="higher_is_better",
            gate=True,
        ),
        MetricValue(
            key="golden.extraction.hallucination_rate",
            label="extraction hallucination rate",
            value=extraction.value("hallucination_rate"),
            kind="percent",
            direction="lower_is_better",
            gate=True,
            basis=(
                None
                if extraction.totals is None
                else f"{extraction.totals.hallucinated_values} invented of "
                f"{extraction.totals.truth_null_values} truth-null cells"
            )
            or "",
        ),
        MetricValue(
            key="golden.conversations.agreement",
            label="conversation traces reproduced",
            value=conversations.agreement,
            kind="percent",
            direction="higher_is_better",
            gate=True,
            basis=_basis(conversations.agreed, conversations.cases, "frozen traces"),
        ),
    ]
    if corrections is not None:
        # spec §10.4's growing half. Every case in here is a cell a reviewer had
        # to fix, so the agreement starts at zero by construction and rising is
        # the only evidence this project can produce that a change to extraction
        # helped on real data rather than on the corpus it was tuned against.
        # ``None`` until the first correction is drained, which reads as NEW and
        # then INFO rather than as a lost measurement.
        metrics.append(
            MetricValue(
                key="golden.corrections.agreement",
                label="reviewer corrections now extracted correctly",
                value=corrections.agreement,
                kind="percent",
                direction="higher_is_better",
                gate=True,
                basis=_basis(corrections.agreed, corrections.scored, "correction cases")
                + (f", {len(corrections.skipped)} skipped" if corrections.skipped else ""),
            )
        )
    if matching is not None:
        metrics.append(
            MetricValue(
                key="golden.matching.accuracy",
                label="matching accuracy (golden)",
                value=matching.accuracy,
                kind="percent",
                direction="higher_is_better",
                gate=True,
                basis=_basis(matching.correct, matching.scored, "distinct extracted lines")
                + (
                    f", {len(matching.unresolvable)} key(s) absent from the catalogue"
                    if matching.unresolvable
                    else ""
                )
                + (
                    f", {len(matching.unadjudicated)} with no tier-4 fixture"
                    if matching.unadjudicated
                    else ""
                ),
            )
        )
        total = matching.scored or 1
        for tier, count in matching.by_tier.items():
            metrics.append(
                MetricValue(
                    key=f"golden.matching.tier.{tier}",
                    label=f"  golden lines resolved at {tier}",
                    value=(Decimal(count) / Decimal(total)).quantize(Decimal("0.0001")),
                    kind="percent",
                    direction="neutral",
                    basis=_basis(count, matching.scored, "golden extracted lines"),
                )
            )
    return metrics


def dashboard_metrics(run: PipelineRun) -> list[MetricValue]:
    """All ten of spec §10.2, read off ``compute_dashboard`` and not recomputed.

    WAVE_7_REPORT §11.1 seam 2 asks for exactly this: if the CI gate and
    ``GET /metrics`` computed the confidently-wrong rate separately they could
    disagree, and the one that disagreed would be believed.
    """
    dashboard = run.dashboard
    if dashboard is None:
        return []
    accuracy = dashboard.extraction_accuracy
    tiers = dashboard.tier_distribution
    rounds = dashboard.rounds
    cost = dashboard.cost
    latency = dashboard.latency
    metrics = [
        MetricValue(
            key="metrics.field_extraction_accuracy",
            label="field extraction accuracy (trace)",
            value=_rate_value(accuracy.overall),
            kind="percent",
            direction="higher_is_better",
            basis=(
                f"{accuracy.judged - accuracy.corrected} of {accuracy.judged} fields on "
                f"{accuracy.quotes_with_ground_truth} reviewed quotation(s)"
            ),
        ),
        MetricValue(
            key="metrics.escalation_rate",
            label="escalation rate",
            value=_rate_value(dashboard.escalation),
            kind="percent",
            direction="neutral",
            basis=_basis(
                dashboard.escalation.numerator, dashboard.escalation.denominator, "quotations"
            ),
        ),
        MetricValue(
            key="metrics.confidently_wrong_rate",
            label="confidently-wrong rate",
            value=_rate_value(dashboard.confidently_wrong.rate),
            kind="percent",
            direction="lower_is_better",
            gate=True,
            basis=_basis(
                dashboard.confidently_wrong.rate.numerator,
                dashboard.confidently_wrong.rate.denominator,
                "fields scored at or above auto_accept_min",
            ),
        ),
        MetricValue(
            key="metrics.mean_rounds",
            label="mean rounds to resolution",
            value=rounds.mean_rounds,
            kind="ratio",
            direction="neutral",
            basis=f"{rounds.decisions} decisions over {rounds.resolved_quotes} settled quote(s)",
        ),
        MetricValue(
            key="metrics.mean_chases",
            label="mean chases to resolution",
            value=rounds.mean_chases,
            kind="ratio",
            direction="neutral",
        ),
        MetricValue(
            key="metrics.cost_per_quote_usd",
            label="cost per quote",
            value=cost.per_quote,
            kind="usd",
            direction="lower_is_better",
            gate=True,
            basis=f"${cost.total:.6f} over {cost.quotes} quotation(s), {cost.calls} model call(s)",
        ),
        MetricValue(
            key="metrics.p50_latency_ms",
            label="p50 latency (excl. supplier wait)",
            value=None if latency.p50_ms is None else Decimal(latency.p50_ms),
            kind="ms",
            direction="neutral",
            basis=f"{latency.quotes} quotation(s), {latency.clock} clock",
        ),
        MetricValue(
            key="metrics.p95_latency_ms",
            label="p95 latency (excl. supplier wait)",
            value=None if latency.p95_ms is None else Decimal(latency.p95_ms),
            kind="ms",
            direction="neutral",
        ),
        MetricValue(
            key="metrics.abandonment_rate",
            label="abandonment rate",
            value=_rate_value(dashboard.abandonment),
            kind="percent",
            direction="neutral",
            basis=_basis(
                dashboard.abandonment.numerator, dashboard.abandonment.denominator, "quotations"
            ),
        ),
        MetricValue(
            key="metrics.approval_edit_rate",
            label="approval edit rate",
            value=_rate_value(dashboard.approvals.rate),
            kind="percent",
            direction="neutral",
            basis=(
                f"{dashboard.approvals.edited} edited of {dashboard.approvals.approved} "
                f"approved, {dashboard.approvals.rejected} rejected"
            ),
        ),
    ]
    for share in tiers.tiers:
        metrics.append(
            MetricValue(
                key=f"metrics.tier.{share.tier}",
                label=f"  lines resolved at {share.tier}",
                value=share.share,
                kind="percent",
                direction="neutral",
                basis=_basis(share.lines, tiers.lines, "matched lines"),
            )
        )
    for trigger in dashboard.risk.rules:
        metrics.append(
            MetricValue(
                key=f"metrics.risk.{trigger.rule_code}",
                label=f"  risk rule {trigger.rule_code}",
                value=_rate_value(trigger.rate),
                kind="percent",
                direction="neutral",
                basis=_basis(trigger.quotes, dashboard.risk.quotes_assessed, "assessed quotations"),
            )
        )
    return metrics


# ================================================================== the baseline


def baseline_document(
    metrics: Sequence[MetricValue],
    *,
    split: str,
    golden_counts: Mapping[str, int],
    pipeline: PipelineRun | None,
) -> dict[str, Any]:
    """The committed baseline. No timestamps, for ``score_extraction``'s reason:
    the file must change when the numbers change and never when the clock does."""
    return {
        "split": split,
        "what": (
            "eval/run_eval.py over the golden sets and the named split, LLM replay only. "
            "Every number here was produced offline and cost nothing."
        ),
        "golden_cases": dict(sorted(golden_counts.items())),
        "pipeline": None
        if pipeline is None
        else {
            "split": pipeline.split,
            "quotes_processed": pipeline.processed,
            "quotes_in_split": pipeline.quotes_in_split,
            "skipped": len(pipeline.skipped),
            "outcomes": dict(pipeline.outcomes),
            "escalation_reasons": dict(pipeline.escalation_reasons),
            "events": pipeline.events,
        },
        "metrics": {
            metric.key: {
                "label": metric.label,
                "value": None if metric.value is None else str(metric.value),
                "kind": metric.kind,
                "direction": metric.direction,
                "gate": metric.gate,
                "basis": metric.basis,
            }
            for metric in metrics
        },
    }


def load_baseline(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    document: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return document


def confirm_commit(split: str, path: Path, *, prompt: Any, assume_yes: bool) -> bool:
    """Ask before overwriting a baseline, and mean it.

    A baseline is the number every later change is judged against, so making one
    move is a deliberate act. ``--yes`` exists for CI and for the tests, and the
    question names the file and the split so a wrong answer is visible in the
    transcript.
    """
    if assume_yes:
        return True
    answer = prompt(
        f"Overwrite {path} with this run's {split} numbers?\n"
        "A baseline should move only for a deliberate, documented improvement — "
        "never to make a regression go away. Type 'yes' to confirm: "
    )
    return str(answer).strip().lower() == "yes"


# ========================================================================== CLI


@dataclass(slots=True)
class EvalResult:
    """Everything one run produced, for the tests and for the caller."""

    metrics: tuple[MetricValue, ...] = ()
    comparisons: tuple[Comparison, ...] = ()
    proof: OfflineProof | None = None
    policy: PolicyGolden | None = None
    extraction: ExtractionGolden | None = None
    matching: MatchingGolden | None = None
    conversations: ConversationGolden | None = None
    pipeline: PipelineRun | None = None
    regressions: tuple[Comparison, ...] = ()
    absent: tuple[str, ...] = ()
    exit_code: int = 0
    lines: list[str] = field(default_factory=list)

    @property
    def stdout(self) -> str:
        """Everything the run printed, for a caller that captured nothing."""
        return "\n".join(self.lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run_eval",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument(
        "--golden-only",
        action="store_true",
        help="skip the pipeline run; the policy and conversation sets then need no database",
    )
    parser.add_argument(
        "--no-database",
        action="store_true",
        help="skip every set that needs PostgreSQL (matching) and the pipeline run",
    )
    parser.add_argument("--limit", type=int, default=None, help="first N cases of each set")
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--golden-root", type=Path, default=None)
    parser.add_argument(
        "--check",
        action="store_true",
        help="exit non-zero on a regression (the default; named for CI legibility)",
    )
    parser.add_argument(
        "--commit", action="store_true", help="rewrite the baseline from this run, after asking"
    )
    parser.add_argument("--yes", action="store_true", help="answer the --commit confirmation")
    parser.add_argument(
        "--tolerance",
        type=Decimal,
        default=None,
        help="absolute allowance for every gated metric (default 0 — bit-exact)",
    )
    return parser


async def run(
    argv: Sequence[str] | None = None,
    *,
    stdout: TextIO | None = None,
    session: Session | None = None,
    prompt: Any = input,
) -> EvalResult:
    """The whole harness. ``session`` is injected by the tests; the CLI builds one."""
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    result = EvalResult()

    modules_before = frozenset(sys.modules)
    settings = force_replay_settings()
    ledger_before = BudgetLedger().spent()
    llm = build_llm_client(settings)

    use_database = session is not None and not args.no_database
    run_pipeline_too = use_database and not args.golden_only

    guard = NetworkGuard.for_database(settings.database.url)
    with guard:
        policy = run_policy_golden(load_policy_cases(root=args.golden_root))
        extraction = await run_extraction_golden(
            load_extraction_cases(root=args.golden_root), llm=llm, limit=args.limit
        )
        conversations = await run_conversation_golden(
            load_conversation_cases(root=args.golden_root),
            llm=llm,
            golden_root=args.golden_root,
        )
        corrections = await score_correction_cases(
            load_correction_cases(root=args.golden_root), llm=llm, limit=args.limit
        )
        matching: MatchingGolden | None = None
        if use_database:
            assert session is not None
            matching = await run_matching_golden(
                session,
                load_matching_cases(root=args.golden_root),
                settings=settings,
                llm=llm,
                limit=args.limit,
            )
        pipeline: PipelineRun | None = None
        if run_pipeline_too:
            assert session is not None
            pipeline = await run_pipeline(
                session, split=args.split, settings=settings, limit=args.limit, out=_quiet()
            )

    proof = OfflineProof(
        llm_mode=settings.llm.mode,
        provider_modules_imported=newly_imported_provider_modules(modules_before),
        blocked_attempts=tuple(guard.attempts),
        ledger_before=ledger_before,
        ledger_after=BudgetLedger().spent(),
    )

    metrics = golden_metrics(policy, extraction, matching, conversations, corrections)
    if pipeline is not None:
        metrics += dashboard_metrics(pipeline)

    baseline = load_baseline(args.baseline)
    tolerance = Tolerance(
        default=args.tolerance if args.tolerance is not None else Decimal("0"),
        by_key=dict(NEUTRAL_TOLERANCES),
    )
    previous = baseline_values(baseline) if baseline else {}
    baseline_split = str(baseline.get("split", args.split)) if baseline else args.split
    cross_split = baseline_split != args.split
    if cross_split:
        # The pipeline metrics describe the split they were measured over, and
        # comparing a holdout run against a train baseline would report thirty
        # regressions that are all "this is a different corpus". The golden
        # metrics stay comparable — they are train-seeded whatever the split is,
        # which is exactly what makes them a regression set rather than a
        # measurement of the run.
        previous = {key: value for key, value in previous.items() if not key.startswith("metrics.")}
    comparisons = compare(metrics, previous, tolerance=tolerance)
    regressions = failures(comparisons)

    # A metric the baseline carries and this run did not produce at all. On a
    # full run that is a hole in the measurement — the gate would otherwise pass
    # because the number it was watching had stopped existing — so it is a
    # failure. On a deliberately partial run (--golden-only, --no-database,
    # --limit) it is expected, and is reported without failing.
    partial = bool(args.golden_only or args.no_database or args.limit) or session is None
    produced = {metric.key for metric in metrics}
    absent = tuple(sorted(key for key in previous if key not in produced))

    lines = _render_run(
        split=args.split,
        policy=policy,
        extraction=extraction,
        matching=matching,
        conversations=conversations,
        pipeline=pipeline,
        comparisons=comparisons,
        regressions=regressions,
        proof=proof,
        baseline_path=args.baseline,
        has_baseline=bool(baseline),
        absent=absent,
        partial=partial,
        limit=args.limit,
        cross_split=baseline_split if cross_split else None,
    )

    exit_code = 0
    if not proof.clean:
        exit_code = 2
    elif regressions or (absent and not partial):
        exit_code = 1

    if args.commit:
        try:
            # One rule, one place: eval/score_extraction.py owns "which splits may
            # be committed as a baseline", and this harness asks it rather than
            # re-deciding. A committed holdout baseline is a number somebody
            # would tune against, at which point it has stopped being a holdout.
            ensure_committable(args.split)
        except HoldoutCommitRefusedError as error:
            lines.append(f"\nrefusing to commit: {error}")
            exit_code = max(exit_code, 2)
            args.commit = False
    if args.commit:
        if regressions:
            lines.append(
                "\nrefusing to commit a baseline from a run with regressions in it. "
                "Fix them, or say in the commit message why the new numbers are the right ones "
                "and re-run with the regression resolved."
            )
            exit_code = max(exit_code, 1)
        elif not proof.clean:
            lines.append(
                "\nrefusing to commit a baseline from a run that could not prove it was offline."
            )
        elif confirm_commit(args.split, args.baseline, prompt=prompt, assume_yes=args.yes):
            document = baseline_document(
                metrics,
                split=args.split,
                golden_counts={
                    "extraction": extraction.cases,
                    "matching": 0 if matching is None else matching.cases,
                    "policy": policy.cases,
                    "conversations": conversations.cases,
                    "corrections": corrections.cases,
                },
                pipeline=pipeline,
            )
            args.baseline.parent.mkdir(parents=True, exist_ok=True)
            args.baseline.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
            lines.append(f"\nbaseline written to {args.baseline}")
        else:
            lines.append("\nbaseline NOT written: the confirmation was declined.")

    for line in lines:
        print(line, file=out)

    result.metrics = tuple(metrics)
    result.comparisons = comparisons
    result.proof = proof
    result.policy = policy
    result.extraction = extraction
    result.matching = matching
    result.conversations = conversations
    result.pipeline = pipeline
    result.regressions = regressions
    result.absent = absent
    result.exit_code = exit_code
    result.lines = lines
    return result


def _quiet() -> TextIO:
    return open(os.devnull, "w")  # noqa: SIM115 - closed with the process


def _render_run(
    *,
    split: str,
    policy: PolicyGolden,
    extraction: ExtractionGolden,
    matching: MatchingGolden | None,
    conversations: ConversationGolden,
    pipeline: PipelineRun | None,
    comparisons: Sequence[Comparison],
    regressions: Sequence[Comparison],
    proof: OfflineProof,
    baseline_path: Path,
    has_baseline: bool,
    absent: Sequence[str] = (),
    partial: bool = False,
    limit: int | None = None,
    cross_split: str | None = None,
) -> list[str]:
    lines = [
        "",
        "=" * 78,
        f"EVALUATION — golden sets + the {split} split, replay only",
        "=" * 78,
        "",
        "golden sets",
        f"  policy          {policy.agreed}/{policy.cases} cases agree with the exported matrix",
        f"  extraction      {extraction.scored}/{extraction.cases} documents re-extracted"
        + (f", {len(extraction.skipped)} skipped" if extraction.skipped else ""),
        "  matching        "
        + (
            "skipped (no database)"
            if matching is None
            else f"{matching.correct}/{matching.scored} distinct extracted lines resolved correctly"
        ),
        f"  conversations   {conversations.agreed}/{conversations.cases} frozen traces reproduced",
    ]
    for case_id, reason in extraction.skipped[:5]:
        lines.append(f"    extraction skipped {case_id}: {reason}")
    if len(extraction.skipped) > 5:
        lines.append(f"    ... and {len(extraction.skipped) - 5} more")
    for message in policy.disagreements[:5]:
        lines.append(f"    policy DISAGREES {message}")
    for message in conversations.divergences[:5]:
        lines.append(f"    conversation DIVERGED {message}")
    if matching is not None:
        for message in matching.unadjudicated[:3]:
            lines.append(f"    matching SKIPPED {message}")
        for message in matching.misses[:5]:
            lines.append(f"    matching MISS {message}")
        if len(matching.misses) > 5:
            lines.append(f"    ... and {len(matching.misses) - 5} more misses")

    lines += ["", "pipeline"]
    if pipeline is None:
        lines.append("  not run (--golden-only or no database)")
    else:
        lines.append(
            f"  {pipeline.processed}/{pipeline.quotes_in_split} {pipeline.split} quotations, "
            f"{pipeline.events} events, {pipeline.wall_seconds:.2f}s"
        )
        lines.append(f"  outcomes {dict(pipeline.outcomes) or '(none)'}")
        if pipeline.skipped:
            lines.append(f"  skipped {len(pipeline.skipped)}: {pipeline.skipped[0][1]}")
        if not pipeline.ran and pipeline.split == "holdout":
            lines.append(
                "  THE HOLDOUT HAS NOT BEEN EXTRACTED. Nothing here measured it and nothing "
                "here can: replay mode has no fixture to serve. Record it once with "
                "`LLM__MODE=record python scripts/record_extraction.py --split holdout` "
                "(~$1.89 at the measured $0.063/quote), then re-run this command for free."
            )

    lines += ["", *proof.render(), ""]
    if not has_baseline:
        lines.append(
            f"no baseline at {baseline_path}: every metric below is NEW. "
            "Write one with --commit once these numbers have been read."
        )
        lines.append("")
    if cross_split is not None:
        lines += [
            f"the baseline at {baseline_path.name} was measured over the {cross_split!r} split "
            f"and this run is over {split!r}. The spec §10.2 metrics below are therefore NEW "
            "rather than compared — a different corpus is not a regression. The golden sets are "
            "train-seeded whatever the split, so those comparisons stand.",
            "",
        ]
    if limit is not None and has_baseline:
        lines += [
            f"--limit {limit} was passed: every set below was scored over its first {limit} "
            "case(s) while the baseline was measured over all of them. A delta here may be a "
            "difference in sample rather than a regression — but it still fails, because the "
            "alternative is a flag that silences the gate.",
            "",
        ]
    lines.append(render_table(comparisons))

    if regressions:
        lines += ["", f"REGRESSION in {len(regressions)} gated metric(s):"]
        for comparison in regressions:
            lines.append(
                f"  {comparison.key}  {comparison.metric.render()} vs baseline "
                f"{_baseline_render(comparison)}  [{comparison.status}]"
            )
        lines.append(
            "A gated metric moved the wrong way, or stopped being measurable. "
            "Updating the baseline is legitimate for a deliberate, documented improvement "
            "and never as a way to make this message go away."
        )
    if absent:
        lines += [
            "",
            f"{len(absent)} metric(s) the baseline carries were NOT produced by this run: "
            + ", ".join(absent[:8])
            + ("" if len(absent) <= 8 else f", and {len(absent) - 8} more"),
        ]
        lines.append(
            "  expected: this was a partial run (--golden-only / --no-database / --limit)."
            if partial
            else "  A full run must produce every metric its baseline holds. A gate cannot "
            "watch a number that has stopped existing, so this fails the build."
        )
    if not proof.clean:
        lines += [
            "",
            "THE OFFLINE PROOF FAILED. This run may have dispatched a live model call; "
            "read the four lines above and the ledger before trusting any number here.",
        ]
    return lines


def _baseline_render(comparison: Comparison) -> str:
    from eval.delta import _render  # noqa: PLC0415 - one private renderer, not two

    return _render(comparison.baseline, comparison.metric.kind)


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    """CLI entry point: builds its own session, then delegates to :func:`run`."""
    from sqlalchemy import create_engine  # noqa: PLC0415 - only the CLI needs an engine

    args = build_parser().parse_args(argv)
    settings = force_replay_settings()

    if args.no_database:
        return asyncio.run(run(argv, stdout=stdout)).exit_code

    engine = create_engine(settings.database.url, pool_pre_ping=True, future=True)
    connection = engine.connect()
    outer = connection.begin()
    session = Session(
        bind=connection, join_transaction_mode="create_savepoint", expire_on_commit=False
    )
    try:
        return asyncio.run(run(argv, stdout=stdout, session=session)).exit_code
    finally:
        session.close()
        # Always rolled back. An evaluation that left ninety quotations behind
        # would make the next run's numbers different from this one's.
        if outer.is_active:
            outer.rollback()
        connection.close()
        engine.dispose()


# Re-exported for the tests, which build states without going near a database.
__all__ = [
    "ConversationGolden",
    "EvalResult",
    "ExtractionGolden",
    "LiveCallAttempted",
    "MatchingGolden",
    "NetworkGuard",
    "OfflineProof",
    "PipelineRun",
    "PolicyGolden",
    "action_identity",
    "baseline_document",
    "build_parser",
    "confirm_commit",
    "dashboard_metrics",
    "force_replay_settings",
    "golden_metrics",
    "main",
    "read_events",
    "run",
    "run_conversation_golden",
    "run_extraction_golden",
    "run_matching_golden",
    "run_pipeline",
    "run_policy_golden",
]

if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())

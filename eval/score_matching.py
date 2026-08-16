"""CLI: run the matching cascade over a split and score where its lines resolved.

    python -m eval.score_matching --split train --stop-after fuzzy   # free, no model
    python -m eval.score_matching --split train                      # the full cascade
    python -m eval.score_matching --split train --commit             # writes the baseline

Predictions are the *extracted* documents (``eval/predictions/<split>.json``,
written by ``scripts/record_extraction.py``), not the ground truth. That is
deliberate and it is what makes the number honest: matching in production sees
what the extractor produced, misspellings and all, and scoring it against the
manifest's own product names would measure a cascade nobody runs.

``--stop-after`` is the probe control, and it exists because tier 4 spends real
money. ``--stop-after fuzzy`` runs the two free tiers and reports exactly how
many lines *would* escalate; ``--stop-after embedding`` adds tier 3, still for
free. Neither can make a model call — the tier is not in the cascade at all —
so the escalation volume is known before a cent is committed. AGENT_CONTRACT
§3.1: probe first, on 3 items, then multiply.

**The holdout is not committable.** The guard is imported from
:mod:`eval.score_extraction` rather than re-implemented, so there is one rule and
one place it lives (plan.md Prompt 15).

**One transaction, rolled back.** The run seeds the catalogue if the database has
none and warms the embedding cache; both are writes, and a scoring tool that left
its working state behind would make the second run's numbers different from the
first's. ``--keep`` commits instead, which is how a warmed cache is kept for the
application to use.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Final, TextIO
from uuid import UUID

from sqlalchemy import func, inspect, select
from sqlalchemy.orm import Session

from eval.score_extraction import (
    SPLITS,
    ManifestTruthQuote,
    ensure_committable,
    load_predictions,
    load_truth,
)
from eval.scoring.extraction import DEFAULT_MIN_SIMILARITY, align_lines
from eval.scoring.matching import (
    CorpusMatchingScore,
    LineOutcome,
    QuoteMatchingScore,
    format_distribution,
    format_economics,
    score_matching,
)
from titrate.domain.models import CatalogueProduct
from titrate.domain.schemas import QuoteDocument
from titrate.domain.seed.catalogue import render_strength, seed_catalogue
from titrate.enrichment.matching.cascade import MatchingCascade, MatchTrace, build_cascade
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.enrichment.matching.embedding_tier import EmbeddingTier
from titrate.enrichment.matching.embeddings import CatalogueEmbeddingIndex
from titrate.enrichment.matching.exact import ExactMatcher
from titrate.enrichment.matching.fuzzy import FuzzyMatcher
from titrate.infra.config import Settings, load_settings
from titrate.infra.db import build_engine
from titrate.infra.llm.errors import ReplayMissError
from titrate.infra.llm.factory import build_llm_client
from titrate.infra.llm.replay import ReplayLLMClient

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH: Final = REPO_ROOT / "eval" / "baselines" / "matching.json"

#: How far down the cascade to go. Each value names the last tier that runs.
STOP_AFTER: Final[tuple[str, ...]] = ("exact", "fuzzy", "embedding", "llm")


class CatalogueEmptyError(RuntimeError):
    """The database holds no catalogue and seeding was refused."""


@dataclass(frozen=True)
class TruthIndex:
    """Ground-truth catalogue identity per quote, resolved to real product ids."""

    #: ``catalogue_key`` -> the product rows that key names. Plural because the
    #: WHO list carries duplicates the seeder deliberately keeps.
    by_key: Mapping[str, frozenset[UUID]]

    def expected(self, catalogue_key: str | None) -> frozenset[UUID]:
        """Product ids for a truth line. Empty for an off-catalogue product."""
        if not catalogue_key:
            return frozenset()
        return self.by_key.get(catalogue_key, frozenset())


def build_truth_index(session: Session) -> TruthIndex:
    """Map the manifest's ``catalogue_key`` strings onto seeded product ids.

    The key is rebuilt with :func:`~titrate.domain.seed.catalogue.render_strength`,
    the same function the generator used to write it, so the two cannot disagree
    about how ``Decimal("500")`` is spelled.
    """
    by_key: dict[str, set[UUID]] = {}
    rows = session.execute(
        select(
            CatalogueProduct.id,
            CatalogueProduct.inn_normalised,
            CatalogueProduct.strength_value,
            CatalogueProduct.strength_unit,
            CatalogueProduct.dosage_form,
        )
    ).all()
    for product_id, inn, strength, unit, form in rows:
        key = "|".join((inn, render_strength(strength) or "", unit or "", form or ""))
        by_key.setdefault(key, set()).add(product_id)
    return TruthIndex(by_key={key: frozenset(ids) for key, ids in by_key.items()})


def ensure_schema(session: Session) -> None:
    """Refuse to run against a database the migration has not reached.

    This used to *create* ``catalogue_embedding`` with ``checkfirst=True``,
    because AGENT_CONTRACT §6 forbids a build agent authoring a migration and the
    table was new that wave. Migration ``0005`` now owns it, and the stopgap
    turned out to be worse than useless once it did: a run against a database at
    ``0004`` created the table out of band, and the next ``alembic upgrade head``
    then failed with ``DuplicateTable`` — which is exactly what happened to the
    integrator's own development database. A scoring tool has no business
    creating schema; saying which command does is more useful than half-doing it.
    """
    if not inspect(session.get_bind()).has_table(CatalogueEmbedding.__tablename__):
        raise SystemExit(
            f"table {CatalogueEmbedding.__tablename__!r} is missing: this database has not "
            "been migrated to head. Run `alembic upgrade head` (or `make migrate`) first. "
            "Creating it here would put the table outside Alembic's control and break the "
            "next upgrade."
        )


def ensure_catalogue(session: Session, *, seed: bool) -> int:
    """The seeded catalogue, seeding it first if the database is empty."""
    count = session.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one()
    if count:
        return int(count)
    if not seed:
        raise CatalogueEmptyError(
            "the database holds no catalogue products, so nothing can be matched. "
            "Run `python -m titrate.domain.seed` or drop --no-seed."
        )
    seed_catalogue(session)
    session.flush()
    return int(session.execute(select(func.count()).select_from(CatalogueProduct)).scalar_one())


class ReplayOrRecord:
    """Serve from the committed fixtures; dispatch — and pay — only on a miss.

    The same shape as ``scripts/record_extraction.ReplayOrRecord`` and for the
    same reason: :class:`~titrate.infra.llm.recording.RecordingLLMClient`
    *always* dispatches, so a run interrupted at line 60 of 99 would re-buy the
    first 59 answers on the next attempt. With this in front of it, a pass is
    resumable, a re-run of a completed pass costs nothing, and the fixtures a
    committed baseline was measured from are the fixtures CI replays.

    ``effort`` is ``Effort | None`` rather than seam I2's ``Effort = "low"``
    because every concrete client takes the optional form, and the ``None`` is
    load-bearing: it means "resolve from config", which is what puts an
    adjudication call at the configured effort rather than at a literal default
    that would change the request hash.
    """

    def __init__(self, replay: Any, recorder: Any | None) -> None:
        self._replay = replay
        self._recorder = recorder
        self.replayed = 0
        self.recorded = 0
        self.missed = 0

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Any = None,
        purpose: Any,
    ) -> Any:
        try:
            result = await self._replay.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
        except ReplayMissError:
            if self._recorder is None:
                self.missed += 1
                raise
            recorded = await self._recorder.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
            self.recorded += 1
            return recorded
        self.replayed += 1
        return result

    async def text(self, *, system: str, user: str, effort: Any = None, purpose: Any) -> Any:
        raise AssertionError("matching never calls text(); this would be a silent cost")


def build_matching_llm(settings: Settings) -> ReplayOrRecord:
    """Replay-first, record-on-miss, whatever ``llm.mode`` says.

    In ``replay`` mode the recorder is ``None`` and a miss raises, which is what
    makes a scoring run in CI provably free: there is no client behind the
    fixtures to fall through to.
    """
    replay = ReplayLLMClient(settings=settings.llm)
    recorder = None if settings.llm.mode == "replay" else build_llm_client(settings)
    return ReplayOrRecord(replay, recorder)


def build_scoring_cascade(
    *,
    settings: Settings,
    index: CatalogueEmbeddingIndex,
    stop_after: str,
    trace: Any = None,
    llm: Any = None,
) -> MatchingCascade:
    """The cascade, truncated at ``stop_after``.

    Truncation is by *omitting* the tier, never by stubbing it: a tier that is
    not in the list cannot make a call, which is the property that makes
    ``--stop-after fuzzy`` provably free rather than free by inspection.
    """
    tiers: list[Any] = [ExactMatcher()]
    if stop_after in ("fuzzy", "embedding", "llm"):
        tiers.append(FuzzyMatcher(settings=settings))
    if stop_after in ("embedding", "llm"):
        tiers.append(EmbeddingTier(index, settings=settings))
    if stop_after == "llm":
        return build_cascade(
            llm=llm if llm is not None else build_matching_llm(settings),
            index=index,
            settings=settings,
            trace=trace,
        )
    return MatchingCascade(tiers=tiers, trace=trace)


async def score_split(
    session: Session,
    *,
    split: str,
    predictions: Mapping[str, QuoteDocument],
    truth: Sequence[ManifestTruthQuote],
    settings: Settings,
    stop_after: str,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
) -> CorpusMatchingScore:
    """Run the cascade over every predicted line of the split and score it."""
    index = CatalogueEmbeddingIndex(settings=settings)
    if stop_after in ("embedding", "llm"):
        await index.warm_up(session)
    cascade = build_scoring_cascade(settings=settings, index=index, stop_after=stop_after)
    truth_index = build_truth_index(session)

    quotes: list[QuoteMatchingScore] = []
    for record in truth:
        if record.split != split or record.quote_id not in predictions:
            continue
        document = predictions[record.quote_id]
        alignment = align_lines(document.lines, record.lines, min_similarity=min_similarity)
        truth_for_predicted = {pair.predicted_index: pair.truth_index for pair in alignment.pairs}

        outcomes: list[LineOutcome] = []
        for line_index, line in enumerate(document.lines):
            _result, trace = await cascade.match_traced(session, line)
            truth_line_index = truth_for_predicted.get(line_index)
            expected: frozenset[UUID] = frozenset()
            if truth_line_index is not None:
                expected = truth_index.expected(record.lines[truth_line_index].catalogue_key)
            outcomes.append(
                _outcome(record.quote_id, line_index, trace, expected, truth_line_index)
            )
        quotes.append(QuoteMatchingScore(quote_id=record.quote_id, lines=tuple(outcomes)))
    return score_matching(split, quotes)


def _outcome(
    quote_id: str,
    line_index: int,
    trace: MatchTrace,
    expected: frozenset[UUID],
    truth_line_index: int | None,
) -> LineOutcome:
    return LineOutcome(
        quote_id=quote_id,
        line_index=line_index,
        product_text=trace.product_text,
        tier=trace.result.tier,
        predicted_product_id=trace.result.product_id,
        expected_product_ids=expected,
        aligned=truth_line_index is not None,
        latency_ms=trace.latency_ms,
        tiers_attempted=trace.tiers_attempted,
        calls=tuple((str(call.purpose), call.model_id, call.cost_usd) for call in trace.calls),
        call_latencies_ms=tuple(call.latency_ms for call in trace.calls),
    )


# --------------------------------------------------------------------- output


def baseline_document(
    score: CorpusMatchingScore, *, stop_after: str, settings: Settings
) -> dict[str, Any]:
    """The committed artefact, including the configuration it was measured under.

    WAVE_3_REPORT §8(g) names the omission that made the extraction baseline
    weaker than it should have been: it does not record its own configuration, so
    a threshold change invalidates the comparison silently. This one carries the
    four numbers a matching run depends on.
    """
    document = score.to_dict()
    document["configuration"] = {
        "stop_after": stop_after,
        "fuzzy_threshold": str(settings.confidence.fuzzy_threshold),
        "embedding_threshold": str(settings.confidence.embedding_threshold),
        "ambiguity_delta": str(settings.confidence.ambiguity_delta),
        "embedding_provider": settings.embedding.provider,
        "embedding_model_id": settings.embedding.model_id,
        "adjudication_model": settings.llm.models["adjudication"],
        "adjudication_effort": settings.llm.effort["adjudication"],
    }
    return document


def write_baseline(path: Path, document: Mapping[str, Any], *, split: str) -> None:
    """Write the baseline, or refuse. The split is checked here, not by the caller."""
    ensure_committable(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def format_summary(score: CorpusMatchingScore, *, stop_after: str) -> str:
    tier_note = "" if stop_after == "llm" else f"   [cascade truncated after {stop_after}]"
    return "\n".join(
        [
            f"split                {score.split}{tier_note}",
            f"quotes scored        {len(score.quotes)}",
            f"lines                {score.total_lines} "
            f"({score.total_lines - score.scored_lines} unaligned, excluded from accuracy)",
        ]
    )


# ------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.score_matching",
        description="Run the matching cascade over a split and score its tier distribution.",
    )
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--predictions", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument(
        "--stop-after",
        choices=STOP_AFTER,
        default="llm",
        help="last tier to run; anything below 'llm' cannot make a model call",
    )
    parser.add_argument("--commit", action="store_true", help="write the baseline (train only)")
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument(
        "--keep",
        action="store_true",
        help="commit the seeded catalogue and warmed embedding cache instead of rolling back",
    )
    parser.add_argument(
        "--no-seed", action="store_true", help="fail rather than seed an empty catalogue"
    )
    parser.add_argument("--limit", type=int, default=None, help="score only the first N quotes")
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    out = stdout if stdout is not None else sys.stdout
    args = build_parser().parse_args(argv)
    split: str = args.split

    if args.commit:
        try:
            ensure_committable(split)
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2

    settings = load_settings()
    if settings.llm.mode != "replay" and args.stop_after == "llm":
        # Said out loud, on stderr, before anything is dispatched. `record` on a
        # 321-line split is a real bill, and the difference between it and
        # `replay` is one environment variable that a shell can carry in from a
        # previous command.
        print(
            f"[score_matching] llm.mode is {settings.llm.mode!r}: tier-4 adjudication will "
            "DISPATCH AND BILL every line the cheap tiers do not resolve. "
            "Use --stop-after embedding, or LLM__MODE=replay, to run for free.",
            file=sys.stderr,
        )
    predictions_path = args.predictions or (REPO_ROOT / "eval" / "predictions" / f"{split}.json")
    predictions = load_predictions(predictions_path)
    truth = load_truth()
    if args.limit is not None:
        keep = [record.quote_id for record in truth if record.split == split][: args.limit]
        predictions = {key: value for key, value in predictions.items() if key in set(keep)}

    engine = build_engine(settings)
    connection = engine.connect()
    transaction = connection.begin()
    session = Session(bind=connection, join_transaction_mode="create_savepoint", future=True)
    try:
        ensure_schema(session)
        ensure_catalogue(session, seed=not args.no_seed)
        score = asyncio.run(
            score_split(
                session,
                split=split,
                predictions=predictions,
                truth=truth,
                settings=settings,
                stop_after=args.stop_after,
                min_similarity=args.min_similarity,
            )
        )
        if args.keep:
            session.commit()
            transaction.commit()
        else:
            session.close()
            transaction.rollback()
    finally:
        connection.close()
        engine.dispose()

    print(format_distribution(score), file=out)
    print(file=out)
    print(format_economics(score), file=out)
    print(file=out)
    print(format_summary(score, stop_after=args.stop_after), file=out)

    if args.commit:
        document = baseline_document(score, stop_after=args.stop_after, settings=settings)
        write_baseline(args.baseline, document, split=split)
        print(f"\nbaseline written to {args.baseline}", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())

#!/usr/bin/env python3
"""Record selective consensus over a **subset** of the train split, and score it.

**Read this first: this tool deliberately does not cover the corpus.** A
consensus pass over all 90 training quotes is a second ``claude-opus-5`` reading
of every document at ``medium`` effort — budgeted at $0.02–$0.04 each, i.e.
$1.80–$3.60 (WAVE_4_REPORT §7) — against $2.92 remaining of a $10.00 lifetime
ceiling, $1.89 of which is reserved for Wave 8's holdout run and is not
available. It does not fit. So the mechanism is demonstrated on a named subset
and the full pass is recorded as a cost decision rather than performed.

That is not a hole in the design, and the distinction matters. spec §7.3's claim
is that consensus is spent **only where being wrong is expensive** — three fields,
not thirteen — so a partial pass is consistent with the design in a way that a
partial *extraction* pass would not be. What would be dishonest is letting a
reader mistake 20 quotes for 90, and every artefact this script writes says the
number out loud: the baseline carries ``subset.quotes_checked`` beside
``subset.quotes_in_split`` and a ``coverage`` string, and the summary prints it.

Usage::

    # free: says how many calls have no fixture, dispatches nothing
    python scripts/record_consensus.py --limit 2 --replay-only

    # spends money — only under a task that says so, and check `make cost` first
    LLM__MODE=record python scripts/record_consensus.py --limit 2   # PROBE
    LLM__MODE=record python scripts/record_consensus.py --limit 20  # the subset

    # free: re-reads the fixtures and writes eval/baselines/consensus.json
    python scripts/record_consensus.py --limit 20 --commit

**Replay-first, record on miss.** ``RecordingLLMClient`` always dispatches, so a
run interrupted at quote 15 of 20 would re-buy the first 14. With replay in
front, a pass is resumable, a completed pass costs nothing to re-run, and the
fixtures the committed baseline was measured from are the fixtures the suite
replays (``tests/enrichment/test_pipeline.py``).

**Two ceilings, not one.** ``infra.llm.budget`` refuses a call that would take
lifetime spend past $10.00. This script additionally refuses to *start* a call
once this run's own spend plus a conservative estimate would pass ``--max-spend``,
which defaults to the allowance the wave was given. The lifetime guard protects
the project; the run guard protects the wave from spending the project's margin
in one pass. Neither may be raised to make a run fit.

The primary reading comes from ``eval/predictions/train.json`` — the documents
``scripts/record_extraction.py`` already paid for — so nothing here re-buys an
extraction. The **holdout is refused outright**: it is spent once, in Wave 8.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Protocol, TextIO, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    # Run straight from a checkout, without an editable install.
    sys.path.insert(0, str(REPO_ROOT / "src"))

from titrate.domain.schemas import QuoteDocument  # noqa: E402
from titrate.enrichment.extraction.consensus import (  # noqa: E402
    ConsensusOutcome,
    ConsensusReport,
    ConsensusService,
)
from titrate.enrichment.ingestion.service import ingest  # noqa: E402
from titrate.infra.config import Settings, load_settings  # noqa: E402
from titrate.infra.llm.base import (  # noqa: E402
    Effort,
    Purpose,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.budget import ESTIMATED_COST_USD  # noqa: E402
from titrate.infra.llm.errors import ReplayMissError  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402

CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"
PREDICTIONS_DIR = REPO_ROOT / "eval" / "predictions"
DEFAULT_BASELINE_PATH = REPO_ROOT / "eval" / "baselines" / "consensus.json"

#: The wave's discretionary allowance for this task. A run-scoped ceiling, on top
#: of — never instead of — the $10.00 lifetime ceiling in ``infra/llm/budget.py``.
DEFAULT_MAX_SPEND_USD: Final = Decimal("0.45")

#: Only the train split may be recorded here. The holdout is the project's one
#: honest measurement (spec §11) and consensus on it belongs to Wave 8, if at all.
RECORDABLE_SPLITS: Final[tuple[str, ...]] = ("train",)


class HoldoutRefusedError(RuntimeError):
    """Raised when anything but the train split is asked for."""


def ensure_recordable(split: str) -> None:
    if split not in RECORDABLE_SPLITS:
        raise HoldoutRefusedError(
            f"refusing to run consensus over the {split!r} split: the holdout is spent "
            "once, in Wave 8, after tuning is complete (plan.md Prompt 15)."
        )


class OptionalEffortClient(Protocol):
    """What every concrete client actually accepts.

    Seam I2 declares ``effort: Effort = "low"``; the adapter, the recorder and the
    replay client all take ``Effort | None = None``, and the ``None`` is
    load-bearing — it means "resolve from config", which is what puts a consensus
    call at ``medium`` rather than at a literal default that would change the
    request hash and strand every fixture.
    """

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]: ...

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult: ...


class SpendCeilingReachedError(RuntimeError):
    """This run's own ceiling, hit before a call was dispatched."""


class ReplayOrRecord:
    """Serve from the fixtures; dispatch — and pay — only on a miss.

    Also the run-scoped ceiling: the estimate is checked *before* the recorder is
    reached, so hitting the ceiling costs nothing and the run stops with whatever
    it has already bought intact on disk.
    """

    def __init__(
        self,
        replay: OptionalEffortClient,
        recorder: OptionalEffortClient | None,
        *,
        max_spend: Decimal,
    ) -> None:
        self._replay = replay
        self._recorder = recorder
        self._max_spend = max_spend
        self.replayed = 0
        self.recorded = 0
        self.missed = 0
        self.spent = Decimal("0")

    @property
    def will_dispatch(self) -> bool:
        """Whether a fixture miss can reach the provider — i.e. whether this run can bill."""
        return self._recorder is not None

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        try:
            result = await self._replay.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
        except ReplayMissError:
            if self._recorder is None:
                self.missed += 1
                raise
            estimate = ESTIMATED_COST_USD.get(purpose, Decimal("0.05"))
            if self.spent + estimate > self._max_spend:
                raise SpendCeilingReachedError(
                    f"this run has spent ${self.spent} and a {purpose!r} call estimated at "
                    f"${estimate} would pass the ${self._max_spend} run ceiling. "
                    "Nothing was dispatched. Everything already recorded is on disk."
                ) from None
            recorded = await self._recorder.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
            self.recorded += 1
            self.spent += recorded.call.cost_usd
            return recorded
        self.replayed += 1
        return result

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult:
        raise AssertionError("consensus never calls text(); this would be a silent cost")


# ------------------------------------------------------------------- the subset


def load_split(split: str) -> tuple[dict[str, Any], ...]:
    """The manifest records for one split, in a stable order.

    Sorted by path, the same ordering ``scripts/record_extraction.py`` uses, so
    ``--limit 20`` names the same twenty quotes on every machine and the subset is
    reproducible rather than incidental.
    """
    manifest = json.loads((CORPUS_ROOT / "manifest.json").read_text(encoding="utf-8"))
    quotes = [quote for quote in manifest["quotes"] if quote["split"] == split]
    return tuple(sorted(quotes, key=lambda quote: str(quote["path"])))


def load_predictions(path: Path) -> dict[str, QuoteDocument]:
    """The already-paid-for primary extractions, by quote id."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {
        quote_id: QuoteDocument.model_validate(document)
        for quote_id, document in payload["predictions"].items()
    }


# ---------------------------------------------------------------------- scoring


@dataclass(frozen=True, slots=True)
class QuoteConsensus:
    """One quote's second reading, reduced to the numbers the baseline carries."""

    quote_id: str
    path: str
    lines: int
    agreed: int
    disagreed: int
    unavailable: int
    clamped_lines: int
    disagreements: tuple[tuple[int, str], ...]
    cost_usd: Decimal

    @property
    def comparisons(self) -> int:
        return self.agreed + self.disagreed + self.unavailable


def score_quote(quote_id: str, path: str, report: ConsensusReport) -> QuoteConsensus:
    """Reduce one report to counts.

    ``clamped_lines`` counts lines with **at least one** disagreement, which is
    exactly the set that cannot auto-accept: all three consensus fields are in
    ``confidence.required_fields``, and ``line_confidence`` takes the minimum
    across the required fields, so one field clamped to 0.40 puts the line below
    ``auto_accept_min`` (0.85) whatever the other twelve say.
    """
    agreed = disagreed = unavailable = clamped = 0
    for line in report.lines:
        line_disagreed = False
        for outcome in line.values():
            if outcome is ConsensusOutcome.AGREED:
                agreed += 1
            elif outcome is ConsensusOutcome.DISAGREED:
                disagreed += 1
                line_disagreed = True
            else:
                unavailable += 1
        clamped += 1 if line_disagreed else 0
    return QuoteConsensus(
        quote_id=quote_id,
        path=path,
        lines=len(report.lines),
        agreed=agreed,
        disagreed=disagreed,
        unavailable=unavailable,
        clamped_lines=clamped,
        disagreements=report.disagreements(),
        cost_usd=report.cost_usd,
    )


@dataclass
class Corpus:
    """The subset's totals. Mutable only while the run is in progress."""

    quotes: list[QuoteConsensus] = field(default_factory=list)

    @property
    def lines(self) -> int:
        return sum(quote.lines for quote in self.quotes)

    @property
    def agreed(self) -> int:
        return sum(quote.agreed for quote in self.quotes)

    @property
    def disagreed(self) -> int:
        return sum(quote.disagreed for quote in self.quotes)

    @property
    def unavailable(self) -> int:
        return sum(quote.unavailable for quote in self.quotes)

    @property
    def comparisons(self) -> int:
        return self.agreed + self.disagreed + self.unavailable

    @property
    def clamped_lines(self) -> int:
        return sum(quote.clamped_lines for quote in self.quotes)

    @property
    def cost_usd(self) -> Decimal:
        return sum((quote.cost_usd for quote in self.quotes), Decimal("0"))

    @property
    def disagreement_rate(self) -> Decimal:
        """Disagreements as a share of the comparisons that *had* two readings.

        ``UNAVAILABLE`` is excluded from the denominator rather than counted as
        agreement: "the second call said nothing about this field" is not evidence
        that the two readings matched, and folding it in would flatter the rate.
        """
        decided = self.agreed + self.disagreed
        if decided == 0:
            return Decimal("0")
        return (Decimal(self.disagreed) / Decimal(decided)).quantize(Decimal("0.0001"))


def baseline_document(
    corpus: Corpus, *, split: str, quotes_in_split: int, settings: Settings
) -> dict[str, Any]:
    """The committed artefact — subset size first, because it is the caveat.

    ``subset`` is the first key and carries ``coverage`` as a sentence, so a
    reader skimming the JSON cannot get past the top of the file without learning
    that this is not the corpus.
    """
    checked = len(corpus.quotes)
    return {
        "subset": {
            "split": split,
            "quotes_checked": checked,
            "quotes_in_split": quotes_in_split,
            "coverage": (
                f"{checked} of {quotes_in_split} train quotes. This baseline is a SUBSET. "
                "A full pass was priced at $1.80-$3.60 against $1.03 of discretionary "
                "budget and was not bought; see scripts/record_consensus.py."
            ),
            "selection": "the first N train quotes by corpus path, sorted — deterministic",
            "quotes": [
                {"quote_id": quote.quote_id, "path": quote.path, "lines": quote.lines}
                for quote in corpus.quotes
            ],
        },
        "fields": list(settings.confidence.consensus_fields),
        "comparisons": {
            "lines": corpus.lines,
            "field_comparisons": corpus.comparisons,
            "agreed": corpus.agreed,
            "disagreed": corpus.disagreed,
            "unavailable": corpus.unavailable,
            "disagreement_rate": str(corpus.disagreement_rate),
            "disagreement_rate_note": (
                "disagreed / (agreed + disagreed). UNAVAILABLE is excluded from the "
                "denominator: a second call that said nothing is not evidence of agreement."
            ),
        },
        "clamping": {
            "lines_clamped_to_0.40": corpus.clamped_lines,
            "definition": (
                "a line with at least one disagreeing consensus field. All three fields are "
                "required, and line_confidence takes the minimum across the required fields, "
                "so one clamp puts the line below auto_accept_min."
            ),
            "auto_accept_min": str(settings.confidence.auto_accept_min),
            "disagreements": [
                {"quote_id": quote.quote_id, "line_index": index, "field": name}
                for quote in corpus.quotes
                for index, name in quote.disagreements
            ],
        },
        "cost": {
            "total_usd": str(corpus.cost_usd),
            "per_quote_usd": str(
                (corpus.cost_usd / Decimal(checked)).quantize(Decimal("0.000001"))
                if checked
                else Decimal("0")
            ),
            "projected_full_train_split_usd": str(
                (corpus.cost_usd / Decimal(checked) * Decimal(quotes_in_split)).quantize(
                    Decimal("0.0001")
                )
                if checked
                else Decimal("0")
            ),
        },
        "configuration": {
            "consensus_model": settings.llm.models["consensus"],
            "consensus_effort": settings.llm.effort["consensus"],
            "consensus_fields": list(settings.confidence.consensus_fields),
            "auto_accept_min": str(settings.confidence.auto_accept_min),
        },
    }


def format_summary(corpus: Corpus, *, quotes_in_split: int) -> str:
    checked = len(corpus.quotes)
    decided = corpus.agreed + corpus.disagreed
    per_quote = corpus.cost_usd / Decimal(checked) if checked else Decimal("0")
    return "\n".join(
        [
            "",
            f"SUBSET               {checked} of {quotes_in_split} train quotes "
            f"— NOT the whole split",
            f"lines                {corpus.lines}",
            f"field comparisons    {corpus.comparisons} "
            f"(agreed {corpus.agreed}, disagreed {corpus.disagreed}, "
            f"unavailable {corpus.unavailable})",
            f"disagreement rate    {corpus.disagreement_rate} "
            f"({corpus.disagreed} of {decided} decided comparisons)",
            f"lines clamped 0.40   {corpus.clamped_lines}",
            f"cost                 ${corpus.cost_usd} total, ${per_quote:.6f} per quote",
            f"full-split estimate  ${per_quote * Decimal(quotes_in_split):.4f} "
            f"for all {quotes_in_split} — not spent",
        ]
    )


# -------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--split", choices=("train", "holdout"), default="train")
    parser.add_argument(
        "--limit", type=int, default=20, help="how many quotes of the subset to check"
    )
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="never construct a recording client; report fixture misses instead",
    )
    parser.add_argument(
        "--max-spend",
        type=Decimal,
        default=DEFAULT_MAX_SPEND_USD,
        help="this run's own ceiling in USD, checked before every dispatch",
    )
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument("--commit", action="store_true", help="write the baseline (train only)")
    parser.add_argument("--dry-run", action="store_true", help="list the work and exit")
    return parser


def build_client(settings: Settings, *, replay_only: bool, max_spend: Decimal) -> ReplayOrRecord:
    """Replay-first, and a recorder only when ``llm.mode`` actually says ``record``.

    Reading the mode rather than forcing it is deliberate: the difference between
    a free run and a billed one is then a variable the operator set on purpose,
    not a flag they forgot.
    """
    replay = cast(
        OptionalEffortClient,
        build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})),
    )
    recorder: OptionalEffortClient | None = None
    if not replay_only and settings.llm.mode != "replay":
        recorder = cast(OptionalEffortClient, build_llm_client(settings))
    return ReplayOrRecord(replay, recorder, max_spend=max_spend)


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    try:
        ensure_recordable(args.split)
    except HoldoutRefusedError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    settings = load_settings(config_file=CONFIG_FILE)
    all_quotes = load_split(args.split)
    quotes = all_quotes[args.offset :]
    if args.limit is not None:
        quotes = quotes[: args.limit]
    if not quotes:
        print(f"nothing to do: no {args.split} quotes selected", file=out)
        return 1

    predictions = load_predictions(PREDICTIONS_DIR / f"{args.split}.json")

    if args.dry_run:
        print(
            f"{len(quotes)} of {len(all_quotes)} {args.split} quotes; "
            f"first={quotes[0]['path']} last={quotes[-1]['path']}",
            file=out,
        )
        return 0

    client = build_client(settings, replay_only=args.replay_only, max_spend=args.max_spend)
    if client.will_dispatch:
        print(
            f"[record_consensus] llm.mode is {settings.llm.mode!r}: every fixture miss will "
            f"DISPATCH AND BILL. Run ceiling ${args.max_spend}. Use --replay-only to be sure.",
            file=sys.stderr,
        )

    service = ConsensusService(client, settings=settings)
    corpus = Corpus()
    unrecorded: list[str] = []

    for quote in quotes:
        quote_id = str(quote["quote_id"])
        path = str(quote["path"])
        document = predictions.get(quote_id)
        if document is None:
            print(f"{path:<24} NO PREDICTION — extraction has not been recorded", file=out)
            continue
        raw = ingest(CORPUS_ROOT / path)
        try:
            report = await service.check(raw.text, document)
        except ReplayMissError:
            unrecorded.append(path)
            print(f"{path:<24} NO FIXTURE", file=out, flush=True)
            continue
        except SpendCeilingReachedError as error:
            print(f"\nstopped: {error}", file=sys.stderr)
            break
        scored = score_quote(quote_id, path, report)
        corpus.quotes.append(scored)
        print(
            f"{path:<24} lines {scored.lines:>2} "
            f"agreed {scored.agreed:>2} disagreed {scored.disagreed:>2} "
            f"unavailable {scored.unavailable:>2} cost ${scored.cost_usd:.4f}",
            file=out,
            flush=True,
        )

    print(format_summary(corpus, quotes_in_split=len(all_quotes)), file=out)
    print(
        f"\nreplayed {client.replayed} calls | recorded {client.recorded} calls | "
        f"this run spent ${client.spent:.6f} of the ${args.max_spend} run ceiling",
        file=out,
    )
    if unrecorded:
        print(f"{len(unrecorded)} quote(s) have no fixture and were skipped.", file=out)

    if args.commit:
        if not corpus.quotes:
            print("error: refusing to write a baseline with no quotes in it", file=sys.stderr)
            return 2
        if unrecorded:
            print(
                "error: refusing to commit a baseline with unrecorded quotes in the subset; "
                "the file would describe a run nobody can reproduce",
                file=sys.stderr,
            )
            return 2
        document_out = baseline_document(
            corpus, split=args.split, quotes_in_split=len(all_quotes), settings=settings
        )
        args.baseline.parent.mkdir(parents=True, exist_ok=True)
        args.baseline.write_text(
            json.dumps(document_out, indent=2, sort_keys=False) + "\n", encoding="utf-8"
        )
        print(f"wrote {args.baseline}", file=out)

    return 0 if corpus.quotes else 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

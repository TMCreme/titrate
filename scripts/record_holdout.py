#!/usr/bin/env python3
"""Extract the holdout split — once, under a per-quote budget guard.

plan.md Chunk L1. The holdout is the project's one honest measurement: 30
quotations that have never been extracted, never inspected and never tuned
against. There is no second copy and, by the time this runs, no budget for a
retry. Everything in this module exists because of that.

**Why this is not just ``record_extraction.py --split holdout``.**
``record_extraction`` walks a split in path order and dispatches every quote,
relying on ``infra.llm.budget`` to refuse a call that would cross the ceiling.
That guard is correct but blunt in two ways that matter here:

* its pre-dispatch estimate for ``extraction`` is 4,000/1,000 tokens ≈ $0.045,
  while the measured mean over the 90 committed train fixtures is $0.0622 and
  the most expensive is $0.0907. The estimate is *below* the truth, so it stops
  the run later than the money actually runs out;
* it stops the run at whatever quote happens to be next in path order, which on
  this split means paying for a shortfall in six-line quotes.

The holdout does not fit. Measured, before anything was dispatched: 30 quotes,
120 lines, projected $2.0011 of extraction against $1.974955 remaining. The
$1.89 reserved for this run in AGENT_CONTRACT §3.1 was 30 × the *train* mean,
and the holdout carries 4.00 lines per quote against the train split's 3.57 —
extraction cost is dominated by output tokens and output tokens scale with
lines. So a choice about what to drop had to be made, and it is made here
rather than by the order of the manifest:

**Quotes are dispatched most-expensive-first, so that a shortfall is paid for
in the fewest possible lines.** Two one-line quotes are worth 2 of 120 lines;
two six-line quotes would be worth 12. The per-field accuracy that spec §10.2
leads with is line-weighted, so this maximises the sample it is measured over.

That ordering is a cost-driven choice and it is not free of bias, so the bias
is stated rather than buried: on the train split the one-line quotes score
*below* the rest (aggregate precision 0.885 vs 0.918), so dropping one-line
quotes flatters the holdout result — by about 0.06 points of a percent at two
lines out of 120, but in the flattering direction. ``docs/HOLDOUT.md`` carries
the arithmetic and the sensitivity check.

**The guard.** Before every quote, the live ledger is re-read and the quote is
dispatched only if *both* of these hold:

1. ``spent + predicted_cost + MARGIN_USD <= ceiling`` — the run's own guard,
   using a cost model fitted at run time to the 90 committed train fixtures;
2. ``spent + estimate_cost("extraction") <= ceiling`` — the exact condition
   ``BudgetedLLMClient`` will apply a moment later, pre-checked so the run skips
   cleanly instead of unwinding out of a ``BudgetExceeded``.

Neither is loosened and the ceiling is never raised. ``MARGIN_USD`` is the
largest single-quote residual the fitted model showed on the train split, so
the guard is safe against the worst per-quote error that has ever been
observed — and because condition 1 reads *actual* spend from the ledger rather
than accumulating predictions, errors do not compound across the run.

Usage::

    # free, dispatches nothing, prints the plan and the projection
    python scripts/record_holdout.py --dry-run

    # spends money, once
    LLM__MODE=record python scripts/record_holdout.py

    python -m eval.score_extraction --split holdout --allow-partial

``DATABASE__URL`` must be set — settings are validated as a whole — but nothing
here touches the database.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path
from typing import Any, TextIO, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
for _extra in (REPO_ROOT / "src", REPO_ROOT / "scripts"):
    if str(_extra) not in sys.path:
        sys.path.insert(0, str(_extra))

from record_extraction import (  # noqa: E402
    CONFIG_FILE,
    CORPUS_ROOT,
    PREDICTIONS_DIR,
    OptionalEffortClient,
    ReplayOrRecord,
    SchemaTooComplexError,
    load_split,
    predictions_document,
    preflight_schema,
)
from titrate.domain.schemas import QuoteDocument  # noqa: E402
from titrate.enrichment.extraction.prompts import (  # noqa: E402
    SYSTEM_PROMPT,
    build_extraction_prompt,
)
from titrate.enrichment.extraction.service import ExtractionService, _prompt_context  # noqa: E402
from titrate.enrichment.ingestion.service import ingest  # noqa: E402
from titrate.infra.config import load_settings  # noqa: E402
from titrate.infra.llm.budget import (  # noqa: E402
    BudgetExceeded,
    BudgetLedger,
    estimate_cost,
    resolve_budget,
)
from titrate.infra.llm.factory import build_llm_client  # noqa: E402
from titrate.infra.llm.pricing import compute_cost  # noqa: E402

FIXTURES_DIR = REPO_ROOT / "fixtures" / "llm" / "extraction"

#: The largest single-quote error the fitted model showed over the 90 committed
#: train fixtures ($0.01007, rounded up). The guard reads actual spend from the
#: ledger before every quote, so this covers one quote's error rather than the
#: run's — which is why a p100 figure is affordable here.
MARGIN_USD = Decimal("0.011")

_CENT = Decimal("0.000001")


def _round(value: Decimal) -> Decimal:
    return value.quantize(_CENT, rounding=ROUND_HALF_UP)


@dataclass(frozen=True)
class CostModel:
    """Extraction cost as a function of prompt characters and line count.

    Fitted rather than assumed. Both relationships are close to exact because
    both sides of the call are mechanical: the prompt is the document plus a
    fixed preamble, and the response is one JSON object per line in a schema
    with no free prose in it.
    """

    prompt_intercept: float
    prompt_per_char: float
    completion_intercept: float
    completion_per_line: float
    model_id: str
    fitted_on: int

    def predict(self, *, chars: int, lines: int) -> tuple[int, int, Decimal]:
        prompt = round(self.prompt_intercept + self.prompt_per_char * chars)
        completion = round(self.completion_intercept + self.completion_per_line * lines)
        return prompt, completion, compute_cost(self.model_id, prompt, completion)


def _least_squares(points: Sequence[tuple[float, float]]) -> tuple[float, float]:
    n = len(points)
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    slope = (n * sxy - sx * sy) / (n * sxx - sx * sx)
    return (sy - slope * sx) / n, slope


def _fixture_calls() -> dict[str, tuple[dict[str, Any], int]]:
    """Committed extraction fixtures, keyed by the user prompt that produced them.

    Keying on the prompt rather than on the request hash means the fit is
    computed from exactly the calls a re-run would replay, with no second
    implementation of the hashing rule to drift.
    """
    calls: dict[str, tuple[dict[str, Any], int]] = {}
    for path in sorted(FIXTURES_DIR.glob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        if payload["request"]["purpose"] != "extraction":
            continue
        parsed = None
        for block in payload["response"]["raw"].get("content", ()):
            if isinstance(block, dict) and block.get("parsed_output"):
                parsed = block["parsed_output"]
        if parsed is None:
            continue
        calls[payload["request"]["user"]] = (payload["response"]["call"], len(parsed["lines"]))
    return calls


@dataclass(frozen=True)
class Planned:
    """One holdout quote, priced but not yet dispatched."""

    quote_id: str
    path: str
    chars: int
    lines: int
    prompt_tokens: int
    completion_tokens: int
    predicted_usd: Decimal
    record: dict[str, Any]


def prompt_chars(quote: dict[str, Any]) -> tuple[int, Any]:
    document = ingest(CORPUS_ROOT / str(quote["path"]))
    user = build_extraction_prompt(document.text, **_prompt_context(document))
    return len(user) + len(SYSTEM_PROMPT), document


def fit_cost_model(model_id: str) -> tuple[CostModel, list[Decimal]]:
    """Fit on the train split and return the fit plus its per-quote residuals."""
    calls = _fixture_calls()
    prompts: list[tuple[float, float]] = []
    completions: list[tuple[float, float]] = []
    matched: list[tuple[int, int, Decimal]] = []
    for quote in load_split("train"):
        chars, document = prompt_chars(quote)
        user = build_extraction_prompt(document.text, **_prompt_context(document))
        if user not in calls:
            continue
        call, model_lines = calls[user]
        prompts.append((float(chars), float(call["prompt_tokens"])))
        completions.append((float(model_lines), float(call["completion_tokens"])))
        matched.append((chars, len(quote["ground_truth"]["lines"]), Decimal(call["cost_usd"])))

    prompt_intercept, prompt_per_char = _least_squares(prompts)
    completion_intercept, completion_per_line = _least_squares(completions)
    model = CostModel(
        prompt_intercept=prompt_intercept,
        prompt_per_char=prompt_per_char,
        completion_intercept=completion_intercept,
        completion_per_line=completion_per_line,
        model_id=model_id,
        fitted_on=len(matched),
    )
    residuals = [
        actual - model.predict(chars=chars, lines=lines)[2] for chars, lines, actual in matched
    ]
    return model, residuals


def plan(split: str, model: CostModel) -> list[Planned]:
    """Every quote of ``split``, priced, most expensive first.

    Ties break on the quote path so the order is a property of the corpus rather
    than of dictionary iteration — two runs must plan the same run.
    """
    planned: list[Planned] = []
    for quote in load_split(split):
        chars, _document = prompt_chars(quote)
        lines = len(quote["ground_truth"]["lines"])
        prompt_tokens, completion_tokens, cost = model.predict(chars=chars, lines=lines)
        planned.append(
            Planned(
                quote_id=str(quote["quote_id"]),
                path=str(quote["path"]),
                chars=chars,
                lines=lines,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                predicted_usd=cost,
                record=quote,
            )
        )
    return sorted(planned, key=lambda item: (-item.predicted_usd, item.path))


def affordable(
    ledger: BudgetLedger, ceiling: Decimal, item: Planned, model_id: str
) -> tuple[bool, str]:
    """Both guards, evaluated against the live ledger. Never loosened."""
    spent = ledger.spent()
    projected = spent + item.predicted_usd + MARGIN_USD
    if projected > ceiling:
        return False, (
            f"own guard: ${spent} spent + ${_round(item.predicted_usd)} predicted "
            f"+ ${MARGIN_USD} margin = ${_round(projected)} > ${ceiling}"
        )
    conservative = spent + estimate_cost("extraction", model_id)
    if conservative > ceiling:
        return False, (
            f"infra.llm.budget would refuse this call: ${spent} spent + "
            f"${estimate_cost('extraction', model_id)} pre-dispatch estimate = "
            f"${_round(conservative)} > ${ceiling}"
        )
    return True, ""


def _summarise(label: str, values: Iterable[Decimal]) -> str:
    ordered = sorted(values)
    if not ordered:
        return f"{label}: none"
    return (
        f"{label}: n={len(ordered)} min={_round(ordered[0])} "
        f"p50={_round(ordered[len(ordered) // 2])} max={_round(ordered[-1])}"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--split", choices=("train", "holdout"), default="holdout")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="price the split and print the plan; construct no recording client",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="where to write the extracted documents (default eval/predictions/<split>.json)",
    )
    return parser


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    settings = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    model_id = settings.llm.models["extraction"]
    ledger_path, ceiling = resolve_budget(settings)
    ledger = BudgetLedger(ledger_path, ceiling_usd=ceiling)

    model, residuals = fit_cost_model(model_id)
    items = plan(args.split, model)

    opening = ledger.spent()
    print(
        f"ledger {ledger_path}\n"
        f"ceiling ${ceiling}   spent ${opening}   remaining ${ceiling - opening}\n"
        f"cost model fitted on {model.fitted_on} committed train fixtures:\n"
        f"  prompt_tokens     = {model.prompt_intercept:.1f} "
        f"+ {model.prompt_per_char:.5f} x prompt chars\n"
        f"  completion_tokens = {model.completion_intercept:.1f} "
        f"+ {model.completion_per_line:.1f} x lines\n"
        f"  {_summarise('train residual', residuals)}  "
        f"total ${_round(sum(residuals, Decimal('0')))}\n"
        f"  guard margin ${MARGIN_USD} per quote",
        file=out,
    )

    projected = sum((item.predicted_usd for item in items), Decimal("0"))
    lines = sum(item.lines for item in items)
    print(
        f"\n{args.split}: {len(items)} quotes, {lines} lines "
        f"({lines / len(items):.2f} per quote)\n"
        f"projected extraction cost ${_round(projected)} "
        f"against ${ceiling - opening} remaining "
        f"-> {'FITS' if projected <= ceiling - opening else 'DOES NOT FIT'}",
        file=out,
    )

    if args.dry_run:
        print("\ndispatch order (most expensive first):", file=out)
        running = opening
        for index, item in enumerate(items, start=1):
            ok, why = (
                (True, "")
                if running + item.predicted_usd + MARGIN_USD <= ceiling
                and running + estimate_cost("extraction", model_id) <= ceiling
                else (False, "would be skipped")
            )
            if ok:
                running += item.predicted_usd
            print(
                f"  {index:>2}. {item.path:<24} lines {item.lines} "
                f"pt {item.prompt_tokens:>5} ct {item.completion_tokens:>5} "
                f"${_round(item.predicted_usd)}  "
                f"{'DISPATCH  cum $' + str(_round(running)) if ok else 'SKIP      ' + why}",
                file=out,
            )
        print(
            f"\nplan: {sum(1 for _ in items)} priced, "
            f"projected final ledger ${_round(running)} of ${ceiling}",
            file=out,
        )
        return 0

    try:
        preflight_schema()
    except SchemaTooComplexError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    if args.split == "holdout":
        print(
            "\nWARNING: this extracts the holdout. It is the project's one honest "
            "measurement and it is spent exactly once.",
            file=sys.stderr,
        )

    replay = cast(OptionalEffortClient, build_llm_client(settings))
    recorder = cast(
        OptionalEffortClient,
        build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "record"})),
    )
    client = ReplayOrRecord(replay, recorder)
    service = ExtractionService(client)

    results: list[tuple[str, QuoteDocument]] = []
    skipped: list[tuple[Planned, str]] = []
    failed: list[tuple[Planned, str]] = []
    destination = args.predictions or PREDICTIONS_DIR / f"{args.split}.json"

    def flush_predictions() -> None:
        """Rewrite the predictions file after every success.

        Money already spent must survive whatever goes wrong on the next quote.
        The file is written from scratch each time and is sorted by quote id, so
        an interrupted run leaves a valid partial file rather than a truncated
        one, and a completed run leaves exactly what a single write would have.
        """
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(predictions_document(results), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    print("", file=out)
    # Strictly sequential. Concurrency would have several quotes in flight
    # against one ledger read, which is precisely the check this run depends on.
    for index, item in enumerate(items, start=1):
        ok, why = affordable(ledger, ceiling, item, model_id)
        if not ok:
            skipped.append((item, why))
            print(f"{index:>2}. {item.path:<24} SKIPPED — {why}", file=out, flush=True)
            continue
        document = ingest(CORPUS_ROOT / item.path)
        try:
            outcome = await service.extract(document)
        except BudgetExceeded as error:
            failed.append((item, str(error)))
            print(f"{index:>2}. {item.path:<24} REFUSED — {error}", file=out, flush=True)
            continue
        except Exception as error:  # noqa: BLE001 - one bad quote must not void 27 paid ones
            failed.append((item, f"{type(error).__name__}: {error}"))
            print(
                f"{index:>2}. {item.path:<24} ERROR — {type(error).__name__}: {error}",
                file=out,
                flush=True,
            )
            continue
        results.append((item.quote_id, outcome.document))
        flush_predictions()
        flag = (
            "FAILED-TWICE"
            if outcome.failed_after_repair
            else ("REPAIRED" if outcome.repaired else "")
        )
        print(
            f"{index:>2}. {item.path:<24} lines {len(outcome.document.lines)}/{item.lines} "
            f"predicted ${_round(item.predicted_usd)} actual ${_round(outcome.cost_usd)} "
            f"gaps {len(outcome.provenance_gaps)} ledger ${ledger.spent()} {flag}",
            file=out,
            flush=True,
        )

    closing = ledger.spent()
    print(
        f"\n{len(results)}/{len(items)} extracted | {len(skipped)} skipped for budget | "
        f"{len(failed)} refused | replayed {client.replayed} | recorded {client.recorded}\n"
        f"ledger ${opening} -> ${closing} (this run ${_round(closing - opening)}), "
        f"${ceiling - closing} left of ${ceiling}",
        file=out,
    )
    if skipped:
        print(
            "not extracted, and this is a measurement gap rather than a result: "
            + ", ".join(item.path for item, _ in skipped),
            file=out,
        )

    if results:
        flush_predictions()
        print(f"predictions -> {destination}", file=out)
        print(
            f"score it with: python -m eval.score_extraction --split {args.split}"
            + (" --allow-partial" if skipped or failed else ""),
            file=out,
        )
    else:
        print("nothing extracted, so no predictions file was written", file=out)

    # A run that could not afford the whole split is not a successful run, and
    # the exit code has to say so or a wrapper will treat the gap as a result.
    return 0 if not skipped and not failed else 2


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":
    raise SystemExit(main())

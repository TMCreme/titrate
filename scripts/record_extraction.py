#!/usr/bin/env python3
"""Extract the corpus and, on a fixture miss, record it — then write predictions.

This is the one command between a funded API key and the committed extraction
baseline. It does three things in order, for every quote in a split:

1. ingest the document (``enrichment.ingestion.service.ingest``),
2. extract it (``ExtractionService``), serving every model call from the
   committed fixtures first and dispatching to the provider **only on a miss**,
3. write the resulting ``QuoteDocument`` to ``eval/predictions/<split>.json``,
   which is exactly what ``python -m eval.score_extraction`` reads.

**Replay-or-record is the point, not an optimisation.** A pass over 90 quotes
costs real money against a $10 lifetime ceiling; an interruption at quote 80
must not re-buy the first 79. Every call that already has a fixture is free, so
re-running after a failure costs only what was never recorded.

Usage::

    # free: shows how many calls would have to be paid for
    python scripts/record_extraction.py --replay-only

    # spends money — only with a task that says so, and check `make cost` first
    LLM__MODE=record python scripts/record_extraction.py

    python -m eval.score_extraction --split train --commit

``DATABASE__URL`` must be set, as it must for alembic: settings are validated as
a whole and the URL is deliberately required rather than defaulted. Nothing here
touches the database — the pipeline that persists quotes is
``enrichment.pipeline``, not this script.

``--replay-only`` never constructs a recording client, so it cannot open a
socket even with a key in the environment. Recording writes to the ledger at
``fixtures/llm/.ledger.json``, and ``infra.llm.budget`` refuses a call that
would take lifetime spend past the ceiling *before* it is dispatched.

The holdout is allowed but shouted about: it is the project's one honest
measurement (spec §11) and extracting it spends it.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any, Protocol, TextIO, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    # Run straight from a checkout, without an editable install.
    sys.path.insert(0, str(REPO_ROOT / "src"))

from pydantic import BaseModel  # noqa: E402

from titrate.domain.schemas import QuoteDocument  # noqa: E402
from titrate.enrichment.extraction.schema import RawExtraction  # noqa: E402
from titrate.enrichment.extraction.service import ExtractionOutcome, ExtractionService  # noqa: E402
from titrate.enrichment.ingestion.service import ingest  # noqa: E402
from titrate.infra.config import load_settings  # noqa: E402
from titrate.infra.llm.base import (  # noqa: E402
    Effort,
    Purpose,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.errors import ReplayMissError  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402

CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
CORPUS_ROOT = REPO_ROOT / "fixtures" / "quotes"
PREDICTIONS_DIR = REPO_ROOT / "eval" / "predictions"


class OptionalEffortClient(Protocol):
    """What every concrete client actually accepts.

    Seam I2 declares ``effort: Effort = "low"``, but the adapter, the recorder
    and the replay client all take ``Effort | None = None`` — and the ``None``
    is load-bearing: it means "resolve from config", which is how the repair
    call gets ``medium`` while the first attempt gets ``low``. Passing a
    literal default instead would silently change the resolved effort, the
    request hash, and therefore which fixture a call lands on.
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


class ReplayOrRecord:
    """Serve from the fixtures; dispatch — and pay — only on a miss.

    Implements seam I2's :class:`LLMClient` by delegation rather than by
    subclassing either client, because the two are constructed from different
    settings and neither knows about the other.
    """

    def __init__(self, replay: OptionalEffortClient, recorder: OptionalEffortClient | None) -> None:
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
            recorded = await self._recorder.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
            self.recorded += 1
            return recorded
        self.replayed += 1
        return result

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        raise AssertionError("extraction never calls text(); this would be a silent cost")


class SchemaTooComplexError(RuntimeError):
    """Raised by :func:`preflight_schema` before any call is dispatched."""


def preflight_schema(schema: type[BaseModel] = RawExtraction) -> None:
    """Refuse to start a pass whose schema the provider will reject.

    ``claude-opus-5`` answers a schema it cannot compile with
    ``400 invalid_request_error: Schema is too complex`` — and it answers it on
    the *first* call, which is the best case only by luck. The check is free and
    offline, so it runs before the split is even loaded.

    Optionality is the cost driver, not size: a property absent from ``required``
    may appear anywhere or not at all, so the constrained decoder has to admit
    every subset of every ordering. Verified against the live API — the identical
    schema with its descriptions kept verbatim compiles once every field is
    required-and-nullable.
    """
    from anthropic.lib._parse._transform import transform_schema
    from pydantic import TypeAdapter

    offenders: list[str] = []

    def walk(node: Any, path: str) -> None:
        if isinstance(node, dict):
            if node.get("type") == "object" and "properties" in node:
                optional = set(node["properties"]) - set(node.get("required", ()))
                if optional:
                    offenders.append(f"{path or '/'}: {sorted(optional)}")
            for key, value in node.items():
                walk(value, f"{path}/{key}")
        elif isinstance(node, list):
            for index, value in enumerate(node):
                walk(value, f"{path}/{index}")

    walk(transform_schema(TypeAdapter(schema).json_schema()), "")

    if offenders:
        raise SchemaTooComplexError(
            f"{schema.__name__} leaves properties out of `required`, which the "
            "structured-output API rejects as too complex before generating a "
            "token. Nothing was dispatched and nothing was spent.\n  "
            + "\n  ".join(offenders)
            + "\nMake each field required-and-nullable (drop the default, keep "
            "the `| None`): absent and null already mean the same thing here."
        )


def load_split(split: str) -> tuple[dict[str, Any], ...]:
    """The manifest records for one split, in a stable order."""
    manifest = json.loads((CORPUS_ROOT / "manifest.json").read_text(encoding="utf-8"))
    quotes = [quote for quote in manifest["quotes"] if quote["split"] == split]
    return tuple(sorted(quotes, key=lambda quote: str(quote["path"])))


def predictions_document(results: Sequence[tuple[str, QuoteDocument]]) -> dict[str, Any]:
    """The shape ``eval.score_extraction`` parses.

    Sorted by quote id and carrying no timestamp, so the file changes when the
    extractions change and at no other time.
    """
    return {
        "predictions": {
            quote_id: document.model_dump(mode="json")
            for quote_id, document in sorted(results, key=lambda item: item[0])
        }
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--split", choices=("train", "holdout"), default="train")
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="never construct a recording client; report fixture misses instead",
    )
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument(
        "--concurrency",
        type=int,
        default=1,
        help="quotes in flight at once; the ledger is file-locked, so >1 is safe",
    )
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="where to write the extracted documents (default eval/predictions/<split>.json)",
    )
    parser.add_argument("--dry-run", action="store_true", help="list the work and exit")
    return parser


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    # Free, offline, and first: a schema the provider refuses fails every call
    # of the pass, and finding that out on call one is luck rather than design.
    if not args.replay_only:
        try:
            preflight_schema()
        except SchemaTooComplexError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2

    quotes = load_split(args.split)[args.offset :]
    if args.limit is not None:
        quotes = quotes[: args.limit]
    if not quotes:
        print(f"nothing to do: no {args.split} quotes selected", file=out)
        return 1

    if args.split == "holdout":
        print(
            "WARNING: the holdout is the project's one honest measurement (spec §11). "
            "Extracting it spends it.",
            file=sys.stderr,
        )

    if args.dry_run:
        print(f"{len(quotes)} {args.split} quote(s); first={quotes[0]['path']}", file=out)
        return 0

    replay = cast(
        OptionalEffortClient,
        build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})),
    )
    recorder: OptionalEffortClient | None = (
        None
        if args.replay_only
        else cast(
            OptionalEffortClient,
            build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "record"})),
        )
    )
    client = ReplayOrRecord(replay, recorder)
    service = ExtractionService(client)

    semaphore = asyncio.Semaphore(max(1, args.concurrency))
    results: list[tuple[str, QuoteDocument]] = []
    outcomes: list[ExtractionOutcome] = []
    unrecorded: list[str] = []

    async def one(quote: dict[str, Any]) -> None:
        path = str(quote["path"])
        async with semaphore:
            document = ingest(CORPUS_ROOT / path)
            try:
                outcome = await service.extract(document)
            except ReplayMissError:
                unrecorded.append(path)
                print(f"{path:<24} NO FIXTURE", file=out, flush=True)
                return
        results.append((str(quote["quote_id"]), outcome.document))
        outcomes.append(outcome)
        truth_lines = len(quote["ground_truth"]["lines"])
        flag = (
            "FAILED-TWICE"
            if outcome.failed_after_repair
            else ("REPAIRED" if outcome.repaired else "")
        )
        print(
            f"{path:<24} lines {len(outcome.document.lines)}/{truth_lines} "
            f"cost ${outcome.cost_usd:.4f} gaps {len(outcome.provenance_gaps)} {flag}",
            file=out,
            flush=True,
        )

    await asyncio.gather(*(one(quote) for quote in quotes))

    spent = sum((outcome.cost_usd for outcome in outcomes), Decimal("0"))
    print(
        f"\n{len(results)}/{len(quotes)} extracted | replayed {client.replayed} calls | "
        f"recorded {client.recorded} calls | this run cost ${spent:.4f}",
        file=out,
    )
    if unrecorded:
        print(
            f"{len(unrecorded)} quote(s) have no fixture and were skipped: {unrecorded[:5]}"
            + (" ..." if len(unrecorded) > 5 else ""),
            file=out,
        )

    if results:
        destination = args.predictions or PREDICTIONS_DIR / f"{args.split}.json"
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(predictions_document(results), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        print(f"predictions -> {destination}", file=out)
    else:
        # An empty predictions file scores as "everything missed", which is a
        # measurement nobody made. Nothing extracted means nothing written.
        print("nothing extracted, so no predictions file was written", file=out)
    print("`python scripts/show_cost.py` for the burn-down against the ceiling.", file=out)

    # A partial pass must not look like a successful one: the scorer refuses to
    # commit a baseline it cannot score every quote of, and so does this.
    return 0 if not unrecorded else 2


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":
    raise SystemExit(main())

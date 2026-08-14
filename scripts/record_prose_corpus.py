#!/usr/bin/env python3
"""Record model-written prose for the 120-quote corpus, then rebuild it in replay.

The committed corpus is template-rendered (Wave 2). This script is the one
command that turns it into model-written prose without moving a single fact:
the ground truth is planned first and never re-drawn, so quote ids, planted
anomalies, the 90/30 split and the frozen holdout digest are identical before
and after — only the wording of the documents changes.

Three phases, in order:

* **A — attempt 1** for every quote, concurrently. Each rendering is audited by
  :func:`~titrate.simulation.rendering.audit_delivered`, which checks in both
  directions: every fact the record states must appear verbatim, and no number,
  currency or incoterm that is *not* a fact may appear at all. It audits the
  document *as delivered* — through the PDF page or past the mail envelope —
  because that is the only text an extractor ever sees, and it is the same
  function phase C's ladder uses, so phase A cannot approve what phase C rejects.
* **B — attempt 2** for whatever failed the audit. A different prompt, so a
  genuinely separate fixture rather than a second charge for the same one.
* **C — rebuild** the corpus in pure replay through
  :class:`~titrate.simulation.rendering.AuditedProseRenderer`, which re-walks
  the same escalation ladder from the recorded responses and therefore lands on
  the same bytes. Only ``--write`` actually overwrites ``fixtures/quotes/``.

A fixture already on disk is never re-dispatched: the recording client skips the
*write* on a second recording but still pays for the call, so this script checks
the fixture store itself before deciding to spend.

Usage::

    # free: audits whatever fixtures already exist
    python scripts/record_prose_corpus.py --dry-run

    # spends money — only with a task that says so, and check `make cost` first
    python scripts/record_prose_corpus.py --write

Rewriting the corpus rewrites 120 committed documents and 120 manifest hashes.
The holdout digest must come out unchanged; the suite asserts that, and so does
phase C's own summary.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol, TextIO, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    # Run straight from a checkout, without an editable install.
    sys.path.insert(0, str(REPO_ROOT / "src"))

from titrate.infra.config import Settings, load_settings  # noqa: E402
from titrate.infra.llm.base import (  # noqa: E402
    Effort,
    Purpose,
    StructuredResult,
    TextResult,
    resolve_model_and_effort,
)
from titrate.infra.llm.factory import build_llm_client  # noqa: E402
from titrate.infra.llm.hashing import request_hash  # noqa: E402
from titrate.infra.llm.recording import fixture_path  # noqa: E402
from titrate.infra.llm.replay import ReplayLLMClient  # noqa: E402
from titrate.simulation.generator import (  # noqa: E402
    GroundTruthQuote,
    build_corpus,
    plan_corpus,
    write_corpus,
)
from titrate.simulation.rendering import (  # noqa: E402
    AuditedProseRenderer,
    AuditFinding,
    LLMRenderer,
    audit_delivered,
)

CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
FIXTURES_DIR = REPO_ROOT / "fixtures" / "llm"


class TextClient(Protocol):
    """What the concrete clients actually accept for ``text``.

    Seam I2 declares ``effort: Effort = "low"``; the adapter, the recorder and
    the replay client all take ``Effort | None = None``, and the ``None`` is
    load-bearing — it means "resolve from config", which is what routes
    ``generation`` to its configured model and effort.
    """

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult: ...


class RecordIfMissing:
    """Replay when the fixture is on disk, record when it is not.

    The check is on the request hash rather than on a caught miss, because the
    recording client would happily pay for a call whose fixture already exists.
    """

    def __init__(self, settings: Settings, fixtures_dir: Path, *, record: bool) -> None:
        self._settings = settings
        self._dir = fixtures_dir
        self._replay = ReplayLLMClient(settings=settings.llm, fixtures_dir=fixtures_dir)
        self._record: TextClient | None = (
            cast(
                TextClient,
                build_llm_client(
                    load_settings(config_file=CONFIG_FILE, llm={"mode": "record"}),
                    fixtures_dir=fixtures_dir,
                ),
            )
            if record
            else None
        )
        self.recorded = 0
        self.replayed = 0

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        raise AssertionError("the prose corpus only makes text calls")

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult:
        model_id, resolved = resolve_model_and_effort(self._settings.llm, purpose, effort)
        digest = request_hash("text", system, user, None, resolved, model_id)
        if fixture_path(self._dir, purpose, digest).exists() or self._record is None:
            self.replayed += 1
            return await self._replay.text(system=system, user=user, effort=effort, purpose=purpose)
        self.recorded += 1
        return await self._record.text(system=system, user=user, effort=effort, purpose=purpose)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--limit", type=int, default=0, help="only the first N quotes")
    parser.add_argument(
        "--only",
        default="",
        help=(
            "comma-separated corpus indices, e.g. --only 50. Phases A and B then "
            "touch nothing else: a fixture already paid for is never re-bought, and "
            "re-rendering the other 119 quotes would buy a second copy of a corpus "
            "that is already on disk."
        ),
    )
    parser.add_argument("--concurrency", type=int, default=6)
    parser.add_argument(
        "--write",
        action="store_true",
        help="phase C: overwrite fixtures/quotes/ from the recorded prose",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="never record; audit only the fixtures already on disk",
    )
    return parser


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    settings = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    client = RecordIfMissing(settings, FIXTURES_DIR, record=not args.dry_run)
    renderer = LLMRenderer(client)

    quotes = plan_corpus()
    if args.only:
        wanted = {int(token) for token in args.only.split(",") if token.strip()}
        quotes = tuple(quote for quote in quotes if quote.index in wanted)
        if len(quotes) != len(wanted):
            print(f"error: no such corpus index in {sorted(wanted)}", file=out)
            return 2
    if args.limit:
        quotes = quotes[: args.limit]
    semaphore = asyncio.Semaphore(max(1, args.concurrency))

    async def attempt(
        truth: GroundTruthQuote, number: int
    ) -> tuple[GroundTruthQuote, tuple[AuditFinding, ...]]:
        async with semaphore:
            document = await renderer.render_attempt(truth, attempt=number)
        # `audit_delivered`, not `audit_document`: the ladder in phase C decides
        # on the delivered bytes, and a phase A that judged the prose instead
        # would record a fixture phase C then rejects.
        return truth, audit_delivered(truth, document.text)

    print(f"phase A: attempt 1 over {len(quotes)} quotes", file=out)
    first = await asyncio.gather(*(attempt(quote, 1) for quote in quotes))
    failed = [(truth, findings) for truth, findings in first if findings]
    print(f"  clean {len(quotes) - len(failed)} / {len(quotes)}", file=out)
    codes: collections.Counter[str] = collections.Counter()
    for _truth, findings in failed:
        for finding in findings:
            codes[finding.code] += 1
    if codes:
        print(f"  finding codes: {dict(codes)}", file=out)

    if failed:
        print(f"phase B: attempt 2 over {len(failed)} quotes", file=out)
        second = await asyncio.gather(*(attempt(truth, 2) for truth, _ in failed))
        still = [truth for truth, findings in second if findings]
        print(f"  clean {len(second) - len(still)} / {len(second)}", file=out)
        if still:
            print(
                f"  keeping the template rendering for: {[t.index for t in still]}",
                file=out,
            )

    print(f"calls dispatched {client.recorded} | served from fixtures {client.replayed}", file=out)

    if args.write:
        print("phase C: rebuilding the corpus in pure replay", file=out)
        replay = ReplayLLMClient(settings=settings.llm, fixtures_dir=FIXTURES_DIR)
        audited = AuditedProseRenderer(replay)
        entries = await build_corpus(renderer=audited)
        write_corpus(entries)
        outcomes = collections.Counter(audited.outcomes.values())
        print(f"  outcomes: {dict(outcomes)}", file=out)
    else:
        print("phase C skipped: pass --write to overwrite fixtures/quotes/", file=out)

    print("`python scripts/show_cost.py` for the burn-down against the ceiling.", file=out)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":
    raise SystemExit(main())

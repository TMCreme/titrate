#!/usr/bin/env python3
"""Regenerate the golden sets from the committed fixtures — plan.md Prompt 38 item 1.

    python -m eval.golden.build                # rewrite all four sets
    python -m eval.golden.build --set policy   # one of them
    python -m eval.golden.build --check        # regenerate into memory and diff

Free, offline, and **train only**. :data:`SPLIT` is a constant rather than an
argument: a golden set seeded from the holdout would be a holdout somebody had
read, and an argument that could name it is an argument someone will eventually
pass. :func:`refuse_holdout` is called on every path that touches the corpus and
``tests/eval/test_golden.py`` asserts that no committed case names a holdout
file.

The four sets and where each comes from:

``extraction``
    Every train quote in ``fixtures/quotes/manifest.json``: the source document's
    path and SHA-256, plus the manifest's own ``ground_truth`` subtree. The truth
    is copied verbatim so ``eval.score_extraction.ManifestTruthQuote`` reads it
    unchanged and the golden set is scored by the same scorer the corpus baseline
    was measured with.

``matching``
    One case per distinct *extracted* line over the train split, paired with the
    ``catalogue_key`` of the truth line it aligns to. Distinct rather than
    per-line because the corpus repeats products and a set that scored the same
    line 40 times would report the popularity of a product as if it were the
    accuracy of a tier; ``occurrences`` keeps the count that was collapsed.

``policy``
    All 256 combinations of the eight decisive flags, taken from
    ``tests/decision/test_policy.py`` — the same ``Flags`` and the same
    ``oracle``, imported rather than restated, because a second copy of the
    precedence table is a second thing that can be wrong. The expected action is
    the **oracle's**, never ``select_action``'s: a golden set generated from the
    implementation records what the code does, which is worth nothing.

``conversations``
    The seven committed recordings, copied in. The copy is deliberate — see
    :class:`eval.golden.ConversationCase`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections.abc import Mapping, Sequence
from dataclasses import fields as dataclass_fields
from datetime import datetime
from pathlib import Path
from typing import Any, Final, TextIO

REPO_ROOT: Final = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:  # run straight from a checkout
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from eval.golden import (  # noqa: E402
    CASES_FILENAME,
    CORPUS_ROOT,
    FIXTURE_VERSION,
    GOLDEN_ROOT,
    SET_NAMES,
    set_dir,
)
from eval.golden.codec import action_to_dict, state_to_dict  # noqa: E402
from titrate.decision.agent_types import Accept, Action, Chase, Escalate  # noqa: E402
from titrate.simulation.messages import SupplierReply  # noqa: E402
from titrate.simulation.recording import (  # noqa: E402
    DEFAULT_CONVERSATIONS_DIR,
    Conversation,
)

#: The only split a golden case may come from. Not a parameter. See the module
#: docstring; plan.md spends the holdout once, in the wave after this one.
SPLIT: Final = "train"

MANIFEST: Final = CORPUS_ROOT / "manifest.json"


class HoldoutTouchedError(RuntimeError):
    """Something tried to seed a golden case from the holdout."""


def refuse_holdout(split: str) -> None:
    if split != SPLIT:
        raise HoldoutTouchedError(
            f"refusing to seed a golden case from the {split!r} split. The golden sets are "
            f"built from {SPLIT!r} only; the holdout is extracted once, after tuning is "
            "complete, and a golden case containing it would make it unusable for ever."
        )


# --------------------------------------------------------------------- the corpus


def load_manifest() -> Sequence[Mapping[str, Any]]:
    payload = json.loads(MANIFEST.read_text(encoding="utf-8"))
    quotes: Sequence[Mapping[str, Any]] = payload["quotes"]
    return quotes


def train_quotes() -> list[Mapping[str, Any]]:
    """Train records only, in path order so a regeneration is byte-stable."""
    selected = [quote for quote in load_manifest() if quote["split"] == SPLIT]
    for quote in selected:
        refuse_holdout(str(quote["split"]))
    return sorted(selected, key=lambda quote: str(quote["path"]))


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ------------------------------------------------------------- extraction cases


def build_extraction() -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    for quote in train_quotes():
        path = str(quote["path"])
        source = CORPUS_ROOT / path
        cases.append(
            {
                "case_id": Path(path).stem,
                "quote_id": str(quote["quote_id"]),
                "source_path": path,
                # The manifest already carries a digest; recomputing it from the
                # file on disk is the point — a case pinned to a digest nobody
                # verified pins nothing.
                "source_sha256": sha256_of(source),
                "source_type": str(quote["source_type"]),
                "layout": str(quote["layout"]),
                "truth": quote["ground_truth"],
            }
        )
    return _document(
        "extraction",
        cases,
        seeded_from="fixtures/quotes/manifest.json (train split) + the source documents",
        note=(
            "The source document is referenced, not copied: it is already committed under "
            "fixtures/quotes/ and a second copy could drift from the first. source_sha256 is "
            "what makes the reference safe — a regenerated corpus fails the case instead of "
            "being scored against truth that no longer describes it."
        ),
    )


# --------------------------------------------------------------- matching cases


def build_matching() -> dict[str, Any]:
    """Distinct extracted lines over the train split, each with the key it means.

    Seeded from ``eval/predictions/train.json`` — the *extracted* documents —
    aligned to the manifest's truth lines by ``align_lines``, which is exactly
    how ``eval/score_matching.py`` decides what a predicted line was supposed to
    be. Three consequences, all of them wanted:

    * the case carries what the cascade actually sees in production;
    * the tier-4 prompts are the ones ``fixtures/llm/adjudication/`` was
      recorded against, so the golden set replays for nothing; and
    * a line the extractor invented, or one the truth has no partner for, is
      absent rather than scored against a guess.

    Lines whose aligned truth carries no ``catalogue_key`` are skipped rather
    than recorded as "should not match": the corpus plants off-catalogue
    products deliberately, but "this text resolves to nothing" is a claim about
    the catalogue's coverage, and ``eval/score_risk.py`` already measures it
    through ``PRODUCT_NOT_IN_CATALOGUE``.
    """
    from eval.score_extraction import ManifestTruthQuote, load_predictions
    from eval.scoring.extraction import DEFAULT_MIN_SIMILARITY, align_lines

    predictions = load_predictions(REPO_ROOT / "eval" / "predictions" / f"{SPLIT}.json")
    seen: dict[str, dict[str, Any]] = {}

    for quote in train_quotes():
        document = predictions.get(str(quote["quote_id"]))
        if document is None:
            continue
        truth = ManifestTruthQuote.from_dict(quote)
        alignment = align_lines(document.lines, truth.lines, min_similarity=DEFAULT_MIN_SIMILARITY)
        truth_for_predicted = {pair.predicted_index: pair.truth_index for pair in alignment.pairs}
        for index, line in enumerate(document.lines):
            truth_index = truth_for_predicted.get(index)
            if truth_index is None:
                continue
            truth_line = truth.lines[truth_index]
            if not truth_line.catalogue_key or not line.product_text:
                continue
            payload = line.model_dump(mode="json")
            # The line number and the spans identify a *position in a document*,
            # not a product, and two identical products quoted on different rows
            # would otherwise be two cases that ask the cascade the same question.
            payload["line_no"] = 1
            payload["source_spans"] = {}
            signature = json.dumps(payload, sort_keys=True) + "\x00" + truth_line.catalogue_key
            case_id = hashlib.sha256(signature.encode()).hexdigest()[:16]
            existing = seen.get(case_id)
            if existing is not None:
                existing["occurrences"] += 1
                continue
            seen[case_id] = {
                "case_id": case_id,
                "product_text": line.product_text,
                "naming_style": truth_line_naming_style(quote, truth_index),
                "line": payload,
                "catalogue_key": truth_line.catalogue_key,
                "occurrences": 1,
                "first_seen_in": str(quote["path"]),
            }

    cases = sorted(seen.values(), key=lambda case: (case["catalogue_key"], case["case_id"]))
    return _document(
        "matching",
        cases,
        seeded_from=(
            "eval/predictions/train.json (the extracted documents) aligned to "
            "fixtures/quotes/manifest.json's truth lines"
        ),
        note=(
            "catalogue_key, not a product id: catalogue_product.id is assigned at seed time and "
            "differs between databases, so the harness resolves the key against the database it "
            "is running on — the same resolution eval/score_matching.py does."
        ),
    )


def truth_line_naming_style(quote: Mapping[str, Any], truth_index: int) -> str:
    lines = quote["ground_truth"]["lines"]
    if 0 <= truth_index < len(lines):
        return str(lines[truth_index].get("naming_style", "unknown"))
    return "unknown"


# ----------------------------------------------------------------- policy cases


def build_policy() -> dict[str, Any]:
    """Every state of the 256-combination matrix, exported as a portable case.

    Imports the matrix itself — ``ALL_FLAGS`` and ``oracle`` — from the test
    module. That import direction is the right one: the test is the definition
    of the claim and this is an exporter of it. Restating the flags here would
    produce a golden set that could agree with itself while disagreeing with the
    suite.
    """
    from tests.decision.test_policy import ALL_FLAGS, NOW, Flags, oracle

    cases: list[dict[str, Any]] = []
    for index, flags in enumerate(ALL_FLAGS):
        state = flags.state()
        expected_type, expected_reason = oracle(flags)
        # Built from the ORACLE, not from select_action. The oracle is written
        # against the flag names in the test; the golden case must be able to
        # disagree with the implementation or it holds nothing down.
        expected: Action
        if expected_type is Accept:
            expected = Accept()
        elif expected_type is Chase:
            expected = Chase(state.outstanding_fields)
        else:
            assert expected_reason is not None  # the oracle pairs Escalate with a reason
            expected = Escalate(expected_reason)
        cases.append(
            {
                "case_id": f"matrix_{index:03d}",
                "label": flags.label(),
                "flags": {name: bool(getattr(flags, name)) for name in _flag_names(Flags)},
                "now": NOW.isoformat(),
                "state": state_to_dict(state),
                "expected_action": action_to_dict(expected),
            }
        )
    return _document(
        "policy",
        cases,
        seeded_from="tests/decision/test_policy.py — ALL_FLAGS and oracle, imported not restated",
        note=(
            "The expected action carries kind, reason and (for a chase) the fields, which is "
            "exactly what the matrix asserts. Escalate.detail is omitted on purpose: the "
            "findings it carries are evidence for the review UI, not part of the decision, and "
            "pinning them here would turn a rendering change into a policy regression."
        ),
    )


def _flag_names(flags_cls: type) -> tuple[str, ...]:
    return tuple(field.name for field in dataclass_fields(flags_cls))


# ---------------------------------------------------------- conversation cases


def build_conversations(*, root: Path | None = None, copy: bool = True) -> dict[str, Any]:
    source_dir = REPO_ROOT / DEFAULT_CONVERSATIONS_DIR
    target_dir = set_dir("conversations", root=root)
    target_dir.mkdir(parents=True, exist_ok=True)

    cases: list[dict[str, Any]] = []
    for path in sorted(source_dir.glob("*.json")):
        conversation = Conversation.load(path)
        if copy:
            shutil.copyfile(path, target_dir / path.name)
        replies = [
            turn.outcome for turn in conversation.turns if isinstance(turn.outcome, SupplierReply)
        ]
        cases.append(
            {
                "case_id": f"{conversation.persona.value}_{conversation.seed}",
                "persona": conversation.persona.value,
                "seed": conversation.seed,
                "filename": path.name,
                "rounds": conversation.rounds,
                "replies": len(replies),
                "silences": conversation.rounds - len(replies),
                "fields_supplied": sum(len(reply.supplied) for reply in replies),
            }
        )
    return _document(
        "conversations",
        cases,
        seeded_from="fixtures/conversations/ — the seven committed recordings, copied in",
        note=(
            "Copied rather than referenced, which is the opposite of the extraction set and for "
            "the opposite reason: a re-recording rewrites fixtures/conversations/ in place, and a "
            "harness that read the same file the system replays could never notice."
        ),
    )


# ------------------------------------------------------------------------ output


def _document(
    name: str, cases: Sequence[Mapping[str, Any]], *, seeded_from: str, note: str
) -> dict[str, Any]:
    return {
        "set": name,
        "version": FIXTURE_VERSION,
        "split": SPLIT,
        "seeded_from": seeded_from,
        "note": note,
        "count": len(cases),
        "cases": list(cases),
    }


BUILDERS: Final[Mapping[str, Any]] = {
    "extraction": build_extraction,
    "matching": build_matching,
    "policy": build_policy,
    "conversations": build_conversations,
}


def serialise(document: Mapping[str, Any]) -> str:
    """One shape, one spelling. ``default=str`` catches the Decimals the manifest
    carries as strings already and would otherwise catch nothing."""
    return json.dumps(document, indent=2, default=_json_default) + "\n"


def _json_default(value: Any) -> str:  # noqa: ANN401 - json hook
    if isinstance(value, datetime):
        return value.isoformat()
    return str(value)


def write_set(name: str, document: Mapping[str, Any], *, root: Path | None = None) -> Path:
    directory = set_dir(name, root=root)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / CASES_FILENAME
    path.write_text(serialise(document), encoding="utf-8")
    return path


def build_all(
    names: Sequence[str] = SET_NAMES, *, root: Path | None = None, write: bool = True
) -> dict[str, dict[str, Any]]:
    built: dict[str, dict[str, Any]] = {}
    for name in names:
        if name == "conversations":
            document = build_conversations(root=root, copy=write)
        else:
            document = BUILDERS[name]()
        built[name] = document
        if write:
            write_set(name, document, root=root)
    return built


# --------------------------------------------------------------------------- cli


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.golden.build",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    parser.add_argument("--set", action="append", choices=SET_NAMES, dest="sets")
    parser.add_argument(
        "--check",
        action="store_true",
        help="regenerate in memory and report which sets would change; write nothing",
    )
    parser.add_argument("--root", type=Path, default=None, help="golden root (default eval/golden)")
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout
    names = tuple(args.sets) if args.sets else SET_NAMES
    root: Path | None = args.root

    if args.check:
        stale: list[str] = []
        built = build_all(names, root=root, write=False)
        for name, document in built.items():
            path = set_dir(name, root=root) / CASES_FILENAME
            current = path.read_text(encoding="utf-8") if path.is_file() else ""
            if current != serialise(document):
                stale.append(name)
            print(
                f"{name:<14} {document['count']:>4} cases   "
                f"{'STALE' if name in stale else 'up to date'}",
                file=out,
            )
        if stale:
            print(
                f"\n{len(stale)} golden set(s) differ from the fixtures they are seeded from: "
                f"{', '.join(stale)}. Regenerate with `python -m eval.golden.build` and READ "
                "the diff before committing it.",
                file=out,
            )
            return 1
        return 0

    for name, document in build_all(names, root=root).items():
        print(f"{name:<14} {document['count']:>4} cases -> {set_dir(name, root=root)}", file=out)
    print(f"\ngolden root {root or GOLDEN_ROOT}", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())

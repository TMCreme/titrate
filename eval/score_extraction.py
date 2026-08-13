"""CLI: score an extraction run against the corpus ground truth.

    python -m eval.score_extraction --split train
    python -m eval.score_extraction --split train --commit

Predictions are read from a file, never produced here. The scorer must not be
able to influence what it is scoring, and it must stay runnable when the
extraction service is mid-rebuild: a measurement tool that only works when the
thing it measures works is not a measurement tool. The default location is
``eval/predictions/<split>.json``; the shape is

    {"predictions": {"<quote_id>": <QuoteDocument as JSON>, ...}}

and a bare ``{"<quote_id>": {...}}`` mapping or a list of
``{"quote_id": ..., "document": {...}}`` records are accepted too. ``quote_id``
is the manifest's, and every quote in the split must appear — a run that silently
scored 40 of 90 quotes would report a baseline that no later run could be
compared against. ``--allow-partial`` opts out, loudly, for development.

**The holdout is not committable.** plan.md spends it once, in Wave 8, after
tuning is finished. ``--commit`` on ``--split holdout`` is refused by the argument
handling *and* independently by :func:`write_baseline`, which is the only function
in the repository that writes ``eval/baselines/extraction.json``; there is no
code path that writes a holdout baseline.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, TextIO

from eval.scoring.extraction import (
    DEFAULT_MIN_SIMILARITY,
    NUMERIC_TOLERANCE,
    CorpusScore,
    ExtractionScore,
    ScoreTotals,
    score_extraction,
)
from titrate.domain.schemas import QuoteDocument

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS_ROOT: Final = REPO_ROOT / "fixtures" / "quotes"
DEFAULT_BASELINE_PATH: Final = REPO_ROOT / "eval" / "baselines" / "extraction.json"
PREDICTIONS_DIR: Final = REPO_ROOT / "eval" / "predictions"
MANIFEST_FILENAME: Final = "manifest.json"

SPLITS: Final[tuple[str, ...]] = ("train", "holdout")

# plan.md Prompt 15 and Chunk L: the holdout is scored once, at the end. A
# committed holdout baseline is a number someone would inevitably tune against,
# at which point the holdout has stopped being a holdout and nothing in the
# project can tell you so.
COMMITTABLE_SPLITS: Final[frozenset[str]] = frozenset({"train"})


class HoldoutCommitRefusedError(RuntimeError):
    """Raised when anything tries to commit a baseline for a non-train split."""


class IncompletePredictionsError(RuntimeError):
    """Raised when the predictions file does not cover the whole split."""


def ensure_committable(split: str) -> None:
    """The guard. Both the CLI and the writer call it; neither trusts the other."""
    if split not in COMMITTABLE_SPLITS:
        raise HoldoutCommitRefusedError(
            f"refusing to commit a baseline for the {split!r} split: the holdout is "
            "spent once, in Wave 8, after tuning is complete (plan.md Prompt 15). "
            f"Only {sorted(COMMITTABLE_SPLITS)} may be committed."
        )


# ------------------------------------------------------------ ground truth I/O


@dataclass(frozen=True)
class ManifestTruthLine:
    """A ground-truth line rebuilt from ``manifest.json``.

    Structurally a ``TruthLine``. Rebuilt rather than imported so that scoring
    needs nothing from the generator's internals — the manifest is the committed
    artefact and the only thing a later wave is allowed to depend on.
    """

    line_no: int | None
    product_text: str | None
    inn_normalised: str | None
    catalogue_inn: str | None
    catalogue_key: str | None
    strength_value: Decimal | None
    strength_unit: str | None
    dosage_form: str | None
    pack_size: int | None
    quantity: int | None
    unit_price: Decimal | None
    currency: str | None
    incoterm: str | None
    lead_time_days: int | None
    shelf_life_months: int | None
    omitted_fields: tuple[str, ...]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ManifestTruthLine:
        return cls(
            line_no=payload.get("line_no"),
            product_text=payload.get("product_text"),
            inn_normalised=payload.get("inn_normalised"),
            catalogue_inn=payload.get("catalogue_inn"),
            catalogue_key=payload.get("catalogue_key"),
            # Decimals travel through the manifest as strings precisely so they
            # survive the round trip; parsing them back as floats here would undo
            # that on the way in.
            strength_value=_decimal(payload.get("strength_value")),
            strength_unit=payload.get("strength_unit"),
            dosage_form=payload.get("dosage_form"),
            pack_size=payload.get("pack_size"),
            quantity=payload.get("quantity"),
            unit_price=_decimal(payload.get("unit_price")),
            currency=payload.get("currency"),
            incoterm=payload.get("incoterm"),
            lead_time_days=payload.get("lead_time_days"),
            shelf_life_months=payload.get("shelf_life_months"),
            omitted_fields=tuple(payload.get("omitted_fields", ())),
        )


@dataclass(frozen=True)
class ManifestTruthQuote:
    """A ground-truth document rebuilt from ``manifest.json``."""

    quote_id: str
    path: str
    split: str
    source_type: str
    layout: str
    quote_ref: str | None
    currency: str | None
    incoterm: str | None
    lines: tuple[ManifestTruthLine, ...]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ManifestTruthQuote:
        truth = payload["ground_truth"]
        return cls(
            quote_id=str(payload["quote_id"]),
            path=str(payload["path"]),
            split=str(payload["split"]),
            source_type=str(payload["source_type"]),
            layout=str(payload["layout"]),
            quote_ref=truth.get("quote_ref"),
            currency=truth.get("currency"),
            incoterm=truth.get("incoterm"),
            lines=tuple(ManifestTruthLine.from_dict(line) for line in truth["lines"]),
        )


def _decimal(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def load_truth(corpus_root: Path = DEFAULT_CORPUS_ROOT) -> tuple[ManifestTruthQuote, ...]:
    """Every ground-truth record in the corpus manifest, in manifest order."""
    manifest_path = corpus_root / MANIFEST_FILENAME
    payload = json.loads(manifest_path.read_text(encoding="utf-8"))
    return tuple(ManifestTruthQuote.from_dict(entry) for entry in payload["quotes"])


# ------------------------------------------------------------- predictions I/O


def parse_predictions(payload: Any) -> dict[str, QuoteDocument]:
    """Accept the three shapes described in the module docstring."""
    if isinstance(payload, Mapping) and "predictions" in payload:
        payload = payload["predictions"]
    records: dict[str, Any]
    if isinstance(payload, Mapping):
        records = {str(key): value for key, value in payload.items()}
    elif isinstance(payload, list):
        records = {str(item["quote_id"]): item["document"] for item in payload}
    else:
        raise ValueError(
            "predictions must be a mapping of quote_id -> document, or a list of "
            "{quote_id, document} records"
        )
    return {
        quote_id: QuoteDocument.model_validate(document) for quote_id, document in records.items()
    }


def load_predictions(path: Path) -> dict[str, QuoteDocument]:
    return parse_predictions(json.loads(path.read_text(encoding="utf-8")))


def default_predictions_path(split: str) -> Path:
    return PREDICTIONS_DIR / f"{split}.json"


# ------------------------------------------------------------------- scoring


def score_split(
    truth_quotes: Iterable[ManifestTruthQuote],
    predictions: Mapping[str, QuoteDocument],
    *,
    split: str,
    min_similarity: float = DEFAULT_MIN_SIMILARITY,
    allow_partial: bool = False,
) -> tuple[CorpusScore, tuple[ExtractionScore, ...]]:
    """Score every quote in ``split``. Order follows the manifest, so two runs of
    the same predictions produce byte-identical output."""
    wanted = [quote for quote in truth_quotes if quote.split == split]
    if not wanted:
        raise ValueError(f"no quotes in split {split!r}")

    absent = [quote.quote_id for quote in wanted if quote.quote_id not in predictions]
    if absent and not allow_partial:
        raise IncompletePredictionsError(
            f"{len(absent)} of {len(wanted)} {split} quotes have no prediction "
            f"(first: {absent[0]}). Pass --allow-partial to score the rest anyway; "
            "a partial run must never be committed as a baseline."
        )

    scores = tuple(
        score_extraction(
            predictions[quote.quote_id],
            quote,
            quote_id=quote.quote_id,
            min_similarity=min_similarity,
        )
        for quote in wanted
        if quote.quote_id in predictions
    )
    return CorpusScore.from_scores(scores), scores


# ------------------------------------------------------------------ rendering


def _percent(value: float | None) -> str:
    """Two decimals, not one: at corpus scale a single wrong value out of ~3800
    rounds to "100.0%" at one decimal, and a table that prints a perfect score for
    an imperfect run is worse than no table."""
    return "—" if value is None else f"{value * 100:.2f}%"


_TABLE_COLUMNS: Final[tuple[tuple[str, int], ...]] = (
    ("field", 18),
    ("present", 8),
    ("exact", 7),
    ("wrong", 7),
    ("missed", 7),
    ("exact%", 8),
    ("miss%", 8),
    ("null", 7),
    ("halluc", 7),
    ("halluc%", 8),
)


def format_field_table(totals: ScoreTotals) -> str:
    """The per-field table. ``halluc`` is a value invented where the document
    states nothing, and it is the column to read first."""
    header = "".join(
        name.ljust(width) if index == 0 else name.rjust(width)
        for index, (name, width) in enumerate(_TABLE_COLUMNS)
    )
    rule = "-" * len(header)
    rows = [header, rule]
    for score in totals.fields:
        cells = [
            score.field.ljust(_TABLE_COLUMNS[0][1]),
            str(score.truth_present).rjust(_TABLE_COLUMNS[1][1]),
            str(score.exact).rjust(_TABLE_COLUMNS[2][1]),
            str(score.wrong).rjust(_TABLE_COLUMNS[3][1]),
            str(score.missed).rjust(_TABLE_COLUMNS[4][1]),
            _percent(score.exact_match_rate).rjust(_TABLE_COLUMNS[5][1]),
            _percent(score.miss_rate).rjust(_TABLE_COLUMNS[6][1]),
            str(score.truth_null).rjust(_TABLE_COLUMNS[7][1]),
            str(score.hallucinated).rjust(_TABLE_COLUMNS[8][1]),
            _percent(score.hallucination_rate).rjust(_TABLE_COLUMNS[9][1]),
        ]
        rows.append("".join(cells))
    return "\n".join(rows)


def format_summary(totals: ScoreTotals, *, split: str, quotes: int) -> str:
    lines = [
        f"split                {split}",
        f"quotes scored        {quotes}",
        f"lines                truth {totals.truth_lines}, predicted "
        f"{totals.predicted_lines}, aligned {totals.aligned_lines}, "
        f"spurious {totals.spurious_lines}, missed {totals.missed_lines}",
        f"line precision       {_percent(totals.line_precision)}",
        f"line recall          {_percent(totals.line_recall)}",
        f"precision            {_percent(totals.precision)}   "
        f"({totals.correct_values} correct of {totals.predicted_values} asserted)",
        f"recall               {_percent(totals.recall)}   "
        f"({totals.correct_values} correct of {totals.truth_values} stated)",
        f"f1                   {_percent(totals.f1)}",
        f"hallucination rate   {_percent(totals.hallucination_rate)}   "
        f"({totals.hallucinated_values} invented of {totals.truth_null_values} "
        "truth-null cells)",
    ]
    return "\n".join(lines)


# ------------------------------------------------------------------- baseline


def baseline_document(
    totals: CorpusScore,
    scores: Sequence[ExtractionScore],
    *,
    split: str,
    min_similarity: float,
) -> dict[str, Any]:
    """The committed baseline. No timestamps: the file must change only when the
    numbers change, so a diff is always about accuracy and never about the clock."""
    return {
        "split": split,
        "quotes": totals.quotes,
        "min_similarity": min_similarity,
        "numeric_tolerance": str(NUMERIC_TOLERANCE),
        **totals.to_dict(),
        "per_quote": [score.summary_dict() for score in scores],
    }


def write_baseline(path: Path, document: Mapping[str, Any], *, split: str) -> None:
    """Write the baseline, or refuse.

    The split is passed separately and checked here rather than read out of the
    document, so a caller cannot smuggle a holdout baseline past the guard by
    relabelling it.
    """
    ensure_committable(split)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document, indent=2, sort_keys=False) + "\n", encoding="utf-8")


# ------------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.score_extraction",
        description="Score extracted quotes against the corpus ground truth.",
    )
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="JSON file of predictions (default: eval/predictions/<split>.json)",
    )
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument(
        "--commit",
        action="store_true",
        help="write the baseline (train split only)",
    )
    parser.add_argument("--min-similarity", type=float, default=DEFAULT_MIN_SIMILARITY)
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="score the quotes that have predictions instead of failing on a gap",
    )
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    out = stdout if stdout is not None else sys.stdout
    args = build_parser().parse_args(argv)
    split: str = args.split

    if args.commit:
        try:
            ensure_committable(split)
        except HoldoutCommitRefusedError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    if split not in COMMITTABLE_SPLITS:
        print(
            f"warning: scoring the {split} split. It is spent once, in Wave 8; "
            "nothing measured here may be tuned against.",
            file=sys.stderr,
        )

    predictions_path = args.predictions or default_predictions_path(split)
    if not predictions_path.exists():
        print(
            f"error: no predictions at {predictions_path}. Write the extraction "
            'output there as {"predictions": {"<quote_id>": <QuoteDocument>}} '
            "or pass --predictions.",
            file=sys.stderr,
        )
        return 2

    truth_quotes = load_truth(args.corpus)
    predictions = load_predictions(predictions_path)
    try:
        totals, scores = score_split(
            truth_quotes,
            predictions,
            split=split,
            min_similarity=args.min_similarity,
            allow_partial=args.allow_partial,
        )
    except (IncompletePredictionsError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    print(format_field_table(totals), file=out)
    print(file=out)
    print(format_summary(totals, split=split, quotes=totals.quotes), file=out)

    if args.commit:
        if args.allow_partial:
            print(
                "error: refusing to commit a baseline from a partial run.",
                file=sys.stderr,
            )
            return 2
        document = baseline_document(
            totals, scores, split=split, min_similarity=args.min_similarity
        )
        write_baseline(args.baseline, document, split=split)
        print(f"\nbaseline written to {args.baseline}", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through main()
    raise SystemExit(main())

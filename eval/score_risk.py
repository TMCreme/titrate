"""CLI: run the eight risk rules over a corpus split and report per-rule trigger rates.

    python -m eval.score_risk --split train            # print the table
    python -m eval.score_risk --split train --commit   # writes eval/baselines/risk.json
    python -m eval.score_risk --split all              # both splits, cannot be committed

plan.md Prompt 20's last paragraph. **No model call is made and none can be**:
:mod:`titrate.decision.risk` contains no LLM client, the rules are pure
predicates, and this driver builds its quotations from the committed manifest
rather than from an extraction. The run is therefore free and repeatable.

**Why the manifest and not ``eval/predictions/``.** ``eval.score_matching``
deliberately scores the *extracted* documents, because matching in production
sees what the extractor produced. Risk is the opposite case: a trigger rate
measured on extractions would blend two questions — "does the rule fire on the
anomaly the generator planted" and "did the extractor read that anomaly" — and
the first is the one this baseline exists to answer. The extractor's own errors
are already measured, in ``eval/baselines/extraction.json``. Five of the eight
rules can therefore be cross-checked against the manifest's planted-anomaly
counts, which is what makes the numbers below falsifiable rather than merely
produced.

**The committed baseline covers the train split only**, matching
``extraction.json`` and ``matching.json``; the guard is ``ensure_committable``
from :mod:`eval.score_extraction`, imported rather than re-implemented. Nothing
here reads a holdout *document* or spends a model call on one, so ``--split all``
is available for the "every rule fires at least once" check without touching what
Wave 8 measures.

**One transaction, rolled back.** The run seeds the catalogue, suppliers and
price history if they are absent and then inserts one quotation per manifest
entry so that ``build_context`` has real persisted state to read. All of it is
discarded at the end: a scoring tool that left 120 quotations behind would make
the next run's derived history — median order quantities, the supplier's
currency set — different from this one's.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, TextIO
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from eval.score_extraction import (
    HoldoutCommitRefusedError,
    ManifestTruthQuote,
    ensure_committable,
    load_truth,
    write_baseline,
)
from titrate.decision.risk.codes import RuleCode, severity_of
from titrate.decision.risk.context import build_context
from titrate.decision.risk.engine import evaluate, persist
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.rules import RiskThresholds
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.seed import seed_all
from titrate.domain.seed.catalogue import product_key
from titrate.infra.config import Settings, load_settings
from titrate.infra.db import build_engine

REPO_ROOT: Final = Path(__file__).resolve().parent.parent
DEFAULT_BASELINE_PATH: Final = REPO_ROOT / "eval" / "baselines" / "risk.json"
DEFAULT_CORPUS_ROOT: Final = REPO_ROOT / "fixtures" / "quotes"

#: ``--split`` accepts a third value the extraction scorer does not. It is
#: print-only: ``ensure_committable`` still refuses anything but ``train``.
SPLIT_CHOICES: Final[tuple[str, ...]] = ("train", "holdout", "all")

#: The manifest's planted-anomaly kinds, and the rule each one exists to trip.
#: Only these five can be cross-checked; QUANTITY_IMPLAUSIBLE and
#: CURRENCY_UNEXPECTED fire from derived history with nothing planted, and
#: PRICE_REVISED_MID_THREAD needs a second round that no corpus document has.
PLANTED_BY_RULE: Final[Mapping[RuleCode, str]] = {
    RuleCode.SUPPLIER_NOT_APPROVED: "unapproved_supplier",
    RuleCode.PRODUCT_NOT_IN_CATALOGUE: "product_not_in_catalogue",
    RuleCode.PRICE_OUTSIDE_BAND: "price_outside_band",
    RuleCode.SHELF_LIFE_BELOW_MIN: "shelf_life_below_min",
    RuleCode.LEAD_TIME_EXCESSIVE: "lead_time_excessive",
}

_RAW_TEXT_STANDIN = (
    "[risk scoring stand-in: this quotation was built from fixtures/quotes/manifest.json "
    "by eval/score_risk.py and rolled back. No risk rule reads raw_text.]"
)


def _product_index(session: Session) -> dict[str, UUID]:
    """Catalogue products by the manifest's own ``catalogue_key`` spelling.

    The key is the manifest's, not one reconstructed from the line's fields, and
    that distinction is load-bearing: a line whose ``strength_value`` was
    *withheld by the document* carries ``null`` there, so rebuilding the identity
    from the line would fail to find a product that is plainly in the catalogue
    and would make PRODUCT_NOT_IN_CATALOGUE fire on the corpus's missing-field
    anomalies instead of on its off-catalogue ones. ``catalogue_key`` is ``null``
    exactly when the generator meant the product to be off-catalogue.
    """
    rows = session.execute(
        select(
            CatalogueProduct.id,
            CatalogueProduct.inn_normalised,
            CatalogueProduct.strength_value,
            CatalogueProduct.strength_unit,
            CatalogueProduct.dosage_form,
        )
    ).all()
    index: dict[str, UUID] = {}
    for product_id, inn, strength, unit, form in rows:
        parts = product_key(inn, strength, unit, form)
        index["|".join(part or "" for part in parts)] = product_id
    return index


def _supplier_index(session: Session) -> dict[str, UUID]:
    return {
        email.lower(): supplier_id
        for supplier_id, email in session.execute(select(Supplier.id, Supplier.email)).all()
    }


def _decimal_or_none(raw: object) -> Decimal | None:
    return None if raw is None else Decimal(str(raw))


def _line_row(
    truth_line: Mapping[str, Any],
    *,
    quote_currency: str | None,
    quote_incoterm: str | None,
    products: Mapping[str, UUID],
) -> QuoteLine:
    """One ``quote_line`` as an extractor that read the document perfectly would write it.

    ``omitted_fields`` is honoured: a field the document withholds is ``NULL``
    here, because that absence is what the required-field and risk rules read.
    """
    omitted = set(truth_line.get("omitted_fields", ()))

    def stated(field: str, value: Any) -> Any:  # noqa: ANN401 - passthrough
        return None if field in omitted else value

    strength = _decimal_or_none(truth_line.get("strength_value"))
    unit = truth_line.get("strength_unit")
    form = truth_line.get("dosage_form")
    key = truth_line.get("catalogue_key")
    matched = products.get(key) if key is not None else None

    return QuoteLine(
        line_no=truth_line["line_no"],
        product_text=truth_line.get("product_text"),
        inn=truth_line.get("catalogue_inn"),
        strength_value=stated("strength_value", strength),
        strength_unit=stated("strength_unit", unit),
        dosage_form=stated("dosage_form", form),
        pack_size=stated("pack_size", truth_line.get("pack_size")),
        quantity=stated("quantity", truth_line.get("quantity")),
        unit_price=stated("unit_price", _decimal_or_none(truth_line.get("unit_price"))),
        currency=stated("currency", truth_line.get("currency") or quote_currency),
        incoterm=stated("incoterm", truth_line.get("incoterm") or quote_incoterm),
        lead_time_days=stated("lead_time_days", truth_line.get("lead_time_days")),
        shelf_life_months=stated("shelf_life_months", truth_line.get("shelf_life_months")),
        matched_product_id=matched,
        # The tier is set on every line, including the unmatched ones. That is
        # what distinguishes "the cascade ran and found nothing" from "the
        # cascade has not run yet" — PRODUCT_NOT_IN_CATALOGUE reads exactly that
        # difference and must not fire on our own pipeline ordering.
        match_tier="exact" if matched is not None else "none",
    )


def _insert_quotes(
    session: Session,
    truth: Sequence[ManifestTruthQuote],
    *,
    raw: Mapping[str, Any],
) -> list[tuple[UUID, datetime]]:
    """Persist one quotation per manifest entry. Returns (quote_id, received_at)."""
    products = _product_index(session)
    suppliers = _supplier_index(session)
    by_id = {entry["quote_id"]: entry for entry in raw["quotes"]}

    inserted: list[tuple[UUID, datetime]] = []
    for quote in truth:
        entry = by_id[str(quote.quote_id)]
        gt = entry["ground_truth"]
        supplier_id = suppliers.get(str(gt["supplier_email"]).lower())
        if supplier_id is None:
            raise SystemExit(
                f"no seeded supplier for {gt['supplier_email']!r} (quote {entry['path']}). "
                "The corpus and titrate.domain.seed.suppliers have drifted apart."
            )
        omitted_quote = set(gt.get("omitted_fields", ()))
        currency = None if "currency" in omitted_quote else gt.get("currency")
        incoterm = None if "incoterm" in omitted_quote else gt.get("incoterm")
        received_at = datetime.fromisoformat(gt["issued_at"])
        # The manifest carries the id as text; the column is uuid.
        quote_id = UUID(quote.quote_id)

        row = Quote(
            id=quote_id,
            supplier_id=supplier_id,
            source_type=entry["source_type"],
            source_uri=entry["path"],
            raw_text=_RAW_TEXT_STANDIN,
            received_at=received_at,
            lines=[
                _line_row(
                    line,
                    quote_currency=currency,
                    quote_incoterm=incoterm,
                    products=products,
                )
                for line in gt["lines"]
            ],
        )
        session.add(row)
        inserted.append((quote_id, received_at))
    session.flush()
    return inserted


def _planted_counts(raw: Mapping[str, Any], splits: Sequence[str]) -> Counter[str]:
    counts: Counter[str] = Counter()
    for entry in raw["quotes"]:
        if entry["split"] not in splits:
            continue
        for anomaly in entry["planted_anomalies"]:
            counts[anomaly["kind"]] += 1
    return counts


def run(
    session: Session,
    truth: Sequence[ManifestTruthQuote],
    *,
    raw: Mapping[str, Any],
    settings: Settings,
) -> dict[str, Any]:
    """Evaluate every quotation of ``truth`` and return the baseline document."""
    thresholds = RiskThresholds.from_settings(settings.risk)
    inserted = _insert_quotes(session, truth, raw=raw)

    findings_by_code: Counter[str] = Counter()
    quotes_by_code: Counter[str] = Counter()
    blocked = advisory_only = clean = 0
    lines = 0

    for quote_id, received_at in inserted:
        context = build_context(
            session, quote_id=quote_id, as_of=received_at, thresholds=thresholds
        )
        lines += len(context.lines)
        report = evaluate(context)
        persist(report, session, quote_id=quote_id, evaluated_at_virtual=received_at)

        seen: set[str] = set()
        for finding in report:
            findings_by_code[finding.rule_code] += 1
            seen.add(finding.rule_code)
        for code in seen:
            quotes_by_code[code] += 1

        if report.has_blocking():
            blocked += 1
        elif report.has_advisory():
            advisory_only += 1
        else:
            clean += 1

    session.flush()
    persisted = session.execute(select(RiskFindingRow)).scalars().all()

    quote_count = len(inserted)
    splits = sorted({entry.split for entry in truth})
    planted = _planted_counts(raw, splits)

    rules = []
    for code in RuleCode:
        cross_check = PLANTED_BY_RULE.get(code)
        rules.append(
            {
                "rule_code": str(code),
                "severity": str(severity_of(code)),
                "findings": findings_by_code[str(code)],
                "quotes": quotes_by_code[str(code)],
                "quote_rate": round(quotes_by_code[str(code)] / quote_count, 6)
                if quote_count
                else 0.0,
                "planted_anomalies": planted.get(cross_check) if cross_check else None,
                "planted_kind": cross_check,
            }
        )

    return {
        "splits": splits,
        "quotes": quote_count,
        "lines": lines,
        "findings": sum(findings_by_code.values()),
        "rows_persisted": len(persisted),
        "quotes_blocked": blocked,
        "quotes_advisory_only": advisory_only,
        "quotes_clean": clean,
        "rules_that_never_fire": [
            str(code) for code in RuleCode if findings_by_code[str(code)] == 0
        ],
        "thresholds": {
            "min_shelf_life_months": thresholds.min_shelf_life_months,
            "price_band_sigma": str(thresholds.price_band_sigma),
            "quantity_multiple_limit": thresholds.quantity_multiple_limit,
            "max_lead_time_days": thresholds.max_lead_time_days,
        },
        "rules": rules,
    }


def format_table(document: Mapping[str, Any]) -> str:
    header = (
        f"{'code':<26}{'findings':>9}{'quotes':>8}{'quote rate':>12}{'severity':>11}{'planted':>9}"
    )
    lines = [header, "-" * len(header)]
    for rule in document["rules"]:
        planted = "—" if rule["planted_anomalies"] is None else str(rule["planted_anomalies"])
        lines.append(
            f"{rule['rule_code']:<26}{rule['findings']:>9}{rule['quotes']:>8}"
            f"{rule['quote_rate'] * 100:>11.1f}%{rule['severity']:>11}{planted:>9}"
        )
    lines.append("-" * len(header))
    lines.append("")
    lines.append(f"{'splits':<22}{', '.join(document['splits'])}")
    lines.append(f"{'quotes':<22}{document['quotes']}")
    lines.append(f"{'lines':<22}{document['lines']}")
    lines.append(f"{'findings':<22}{document['findings']} ({document['rows_persisted']} persisted)")
    lines.append(
        f"{'outcome':<22}{document['quotes_blocked']} blocked, "
        f"{document['quotes_advisory_only']} advisory-only, {document['quotes_clean']} clean"
    )
    never = document["rules_that_never_fire"]
    lines.append(f"{'never fires':<22}{', '.join(never) if never else 'none — all eight fire'}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m eval.score_risk",
        description="Per-rule risk trigger rates over the corpus ground truth.",
    )
    parser.add_argument("--split", choices=SPLIT_CHOICES, default="train")
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_ROOT)
    parser.add_argument("--baseline", type=Path, default=DEFAULT_BASELINE_PATH)
    parser.add_argument(
        "--commit", action="store_true", help="write the baseline (train split only)"
    )
    return parser


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    if args.commit:
        # Checked before any work, so a refusal costs nothing and cannot be
        # mistaken for a failure of the run.
        try:
            ensure_committable(args.split)
        except HoldoutCommitRefusedError as error:
            print(f"error: {error}", file=sys.stderr)
            return 2
    if args.split != "train":
        print(
            f"warning: scoring the {args.split} split. Risk rules make no model call and "
            "read only the committed manifest, so this costs nothing — but nothing measured "
            "here may be tuned against, and only the train baseline is committed.",
            file=sys.stderr,
        )

    truth = load_truth(args.corpus)
    if args.split != "all":
        truth = tuple(quote for quote in truth if quote.split == args.split)
    if not truth:
        print(f"no quotes in split {args.split!r} under {args.corpus}", file=out)
        return 2

    raw = json.loads((args.corpus / "manifest.json").read_text(encoding="utf-8"))
    settings = load_settings()
    engine = build_engine(settings)
    try:
        with Session(engine) as session:
            seed_all(session)
            document = run(session, truth, raw=raw, settings=settings)
            # Everything this driver wrote — the seed, 120 quotations, their
            # lines and every risk_finding row — goes back. The measurement is
            # the return value, not the database.
            session.rollback()
    finally:
        engine.dispose()

    print(format_table(document), file=out)
    if args.commit:
        write_baseline(args.baseline, document, split=args.split)
        print(f"\nwrote {args.baseline}", file=out)
    return 0


if __name__ == "__main__":  # pragma: no cover - CLI
    raise SystemExit(main())

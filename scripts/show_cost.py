#!/usr/bin/env python3
"""Print the recording burn-down against the USD 10.00 ceiling.

Wired up as ``make cost``. AGENT_CONTRACT §3.1 requires an agent about to run
``LLM_MODE=record`` to check the remaining balance first and report the
projected spend before recording — this is the command that answers that.

Usage::

    python scripts/show_cost.py [--ledger PATH] [--ceiling USD]

Reads only. It never records, never calls a provider, and never rewrites the
ledger, so it is safe to run at any point during a recording pass.
"""

from __future__ import annotations

import argparse
import sys
from decimal import Decimal, InvalidOperation
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    # Run straight from a checkout, without an editable install.
    sys.path.insert(0, str(REPO_ROOT / "src"))

from titrate.infra.llm.budget import (  # noqa: E402
    DEFAULT_CEILING_USD,
    DEFAULT_LEDGER_PATH,
    BudgetLedger,
    LedgerCorruptError,
    LedgerEntry,
)

#: Below this fraction of the ceiling the remaining balance is called out loudly.
#: A full corpus pass costs ≈$5.45, so anything under a fifth of a $10 ceiling is
#: far too little to re-record and the operator needs to know before they start.
WARN_FRACTION = Decimal("0.20")

FULL_PASS_ESTIMATE_USD = Decimal("5.45")

_HEADER = f"{'purpose':<19}{'model':<19}{'calls':>7}{'prompt':>12}{'completion':>12}{'cost':>14}"
_RULE = "-" * len(_HEADER)


def money(value: Decimal) -> str:
    """Six decimal places — the ledger's native precision, not a rounding of it."""
    return f"${value:,.6f}"


def render_row(entry: LedgerEntry) -> str:
    return (
        f"{entry.purpose:<19}{entry.model_id:<19}{entry.calls:>7,}"
        f"{entry.prompt_tokens:>12,}{entry.completion_tokens:>12,}"
        f"{money(entry.cost_usd):>14}"
    )


def render(entries: tuple[LedgerEntry, ...], *, ledger_path: Path, ceiling: Decimal) -> list[str]:
    lines = [f"titrate recording budget — {ledger_path}", ""]

    if not entries:
        lines.append("No calls recorded yet.")
    else:
        lines.extend([_HEADER, _RULE])
        lines.extend(render_row(entry) for entry in entries)
        lines.append(_RULE)

    spent = sum((entry.cost_usd for entry in entries), Decimal("0"))
    calls = sum(entry.calls for entry in entries)
    remaining = ceiling - spent

    by_purpose: dict[str, Decimal] = {}
    for entry in entries:
        by_purpose[entry.purpose] = by_purpose.get(entry.purpose, Decimal("0")) + entry.cost_usd
    if len(by_purpose) > 1:
        lines.append("")
        lines.append("by purpose")
        for purpose, cost in sorted(by_purpose.items(), key=lambda item: -item[1]):
            share = (cost / spent * 100) if spent else Decimal("0")
            lines.append(f"  {purpose:<19}{money(cost):>14}{share:>8.1f}%")

    lines.append("")
    lines.append(f"{'calls':<12}{calls:>14,}")
    lines.append(f"{'ceiling':<12}{money(ceiling):>14}")
    lines.append(f"{'spent':<12}{money(spent):>14}")
    share_left = (remaining / ceiling * 100) if ceiling else Decimal("0")
    lines.append(f"{'remaining':<12}{money(remaining):>14}   ({share_left:.1f}% of ceiling)")

    lines.append("")
    if remaining <= Decimal("0"):
        lines.append(
            f"BLOCKED: the {money(ceiling)} ceiling is spent. Every further "
            f"record-mode call raises BudgetExceeded before it is dispatched."
        )
    elif remaining < ceiling * WARN_FRACTION:
        lines.append(
            f"WARNING: only {share_left:.1f}% of the recording budget is left "
            f"({money(remaining)}). A full corpus pass costs about "
            f"{money(FULL_PASS_ESTIMATE_USD)}, so a re-record will not fit."
        )
    elif remaining < FULL_PASS_ESTIMATE_USD:
        lines.append(
            f"Note: {money(remaining)} left — less than the {money(FULL_PASS_ESTIMATE_USD)} "
            f"a full corpus pass costs. Partial re-records only."
        )
    else:
        lines.append(
            f"OK: {money(remaining)} left, enough for roughly "
            f"{remaining / FULL_PASS_ESTIMATE_USD:.1f} full corpus pass(es)."
        )
    return lines


def _decimal(raw: str) -> Decimal:
    try:
        return Decimal(raw)
    except InvalidOperation:
        raise argparse.ArgumentTypeError(f"not a decimal amount: {raw!r}") from None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--ledger",
        type=Path,
        default=REPO_ROOT / DEFAULT_LEDGER_PATH,
        help=f"path to the ledger (default: {DEFAULT_LEDGER_PATH})",
    )
    parser.add_argument(
        "--ceiling",
        type=_decimal,
        default=DEFAULT_CEILING_USD,
        help=f"lifetime ceiling in USD (default: {DEFAULT_CEILING_USD})",
    )
    args = parser.parse_args(argv)

    ledger = BudgetLedger(args.ledger, ceiling_usd=args.ceiling)
    try:
        entries = ledger.entries()
    except LedgerCorruptError as exc:
        # Not reported as a zero balance: an unreadable ledger is the one state
        # in which nobody knows what has been spent.
        print(f"show_cost: {exc}", file=sys.stderr)
        return 2

    print("\n".join(render(entries, ledger_path=args.ledger, ceiling=args.ceiling)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

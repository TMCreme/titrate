"""Run every rule over one context, and write what fired — spec §8, Prompt 20.

:func:`evaluate` is pure and total: it takes a :class:`RiskContext`, runs all
eight rules, and returns a :class:`RiskReport`. It contains no rule logic of its
own — adding a condition here rather than in ``rules.py`` would put a decision
somewhere no boundary test looks.

**The report's order does not depend on the rules' order.** Findings are sorted
into the order the review UI wants to read them — the quote-level ones first,
then each line's in line order, blocking before advisory — by a key that is
unique per finding. Two consequences the suite asserts: shuffling the rule list
produces a byte-identical report, and adding a rule cannot reorder the findings
of the rules already there.

:func:`persist` is the one impure function in this module and takes an explicit
session. It appends; it never edits or deletes. See ``finding_model.py`` for why.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import datetime
from uuid import UUID

from sqlalchemy.orm import Session

from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.rules import ALL_RULES, RiskContext, Rule
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity

__all__ = ["RULES", "evaluate", "persist"]

# The eight rules of spec §8.1. Exported under this name because callers read it
# as "the rule set", and tests replace it wholesale to prove order-independence.
RULES: Sequence[Rule] = ALL_RULES

# Blocking findings sort ahead of advisory ones within a line: the first thing an
# operations person needs is the reason the quotation stopped.
_SEVERITY_RANK = {Severity.BLOCKING: 0, Severity.ADVISORY: 1}


def evaluate(context: RiskContext, *, rules: Sequence[Rule] = RULES) -> RiskReport:
    """Every rule in ``rules``, over ``context``, as one ordered report.

    ``rules`` is injectable so a test can shuffle or subset the set; production
    callers pass nothing and get all eight. No rule may raise: each one either
    finds something it can explain or returns nothing, so a report is always
    produced and a quote is never left unevaluated because a value was ``None``.
    """
    findings: list[RiskFinding] = []
    for rule in rules:
        findings.extend(rule(context))

    line_order = {line.line_id: index for index, line in enumerate(context.lines)}

    def sort_key(finding: RiskFinding) -> tuple[int, int, str, str]:
        # -1 puts quote-level findings first. The trailing rule_code and
        # observed_value make the key total, so the sort never has to fall back
        # on the order the rules happened to run in.
        position = (
            -1 if finding.line_id is None else line_order.get(finding.line_id, len(context.lines))
        )
        return (
            position,
            _SEVERITY_RANK[finding.severity],
            finding.rule_code,
            finding.observed_value,
        )

    return RiskReport(tuple(sorted(findings, key=sort_key)))


def persist(
    report: RiskReport,
    session: Session,
    *,
    quote_id: UUID,
    evaluated_at_virtual: datetime,
) -> list[RiskFindingRow]:
    """Write one ``risk_finding`` row per finding. Appends; never edits.

    ``quote_id`` and ``evaluated_at_virtual`` are arguments rather than fields of
    :class:`RiskReport` because the report is a pure value that
    ``select_action`` reads (seam I5) and must stay constructible from findings
    alone. Pass ``context.quote_id`` and the same virtual instant the evaluation
    was made at.

    The caller commits. Returning the rows lets a caller read the generated ids
    after a flush without querying for them.
    """
    if evaluated_at_virtual.tzinfo is None or evaluated_at_virtual.utcoffset() is None:
        raise ValueError(
            f"persist() needs a timezone-aware evaluated_at_virtual; got "
            f"{evaluated_at_virtual!r}. It is virtual time (spec §6) and a naive "
            "instant cannot be placed on the business timeline."
        )

    rows = [
        RiskFindingRow(
            quote_id=quote_id,
            line_id=finding.line_id,
            rule_code=str(RuleCode(finding.rule_code)),
            severity=str(finding.severity),
            observed_value=finding.observed_value,
            expected_bound=finding.expected_bound,
            message=finding.message,
            created_at_virtual=evaluated_at_virtual,
        )
        for finding in report
    ]
    session.add_all(rows)
    return rows

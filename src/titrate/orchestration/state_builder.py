"""Persisted state -> :class:`AgentState`. The single impure boundary of spec §4.

**This is the only module in the project that converts database rows into an
``AgentState``.** Everything above it — ``decision/policy.py`` and the 1457 tests
that pin it — stays a pure function of primitives, and that is the project's core
claim rather than a stylistic preference: a policy that could reach a session
would need a database to prove anything about, and the precedence rules of spec
§4.3 are exactly the kind of logic that has to be provable.

Two rules follow from that and are worth stating before the code:

* ``decision/policy.py`` is **not imported here**. The builder produces a state;
  choosing an action from it is the caller's next line. Importing the policy
  would put the decision and its inputs in one module and make it possible for a
  later change to smuggle a query into the decision.
* Nothing that leaves this module holds an ORM object. :class:`AgentState`'s own
  ``__post_init__`` rejects most of the ways that could happen; the rest is
  discipline, and the isolation test in ``tests/decision/test_state_isolation.py``
  is what keeps the seam honest at the other end.

The four reads are the four inputs of spec §4.3: the quotation (its extraction
flag), its lines (what is missing and how confident we are), its risk findings,
and its run (the budgets and the counters).
"""

from __future__ import annotations

from datetime import timedelta
from decimal import Decimal
from uuid import UUID

from sqlalchemy import func, select
from sqlalchemy.orm import Session, selectinload

from titrate.decision.agent_types import AgentState, RiskFinding, RiskReport, Severity
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.domain.agent_run_model import AgentRun
from titrate.domain.errors import QuoteNotFound
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS
from titrate.infra.config import Settings

__all__ = ["NEVER_OUTSTANDING", "build_state", "required_line_fields"]

#: Fields that are never chased for, whatever the configuration says. Spec §3.5
#: ends its required-set paragraph with one sentence — *"``lead_time_days`` is
#: optional — present in the schema, never chased for"* — and this is that
#: sentence made structural. Subtracting here rather than trusting
#: ``confidence.required_fields`` means a mis-edited config can misconfigure many
#: things but cannot produce a chase for a lead time, which is the one field the
#: spec singles out. The removal is silent and deliberate; see
#: :func:`required_line_fields`.
NEVER_OUTSTANDING: frozenset[str] = frozenset({"lead_time_days"})


def required_line_fields(settings: Settings) -> frozenset[str]:
    """The configured required set (spec §3.5), resolved and validated.

    Reads ``settings.confidence.required_fields`` — never a constant in this
    module, so that changing the shipped YAML changes what the agent chases for
    without a code change.

    A configured name that is not a persisted line column raises here rather than
    at the first ``getattr``. The failure it prevents is nasty and quiet: an
    unknown field is ``None`` on every line, so every line is permanently
    outstanding on something no supplier can ever supply, and the loop chases
    until the round budget runs out. Better a startup error naming the key.
    """
    configured = frozenset(settings.confidence.required_fields)
    unknown = sorted(configured - EXTRACTED_LINE_COLUMNS)
    if unknown:
        raise ValueError(
            f"confidence.required_fields names {unknown[0]!r}, which is not a quote_line "
            f"column; expected names from {sorted(EXTRACTED_LINE_COLUMNS)}"
        )
    return configured - NEVER_OUTSTANDING


def build_state(session: Session, quote_id: UUID, settings: Settings) -> AgentState:
    """Assemble everything spec §4.3 is allowed to know about one quotation.

    Raises :class:`~titrate.domain.errors.QuoteNotFound` if the quotation does
    not exist: an empty state would look like a complete, confident, risk-clear
    quote and the policy would answer ``Accept`` on a row nobody could read.

    A quotation with **no ``agent_run`` yet** is still assessable — the executor
    calls ``start_run`` immediately before its first round, and a builder that
    refused would make "what would the agent do with this?" unanswerable from the
    shell. The budgets then come from ``settings.agent`` and the deadline is
    measured from the quotation's *virtual* arrival, which is what ``start_run``
    would have used a moment later. No clock is read here; the builder is a
    function of persisted state and configuration only.
    """
    quote = session.execute(
        select(Quote).where(Quote.id == quote_id).options(selectinload(Quote.lines)).limit(1)
    ).scalar_one_or_none()
    if quote is None:
        raise QuoteNotFound(quote_id)

    lines = sorted(quote.lines, key=lambda line: line.line_no)
    required = required_line_fields(settings)
    run = session.execute(
        select(AgentRun).where(AgentRun.quote_id == quote_id).limit(1)
    ).scalar_one_or_none()

    return AgentState(
        quote_id=quote.id,
        round_no=run.round_no if run is not None else 0,
        rounds_budget=run.rounds_budget if run is not None else settings.agent.rounds_budget,
        deadline_virtual=(
            run.deadline_virtual
            if run is not None
            else quote.received_at + timedelta(hours=settings.agent.time_budget_hours)
        ),
        outstanding_fields=_outstanding_fields(lines, required),
        risk_findings=_latest_risk_report(session, quote_id, lines),
        extraction_failed_after_repair=quote.extraction_failed_after_repair,
        consecutive_no_progress=run.consecutive_no_progress if run is not None else 0,
        all_lines_confident=_all_lines_confident(lines, settings.confidence.auto_accept_min),
    )


def _outstanding_fields(
    lines: list[QuoteLine], required: frozenset[str]
) -> dict[int, frozenset[str]]:
    """``line_no -> the required fields that line does not state``.

    ``NULL`` is the whole test, and it is the reason every extracted column on
    ``quote_line`` is nullable (see :class:`titrate.domain.models.QuoteLine`):
    absence is the signal that drives the chase loop, so a column defaulted to
    ``0`` or ``''`` anywhere upstream would silently empty this map.

    Lines with nothing outstanding are omitted rather than mapped to an empty
    set — ``AgentState`` drops them anyway, because "line 2 is outstanding on
    nothing" is not a state spec §4.3 rule 3 can reason about.
    """
    outstanding: dict[int, frozenset[str]] = {}
    for line in lines:
        missing = frozenset(name for name in required if getattr(line, name) is None)
        if missing:
            outstanding[line.line_no] = missing
    return outstanding


def _all_lines_confident(lines: list[QuoteLine], auto_accept_min: Decimal) -> bool:
    """Whether every line clears ``confidence.auto_accept_min`` (spec §7.4).

    Read from settings by the caller and passed in, never a constant here.

    Two absences are deliberately *not* confident. A line whose ``confidence`` is
    ``NULL`` has not been scored, and "not yet measured" is not "measured and
    fine"; a quotation with **no lines at all** has nothing to be confident
    about, and since it also has nothing outstanding it would otherwise reach
    spec §4.3 rule 3 and auto-accept an empty offer. Both route to
    ``Escalate(LOW_CONFIDENCE)``, which is a human looking at a quote that needs
    one rather than an offer written from nothing.

    Comparison is ``>=``: ``auto_accept_min`` and the review threshold are the
    same number, so a line sitting exactly on it must land in one bucket.
    """
    if not lines:
        return False
    return all(line.confidence is not None and line.confidence >= auto_accept_min for line in lines)


def _latest_risk_report(session: Session, quote_id: UUID, lines: list[QuoteLine]) -> RiskReport:
    """The findings of the **most recent** evaluation, as the pure report type.

    ``risk_finding`` is append-only: re-evaluating after a reply writes a fresh
    set stamped with a new ``created_at_virtual`` rather than editing the old one
    (see :mod:`titrate.decision.risk.finding_model`). Reading every row would
    therefore make a blocking finding permanent — a price the supplier corrected
    in round 2 would still block the quotation in round 3, and no reply could
    ever clear it. One evaluation writes one ``created_at_virtual``, so the
    maximum of that column selects exactly the last pass.

    Findings are re-sorted into the order ``decision.risk.engine.evaluate``
    produced them — quote-level first, then by line, blocking before advisory —
    so a report rebuilt from rows reads identically to the one that was
    persisted.
    """
    latest = (
        select(func.max(RiskFindingRow.created_at_virtual))
        .where(RiskFindingRow.quote_id == quote_id)
        .scalar_subquery()
    )
    rows = list(
        session.execute(
            select(RiskFindingRow).where(
                RiskFindingRow.quote_id == quote_id,
                RiskFindingRow.created_at_virtual == latest,
            )
        ).scalars()
    )

    line_order = {line.id: index for index, line in enumerate(lines)}
    severity_rank = {Severity.BLOCKING: 0, Severity.ADVISORY: 1}

    findings = [
        RiskFinding(
            rule_code=row.rule_code,
            severity=Severity(row.severity),
            line_id=row.line_id,
            observed_value=row.observed_value,
            expected_bound=row.expected_bound,
            message=row.message,
        )
        for row in rows
    ]

    def sort_key(finding: RiskFinding) -> tuple[int, int, str, str]:
        # -1 puts quote-level findings first, matching engine.evaluate's key.
        position = (
            -1 if finding.line_id is None else line_order.get(finding.line_id, len(line_order))
        )
        return (
            position,
            severity_rank[finding.severity],
            finding.rule_code,
            finding.observed_value,
        )

    return RiskReport(tuple(sorted(findings, key=sort_key)))

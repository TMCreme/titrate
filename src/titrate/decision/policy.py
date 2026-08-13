"""``select_action`` — the agent's decision rule (spec §4.3, plan.md Prompt 22).

Pure: no I/O, no clock, no logging, no side effects. Time arrives as ``now`` and
configuration arrives as ``no_progress_limit``; everything else is on the state.
That is what lets the whole rule table be tested with hand-built objects, which
is the only way precedence between the rules is ever actually checked.

The rules are written as one flat sequence of early returns in strict precedence
order, because the order *is* the specification. Anything cleverer — a table of
predicates, a scoring pass — would express the same thing indirectly and make a
precedence bug invisible in review.
"""

from __future__ import annotations

from datetime import datetime

from titrate.decision.agent_types import (
    Accept,
    Action,
    AgentState,
    Chase,
    Escalate,
    EscalationReason,
)

__all__ = ["DEFAULT_NO_PROGRESS_LIMIT", "select_action"]

# Mirrors AgentSettings.no_progress_limit (config/default.yaml). decision/ is
# pure and may not import infra, so callers holding settings pass theirs in;
# this constant keeps the default honest in one place.
DEFAULT_NO_PROGRESS_LIMIT = 2


def select_action(
    state: AgentState, now: datetime, *, no_progress_limit: int = DEFAULT_NO_PROGRESS_LIMIT
) -> Action:
    """Return the single action the agent should take for ``state`` at ``now``."""
    if now.tzinfo is None or now.tzinfo.utcoffset(now) is None:
        raise ValueError(f"now must be timezone-aware; got naive {now!r}")
    if no_progress_limit < 1:
        raise ValueError(f"no_progress_limit must be >= 1; got {no_progress_limit}")

    risk = state.risk_findings
    if risk.has_blocking():  # 1. Hard risk stops win even over a complete quote.
        return Escalate(EscalationReason.RISK_BLOCKING, {"findings": risk.blocking()})
    if state.extraction_failed_after_repair:  # 2. The model produced something unusable.
        return Escalate(EscalationReason.EXTRACTION_FAILED)

    if not state.outstanding_fields:  # 3. Nothing left to ask for.
        if risk.has_advisory():
            return Escalate(EscalationReason.RISK_ADVISORY, {"findings": risk.advisory()})
        if not state.all_lines_confident:
            return Escalate(EscalationReason.LOW_CONFIDENCE)
        return Accept()

    # 4-6. Independent stopping conditions: rounds cap cost exposure, time caps
    # how long the buyer waits, no-progress catches a supplier who replies with
    # nothing new. Any one of them ends the loop on its own.
    outstanding = {"outstanding": state.outstanding_fields}
    if state.round_no >= state.rounds_budget:
        return Escalate(EscalationReason.ROUND_BUDGET_EXHAUSTED, outstanding)
    if now >= state.deadline_virtual:
        return Escalate(EscalationReason.TIME_BUDGET_EXHAUSTED, outstanding)
    if state.consecutive_no_progress >= no_progress_limit:
        return Escalate(EscalationReason.SUPPLIER_UNRESPONSIVE, outstanding)

    return Chase(state.outstanding_fields)  # 7. Work remains and nothing stops us.

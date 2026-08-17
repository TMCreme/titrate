"""One round of the agent loop — spec §4.4, plan.md Prompt 26.

The whole module exists to make one ordering true:

    3. Persist decision to quote_event BEFORE executing. If execution crashes,
       the trace still records what was decided and why.

That is not a logging convenience. The decision is the part of a round that can
be *reviewed* — a human asked "why did the agent do that?" is asking about the
state and the rule, not about the rows the execution happened to reach before it
died. So :meth:`AgentExecutor.run_round` writes the ``DECISION`` event and
**commits it in its own transaction**, then executes in a second one. A crash
between them loses the execution and keeps the explanation; there is no ordering
in which it can lose the explanation and keep the execution.

Two consequences, both deliberate:

* **This module commits, and the repositories it calls still do not.** Every
  repository in the project takes a session and leaves the transaction boundary
  to its caller (see :mod:`titrate.domain.repositories`). The executor *is* that
  caller — it is the composition point for a round — and the boundary it draws
  is exactly the one spec §4.4 step 3 requires.
* **An execution failure rolls its own transaction back before re-raising.** A
  half-written ``ACCEPT`` — offers inserted, status not moved — is a worse
  artefact than no ``ACCEPT`` at all, and leaving the session dirty would make
  the committed decision unreadable to a caller trying to recover.

**Only the ``Accept`` branch is implemented.** The other three raise
:class:`NotImplementedError` naming the action. That is a design decision rather
than an unfinished edge: a silent no-op would produce a system that runs rounds,
writes events, reports success and never speaks to a supplier — an agent that
looks like it works and does nothing, which is precisely the failure this project
exists to instrument against. The ``DECISION`` event is still written and
committed first, so even an unimplemented action leaves a complete record of what
the agent would have done.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, is_dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, assert_never
from uuid import UUID

from sqlalchemy.orm import Session

from titrate.decision.agent_types import Abandon, Accept, Action, AgentState, Chase, Escalate
from titrate.decision.policy import select_action
from titrate.domain.agent_run_model import AgentRunState
from titrate.domain.enums import QuoteStatus
from titrate.domain.errors import DomainError, QuoteNotFound
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.offer_model import Offer
from titrate.domain.repositories import QuoteRepository
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.state_builder import build_state

__all__ = ["ACTION_NAMES", "AgentExecutor", "IncompleteOfferError", "RoundOutcome"]


# The spec §4.2 verbs, as they appear in ``agent_run.last_action`` and in every
# event payload. Keyed by type rather than rendered with ``type(...).__name__``
# so that renaming a dataclass cannot silently rename a persisted vocabulary.
ACTION_NAMES: Mapping[type, str] = {
    Accept: "ACCEPT",
    Chase: "CHASE",
    Escalate: "ESCALATE",
    Abandon: "ABANDON",
}

# The three values that make an offer an offer. Checked in Python before the row
# is built so the failure names the line and the field; ``offer``'s NOT NULL
# constraints are the backstop, not the messenger.
_OFFER_REQUIRED_FIELDS: tuple[str, ...] = ("unit_price", "currency", "quantity")

# Spec §3.4 draws ASSESSED -> ACTIONABLE -> ACCEPTED, so "status ACCEPTED" is two
# edges from where an assessed quotation sits and the intermediate one is not
# skippable: ``QuoteRepository.transition`` validates every edge and each writes
# its own event. Deciding to accept *is* what makes a quotation actionable, so
# the executor walks both rather than requiring some earlier caller to have
# guessed. A status not listed here is handed straight to ``transition``, which
# raises ``InvalidTransition`` naming both states — the right failure for a
# quotation that was never assessable.
_ACCEPT_PATH: Mapping[QuoteStatus, tuple[QuoteStatus, ...]] = {
    QuoteStatus.ASSESSED: (QuoteStatus.ACTIONABLE, QuoteStatus.ACCEPTED),
    QuoteStatus.ACTIONABLE: (QuoteStatus.ACCEPTED,),
    QuoteStatus.IN_REVIEW: (QuoteStatus.ACCEPTED,),
}


class IncompleteOfferError(DomainError):
    """An ``ACCEPT`` reached a line that cannot become an offer.

    Only reachable through a configuration that drops one of
    ``unit_price``/``currency``/``quantity`` from ``confidence.required_fields``:
    the policy accepts on an empty ``outstanding_fields``, and that set is
    computed from the configured required fields. Raised rather than written as a
    ``NULL``, because an offer with no price is not a smaller commitment, it is
    an unreadable one.
    """

    def __init__(self, line_id: UUID, line_no: int, missing: tuple[str, ...]) -> None:
        self.line_id = line_id
        self.line_no = line_no
        self.missing = missing
        super().__init__(
            f"line {line_no} ({line_id}) cannot be written as an offer: "
            f"{', '.join(missing)} is not stated. An ACCEPT on a line missing a "
            "commercial term means confidence.required_fields no longer covers it"
        )


@dataclass(frozen=True, slots=True)
class RoundOutcome:
    """What one round decided, and what executing that decision did.

    Returned rather than logged: the scheduler (spec §4.7) needs to know whether
    the run is still live, and a caller that had to re-read the database to find
    out what just happened would be reading rows it also has to trust were the
    ones this round wrote.
    """

    quote_id: UUID
    action: Action
    action_name: str
    reason: str
    quote_status: QuoteStatus
    run_state: AgentRunState
    offers_written: int
    decision_event_id: UUID
    action_event_id: UUID


def _jsonable(value: Any) -> Any:  # noqa: ANN401 - payloads are genuinely open
    """Coerce an event payload into something ``JSONB`` accepts, losing nothing.

    Mirrors :mod:`titrate.domain.repositories`'s private helper of the same name
    and adds the two shapes this module carries that a status change does not:
    ``frozenset`` field names, and the :class:`~titrate.decision.risk.types.RiskFinding`
    dataclasses an ``Escalate`` names in its detail. ``Decimal`` becomes a
    string, never a float — a trace that rounded the price in the telling would
    be worse than no trace. Seam I8's typed emitter (Wave 7) is where the two
    copies should become one; see this wave's HANDOFF.
    """
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if is_dataclass(value) and not isinstance(value, type):
        return {name: _jsonable(getattr(value, name)) for name in value.__dataclass_fields__}
    if isinstance(value, list | tuple | set | frozenset):
        # Sorted, so a frozenset of field names serialises to one order rather
        # than to whatever this process's hash randomisation produced. A trace
        # that differs run to run is a trace two people cannot compare.
        items = [_jsonable(item) for item in value]
        return sorted(items, key=repr) if isinstance(value, set | frozenset) else items
    if isinstance(value, Decimal | UUID):
        return str(value)
    if isinstance(value, datetime):
        return value.isoformat()
    return value


def _action_name(action: Action) -> str:
    return ACTION_NAMES[type(action)]


def _action_reason(action: Action) -> str:
    """Why the policy returned this action, in the words a reviewer reads.

    For an ``Escalate`` this is the reason code itself, which is the whole point
    of seam I6 carrying one. The other three are the spec §4.3 rule that produced
    them, stated once here rather than at each call site.
    """
    match action:
        case Accept():
            return "complete, risk-clear and confident"
        case Chase():
            return "fields outstanding, within both budgets"
        case Escalate():
            return action.reason.value
        case Abandon():
            return action.reason
        case _:  # pragma: no cover - Action is sealed and mypy proves this dead
            assert_never(action)


def _action_detail(action: Action) -> dict[str, Any]:
    match action:
        case Accept():
            return {}
        case Chase():
            return {"fields": dict(action.fields)}
        case Escalate():
            return dict(action.detail)
        case Abandon():
            return {"reason": action.reason}
        case _:  # pragma: no cover
            assert_never(action)


def _state_snapshot(state: AgentState) -> dict[str, Any]:
    """The state fields that drove the decision, and only those.

    Every input :func:`~titrate.decision.policy.select_action` reads is here, so
    the ``DECISION`` event answers "why" without a second query: a reviewer can
    replay the pure policy against this snapshot and get the same action. Nothing
    the policy does *not* read is included — a snapshot that carried extra
    context would invite an explanation the code cannot actually have used.
    """
    return {
        "round_no": state.round_no,
        "rounds_budget": state.rounds_budget,
        "deadline_virtual": state.deadline_virtual,
        "outstanding_fields": dict(state.outstanding_fields),
        "risk_findings": list(state.risk_findings),
        "extraction_failed_after_repair": state.extraction_failed_after_repair,
        "consecutive_no_progress": state.consecutive_no_progress,
        "all_lines_confident": state.all_lines_confident,
    }


class AgentExecutor:
    """Runs one round of spec §4.4 against one quotation.

    Holds a :class:`~titrate.infra.clock.Clock` and :class:`Settings` and reads
    both on every round: virtual time is what the time budget is measured
    against, and the clock is injected so a demo can fast-forward it (spec §6).
    Nothing in this module reads wall time.
    """

    __slots__ = ("_clock", "_quotes", "_runs", "_settings")

    def __init__(
        self,
        *,
        clock: Clock,
        settings: Settings,
        quotes: QuoteRepository | None = None,
        runs: AgentRunRepository | None = None,
    ) -> None:
        self._clock = clock
        self._settings = settings
        # Defaulted rather than required, but constructed from the *same* clock:
        # a QuoteRepository on a different clock would stamp the status events of
        # this round with a different virtual instant than its decision.
        self._quotes = quotes if quotes is not None else QuoteRepository(clock)
        self._runs = runs if runs is not None else AgentRunRepository()

    # -- the round --------------------------------------------------------

    def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome:
        """Decide, record the decision, commit it, then execute it.

        Steps 1-5 of spec §4.4, in that order and with the commit between 3 and
        4. Raises :class:`~titrate.domain.errors.QuoteNotFound` for an unknown
        quotation, and :class:`NotImplementedError` for every action but
        ``Accept``.
        """
        run = self._runs.get(session, quote_id)
        if run is None:
            # The state builder tolerates a missing run so that "what would the
            # agent do with this?" is answerable from a shell; the executor does
            # not, because a round has to be counted somewhere. Started before
            # the state is built, so round 1 is measured against the same
            # deadline every later round is.
            self._runs.start_run(session, quote_id, clock=self._clock, settings=self._settings)

        state = build_state(session, quote_id, self._settings)
        now = self._clock.now()
        action = select_action(state, now, no_progress_limit=self._settings.agent.no_progress_limit)

        # --- spec §4.4 step 3: the decision is durable before anything acts.
        decision_event_id = self._persist_decision(session, state, action, decided_at=now)
        session.commit()

        try:
            outcome = self._dispatch(session, state, action)
        except BaseException:
            # The decision is committed and stays committed; the half-executed
            # action does not survive. Rolling back here rather than leaving it
            # to the caller means the session a recovering caller is handed is
            # usable, and that "no offer rows" is a property of the executor
            # rather than of everyone who calls it.
            session.rollback()
            raise

        action_event_id = self._persist_action(
            session, quote_id, action, outcome, at=self._clock.now()
        )
        session.commit()

        return RoundOutcome(
            quote_id=quote_id,
            action=action,
            action_name=_action_name(action),
            reason=_action_reason(action),
            quote_status=outcome.quote_status,
            run_state=outcome.run_state,
            offers_written=outcome.offers_written,
            decision_event_id=decision_event_id,
            action_event_id=action_event_id,
        )

    # -- dispatch ---------------------------------------------------------

    def _dispatch(self, session: Session, state: AgentState, action: Action) -> _Executed:
        """Execute the chosen action. Exhaustive over seam I6 by construction."""
        match action:
            case Accept():
                return self._accept(session, state)
            case Chase():
                raise NotImplementedError(
                    "CHASE is not implemented: drafting, the approval task and the "
                    "AWAITING_SUPPLIER transition land with plan.md Prompt 27. The "
                    f"decision for quote {state.quote_id} is committed and readable."
                )
            case Escalate():
                raise NotImplementedError(
                    f"ESCALATE ({action.reason.value}) is not implemented: the review "
                    "task and the IN_REVIEW transition land with plan.md Prompt 28. "
                    f"The decision for quote {state.quote_id} is committed and readable."
                )
            case Abandon():
                raise NotImplementedError(
                    "ABANDON is not implemented: the ABANDONED transition and the "
                    "buyer-side notification land with plan.md Prompt 28. The "
                    f"decision for quote {state.quote_id} is committed and readable."
                )
            case _:  # pragma: no cover - Action is sealed and mypy proves this dead
                assert_never(action)

    # -- the ACCEPT branch ------------------------------------------------

    def _accept(self, session: Session, state: AgentState) -> _Executed:
        """Spec §4.4: write offer rows, status ACCEPTED, run state RESOLVED."""
        quote = self._quotes.get_with_lines(session, state.quote_id)
        if quote is None:  # pragma: no cover - build_state already raised on this
            raise QuoteNotFound(state.quote_id)

        offer_ids = self._write_offers(session, quote)
        self._advance_to_accepted(session, quote)
        self._resolve_run(session, quote.id)

        return _Executed(
            quote_status=QuoteStatus.ACCEPTED,
            run_state=AgentRunState.RESOLVED,
            offers_written=len(offer_ids),
            payload={"offer_ids": offer_ids, "lines": len(offer_ids)},
        )

    def _write_offers(self, session: Session, quote: Quote) -> list[UUID]:
        """One offer row per line, carrying the line's own values.

        Copied, never recomputed and never derived: the offer is what was agreed,
        and a value re-derived at write time would let a later change to the
        pricing logic silently restate a commitment that has already been made.
        """
        lines = sorted(quote.lines, key=lambda line: line.line_no)
        if not lines:  # pragma: no cover - a quote with no lines is never confident
            raise IncompleteOfferError(quote.id, 0, ("lines",))

        offers = [self._offer_for(quote.id, line) for line in lines]
        session.add_all(offers)
        session.flush()
        return [offer.id for offer in offers]

    @staticmethod
    def _offer_for(quote_id: UUID, line: QuoteLine) -> Offer:
        missing = tuple(name for name in _OFFER_REQUIRED_FIELDS if getattr(line, name) is None)
        if missing:
            raise IncompleteOfferError(line.id, line.line_no, missing)
        return Offer(
            quote_id=quote_id,
            line_id=line.id,
            product_id=line.matched_product_id,
            unit_price=line.unit_price,
            currency=line.currency,
            quantity=line.quantity,
            incoterm=line.incoterm,
            lead_time_days=line.lead_time_days,
            shelf_life_months=line.shelf_life_months,
        )

    def _advance_to_accepted(self, session: Session, quote: Quote) -> None:
        """Walk spec §3.4 to ``ACCEPTED``, one legal edge at a time.

        Through :meth:`~titrate.domain.repositories.QuoteRepository.transition`
        and nowhere else: it is the only writer of ``quote._status`` in the
        codebase and it writes the ``STATE_CHANGE`` event in the same flush, so a
        status this executor sets can never exist without the event explaining
        it.
        """
        for target in _ACCEPT_PATH.get(quote.status, (QuoteStatus.ACCEPTED,)):
            self._quotes.transition(
                session,
                quote.id,
                target,
                reason="agent accepted: complete, risk-clear and confident",
                payload={"action": "ACCEPT"},
            )

    def _resolve_run(self, session: Session, quote_id: UUID) -> None:
        """The run is finished: nothing outstanding, nothing scheduled."""
        self._runs.set_state(session, quote_id, AgentRunState.RESOLVED)
        self._runs.set_last_action(session, quote_id, "ACCEPT")
        self._runs.set_outstanding_fields(session, quote_id, {})
        # NULL rather than a far-future instant: a terminal run must never be
        # picked up by the spec §4.7 sweep, however far a demo fast-forwards.
        self._runs.set_next_wake(session, quote_id, None)

    # -- the two events ---------------------------------------------------

    def _persist_decision(
        self, session: Session, state: AgentState, action: Action, *, decided_at: datetime
    ) -> UUID:
        """The ``DECISION`` row: the action, its reason, and what drove it."""
        event = QuoteEvent(
            quote_id=state.quote_id,
            event_type=QuoteEventType.DECISION.value,
            payload=_jsonable(
                {
                    "action": _action_name(action),
                    "reason": _action_reason(action),
                    "detail": _action_detail(action),
                    "state": _state_snapshot(state),
                    "decided_at_virtual": decided_at,
                }
            ),
            created_at_virtual=decided_at,
        )
        session.add(event)
        session.flush()
        return event.id

    def _persist_action(
        self,
        session: Session,
        quote_id: UUID,
        action: Action,
        outcome: _Executed,
        *,
        at: datetime,
    ) -> UUID:
        """The ``ACTION`` row: what executing the decision actually did."""
        event = QuoteEvent(
            quote_id=quote_id,
            event_type=QuoteEventType.ACTION.value,
            payload=_jsonable(
                {
                    "action": _action_name(action),
                    "quote_status": outcome.quote_status.value,
                    "run_state": outcome.run_state.value,
                    "offers_written": outcome.offers_written,
                    "detail": outcome.payload,
                }
            ),
            created_at_virtual=at,
        )
        session.add(event)
        session.flush()
        return event.id


@dataclass(frozen=True, slots=True)
class _Executed:
    """What a dispatch branch did, in the shape the ``ACTION`` event needs."""

    quote_status: QuoteStatus
    run_state: AgentRunState
    offers_written: int
    payload: dict[str, Any]

"""One round of the agent loop — spec §4.4, plan.md Prompts 26 and 29.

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

All four actions of seam I6 are implemented. Three of them are worth stating
before the code, because each holds a boundary the rest of the system assumes.

**``CHASE`` cannot send.** It drafts through :class:`~titrate.orchestration.drafting.ChaseDrafter`,
writes an ``approval_task`` row and stops. There is no transport in this module,
no address, no queue, and no branch on which a draft reaches a supplier — spec
§4.5 is the project's autonomy boundary and Wave 7's approval UI is what crosses
it. A draft the guard rejects produces **no** approval task at all: it escalates
with ``DRAFT_GUARD_FAILED`` instead, so a human is asked to write the email
rather than to approve one the agent could not write safely.

**``ESCALATE`` writes the reviewer's whole case.** The ``review_task`` payload
carries the flagged fields, the risk findings and a snippet of the source text
for each flagged line, because a reviewer's first act is to judge a value
against the text it came from.

**``ABANDON`` snapshots what was still outstanding.** Giving up is the only
outcome that destroys information — the loop stops recomputing what is missing —
so the ``ACTION`` event carries the outstanding map as it stood at that instant.
See :meth:`AgentExecutor._abandon` for why it is not its own event type.

Two entry points exist besides ``run_round`` because two of the ten
``EscalationReason`` members are *not* reachable from ``select_action``:
:meth:`AgentExecutor.abandon` (spec §4.3 has no rule that returns ``Abandon``;
an operator decides) and :meth:`AgentExecutor.reject_draft` (spec §9.2 —
a reviewer rejecting a chase escalates the quotation). Both go through the same
decision-then-execute path, so an abandonment is as reviewable as a chase.

Finally, :meth:`AgentExecutor.ingest_reply` is the other half of the loop:
a supplier reply is merged (spec §4.6, :mod:`titrate.decision.merge`), the
merged values are written to the line rows, contradictions become risk findings,
the no-progress counter moves, and risk is re-evaluated — because a reply can
introduce a blocking value and nothing else in the system re-runs the rules.
"""

from __future__ import annotations

from collections.abc import Coroutine, Iterable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field, is_dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, Protocol, TypeVar, assert_never
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.decision.agent_types import (
    Abandon,
    Accept,
    Action,
    AgentState,
    Chase,
    Escalate,
    EscalationReason,
)
from titrate.decision.merge import Contradiction, MergeResult, merge_reply
from titrate.decision.policy import select_action
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.context import build_context
from titrate.decision.risk.engine import evaluate
from titrate.decision.risk.engine import persist as persist_risk
from titrate.decision.risk.rules import RiskThresholds
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.enums import QuoteStatus
from titrate.domain.errors import DomainError, EntityNotFound, QuoteNotFound
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, QuoteLine
from titrate.domain.offer_model import Offer
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS, QuoteRepository
from titrate.domain.schemas import ExtractedLine, QuoteDocument
from titrate.domain.task_models import ApprovalStatus, ApprovalTask, ReviewStatus, ReviewTask
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.orchestration.agent_run_repository import AgentRunRepository
from titrate.orchestration.drafting import (
    ChaseDraft,
    DraftGuardFailure,
    DraftOutcome,
    SupplierContact,
)
from titrate.orchestration.state_builder import build_state
from titrate.simulation.messages import Message, MessageRole, SuppliedField, SupplierReply

__all__ = [
    "ACTION_NAMES",
    "AgentExecutor",
    "ApprovalTaskNotFound",
    "DrafterNotConfiguredError",
    "IncompleteOfferError",
    "ReplyMerged",
    "RoundOutcome",
    "quote_document",
    "reply_document",
]

_T = TypeVar("_T")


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

# Spec §3.4's "(loop, §4)" box: a reply is re-extracted and merged, so the
# quotation re-enters at EXTRACTED and is re-assessed from there. Both edges go
# through ``transition``, so both are events.
_REPLY_PATH: tuple[QuoteStatus, ...] = (QuoteStatus.EXTRACTED, QuoteStatus.ASSESSED)

# How much of the source document a review task carries per flagged line. Long
# enough to read the line item in context, short enough that the payload of a
# ten-line quotation is not a copy of the whole document in JSONB.
_SNIPPET_RADIUS = 160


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


class ApprovalTaskNotFound(EntityNotFound):
    """A rejection named an approval task that is not this quotation's."""

    entity = "approval_task"


class DrafterNotConfiguredError(NotImplementedError):
    """``CHASE`` was reached on an executor that was built without a drafter.

    A :class:`NotImplementedError` rather than a configuration error, and the
    subclassing is the point: this executor genuinely cannot perform the
    operation, in the same sense an abstract method cannot. Spec §4.5 forbids
    defaulting to *some* drafter — the model, the effort and the guard are the
    autonomy boundary, so the collaborator is named by the composition root or
    the branch does not run.
    """

    def __init__(self, quote_id: UUID) -> None:
        super().__init__(
            f"CHASE on quote {quote_id} needs a drafter: construct "
            "AgentExecutor(..., drafter=ChaseDrafter(llm)). Nothing is drafted, "
            "nothing is sent, and the DECISION event for this round is committed."
        )


class Drafter(Protocol):
    """What the ``CHASE`` branch needs of :class:`~titrate.orchestration.drafting.ChaseDrafter`.

    Structural rather than the concrete class so a test can drive the branch with
    a scripted drafter and no model call. The return type is the sealed
    ``ChaseDraft | DraftGuardFailure`` union, so mypy fails this module if the
    failure case is ever dropped — and the failure case is the one that must not
    become an approval task.
    """

    async def draft(
        self,
        *,
        quote: QuoteDocument,
        supplier: SupplierContact | str,
        outstanding_fields: Mapping[int, frozenset[str]],
        round_no: int,
        history: Sequence[Message] = (),
    ) -> DraftOutcome: ...


class ReplyExtractor(Protocol):
    """Turn a supplier reply into a document the merge layer can read (spec §4.6).

    The default (:func:`reply_document`) reads
    :attr:`~titrate.simulation.messages.SupplierReply.supplied`, the structured
    ``(line_no, field, value)`` triples seam I7 decides *before* any model
    phrases the reply. Re-extracting the prose would cost an Opus call per reply
    and could only lose information we already hold exactly.

    It is a seam because a production deployment does not get ``supplied``: a
    real email arrives as text, and the extractor an integrator injects there is
    the one in :mod:`titrate.enrichment.extraction`.
    """

    def __call__(self, existing: QuoteDocument, reply: SupplierReply) -> QuoteDocument: ...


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
    #: The row a ``CHASE`` put in front of a human. ``None`` on every other
    #: action — and on a ``CHASE`` whose draft failed the guard, which escalates.
    approval_task_id: UUID | None = None
    #: The row an ``ESCALATE`` opened, or reused if one was already open for this
    #: reason.
    review_task_id: UUID | None = None


@dataclass(frozen=True, slots=True)
class ReplyMerged:
    """What ingesting one supplier reply changed.

    Returned so the caller does not have to re-read the run to find out whether
    the streak reset — and because ``escalated`` is the one fact a caller must
    have: a reply that contradicted the quotation has already been handed to a
    human, and running another round on top of it would decide about a quotation
    that is now ``IN_REVIEW``.
    """

    quote_id: UUID
    made_progress: bool
    filled: Mapping[int, frozenset[str]]
    outstanding: Mapping[int, frozenset[str]]
    contradictions: tuple[Contradiction, ...]
    consecutive_no_progress: int
    merge_event_id: UUID
    escalated: bool = False
    review_task_id: UUID | None = None

    @property
    def has_contradictions(self) -> bool:
        return bool(self.contradictions)


def _jsonable(value: Any) -> Any:  # noqa: ANN401 - payloads are genuinely open
    """Coerce an event payload into something ``JSONB`` accepts, losing nothing.

    Mirrors :mod:`titrate.domain.repositories`'s private helper of the same name
    and adds the shapes this module carries that a status change does not:
    ``frozenset`` field names, and the dataclasses (:class:`RiskFinding`,
    :class:`~titrate.decision.merge.Contradiction`) an action names in its
    detail. ``Decimal`` becomes a string, never a float — a trace that rounded
    the price in the telling would be worse than no trace. Seam I8's typed
    emitter (Wave 7) is where the two copies should become one; see this wave's
    HANDOFF.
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


def _fields_json(outstanding: Mapping[int, frozenset[str]]) -> dict[str, list[str]]:
    """``{line_no: fields}`` in the JSONB shape ``agent_run.outstanding_fields`` uses.

    One shape in, one shape out: a JSONB object's keys come back as strings
    whatever went in, so they are made strings here rather than at each reader.
    """
    return {str(line_no): sorted(names) for line_no, names in sorted(outstanding.items())}


def quote_document(quote: Quote) -> QuoteDocument:
    """The persisted quotation, as the document the pure layers speak.

    Built from ``EXTRACTED_LINE_COLUMNS`` rather than a hand-written field list,
    so a field added to seam I3 reaches the drafter and the merge without an edit
    here. Source spans are not persisted on ``quote_line``, so the document that
    comes back out carries none — which is why
    :meth:`AgentExecutor._source_snippets` reads ``quote.raw_text`` directly.
    """
    lines = sorted(quote.lines, key=lambda line: line.line_no)
    return QuoteDocument(
        quote_ref=None,
        currency=next((line.currency for line in lines if line.currency), None),
        lines=[
            ExtractedLine(
                line_no=line.line_no,
                **{name: getattr(line, name) for name in sorted(EXTRACTED_LINE_COLUMNS)},
            )
            for line in lines
        ],
    )


def reply_document(existing: QuoteDocument, reply: SupplierReply) -> QuoteDocument:
    """The default :class:`ReplyExtractor`: a document built from what was supplied.

    ``supplied`` is already typed the way :class:`~titrate.domain.schemas.ExtractedLine`
    types it (``Decimal`` for money, ``int`` for counts), so the merge compares
    like with like. A line the reply says nothing about does not appear at all —
    an empty line would look to the merge like a supplier withdrawing every
    value on it.
    """
    by_line: dict[int, dict[str, Any]] = {}
    for supplied in reply.supplied:
        by_line.setdefault(supplied.line_no, {})[supplied.field] = supplied.value
    return QuoteDocument(
        currency=existing.currency,
        lines=[
            ExtractedLine(line_no=line_no, **values) for line_no, values in sorted(by_line.items())
        ],
    )


class AgentExecutor:
    """Runs one round of spec §4.4 against one quotation.

    Holds a :class:`~titrate.infra.clock.Clock` and :class:`Settings` and reads
    both on every round: virtual time is what the time budget is measured
    against, and the clock is injected so a demo can fast-forward it (spec §6).
    Nothing in this module reads wall time.

    ``drafter`` is the only collaborator with no default. Spec §4.5's boundary is
    the model, the prompt and the guard together, and an executor that quietly
    built its own would make "which model wrote to this supplier" a question with
    no answer at the call site. Without one, ``CHASE`` raises
    :class:`DrafterNotConfiguredError`; every other branch works.
    """

    __slots__ = ("_clock", "_drafter", "_extract", "_quotes", "_runs", "_settings")

    def __init__(
        self,
        *,
        clock: Clock,
        settings: Settings,
        quotes: QuoteRepository | None = None,
        runs: AgentRunRepository | None = None,
        drafter: Drafter | None = None,
        reply_extractor: ReplyExtractor | None = None,
    ) -> None:
        self._clock = clock
        self._settings = settings
        # Defaulted rather than required, but constructed from the *same* clock:
        # a QuoteRepository on a different clock would stamp the status events of
        # this round with a different virtual instant than its decision.
        self._quotes = quotes if quotes is not None else QuoteRepository(clock)
        self._runs = runs if runs is not None else AgentRunRepository()
        self._drafter = drafter
        self._extract: ReplyExtractor = (
            reply_extractor if reply_extractor is not None else reply_document
        )

    # -- the round --------------------------------------------------------

    def run_round(self, session: Session, quote_id: UUID) -> RoundOutcome:
        """Decide, record the decision, commit it, then execute it.

        Steps 1-5 of spec §4.4, in that order and with the commit between 3 and
        4. Raises :class:`~titrate.domain.errors.QuoteNotFound` for an unknown
        quotation.
        """
        self._ensure_run(session, quote_id)
        state = build_state(session, quote_id, self._settings)
        now = self._clock.now()
        action = select_action(state, now, no_progress_limit=self._settings.agent.no_progress_limit)
        return self._execute(session, state, action, now=now)

    def abandon(self, session: Session, quote_id: UUID, *, reason: str) -> RoundOutcome:
        """Stop working a quotation, on somebody's instruction.

        Spec §4.3 has no rule that returns ``Abandon`` — the policy's stopping
        conditions all escalate to a human, which is the right default for a
        commercial thread. Abandonment is therefore a *decision made elsewhere*
        (an operator, or the review UI of spec §9.2), and it enters here rather
        than mutating rows directly so that it is recorded, ordered and
        reviewable exactly like a decision the policy made: ``DECISION`` first
        and committed, then the transition, then ``ACTION``.
        """
        self._ensure_run(session, quote_id)
        state = build_state(session, quote_id, self._settings)
        return self._execute(session, state, Abandon(reason), now=self._clock.now())

    def reject_draft(
        self,
        session: Session,
        quote_id: UUID,
        *,
        task_id: UUID,
        reason: str = "",
        rejected_by: str | None = None,
    ) -> RoundOutcome:
        """A human refused to send the drafted chase — spec §9.2's "rejection escalates".

        The only path to ``EscalationReason.DRAFT_REJECTED``, and the reason it
        exists here rather than in the presentation layer: rejecting a draft is
        not a UI state change, it is the end of the agent's attempt to get this
        information by itself. The task is marked before the decision is written
        so the human's fact is durable with the decision it caused.
        """
        self._ensure_run(session, quote_id)
        task = session.get(ApprovalTask, task_id)
        if task is None or task.quote_id != quote_id:
            raise ApprovalTaskNotFound(task_id)
        task.status = ApprovalStatus.REJECTED.value
        task.decided_at_virtual = self._clock.now()
        task.decided_by = rejected_by
        session.flush()

        state = build_state(session, quote_id, self._settings)
        detail: dict[str, Any] = {
            "approval_task_id": str(task.id),
            "round_no": task.round_no,
            "outstanding_fields": dict(task.outstanding_fields),
            "rejected_by": rejected_by,
        }
        if reason.strip():
            detail["reason"] = reason.strip()
        return self._execute(
            session,
            state,
            Escalate(EscalationReason.DRAFT_REJECTED, detail),
            now=self._clock.now(),
        )

    def _execute(
        self, session: Session, state: AgentState, action: Action, *, now: datetime
    ) -> RoundOutcome:
        """Spec §4.4 steps 3-5, shared by every entry point above."""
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
            session, state.quote_id, action, outcome, at=self._clock.now()
        )
        session.commit()

        return RoundOutcome(
            quote_id=state.quote_id,
            action=action,
            action_name=_action_name(action),
            reason=_action_reason(action),
            quote_status=outcome.quote_status,
            run_state=outcome.run_state,
            offers_written=outcome.offers_written,
            decision_event_id=decision_event_id,
            action_event_id=action_event_id,
            approval_task_id=outcome.approval_task_id,
            review_task_id=outcome.review_task_id,
        )

    def _ensure_run(self, session: Session, quote_id: UUID) -> AgentRun:
        """The quotation's run, started if it has none.

        The state builder tolerates a missing run so that "what would the agent
        do with this?" is answerable from a shell; the executor does not, because
        a round has to be counted somewhere. Started before the state is built,
        so round 1 is measured against the same deadline every later round is.
        """
        run = self._runs.get(session, quote_id)
        if run is not None:
            return run
        return self._runs.start_run(session, quote_id, clock=self._clock, settings=self._settings)

    # -- dispatch ---------------------------------------------------------

    def _dispatch(self, session: Session, state: AgentState, action: Action) -> _Executed:
        """Execute the chosen action. Exhaustive over seam I6 by construction."""
        match action:
            case Accept():
                return self._accept(session, state)
            case Chase():
                return self._chase(session, state, action)
            case Escalate():
                return self._escalate(session, state, action)
            case Abandon():
                return self._abandon(session, state, action)
            case _:  # pragma: no cover - Action is sealed and mypy proves this dead
                assert_never(action)

    # -- the ACCEPT branch ------------------------------------------------

    def _accept(self, session: Session, state: AgentState) -> _Executed:
        """Spec §4.4: write offer rows, status ACCEPTED, run state RESOLVED."""
        quote = self._require_quote(session, state.quote_id)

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

    # -- the CHASE branch -------------------------------------------------

    def _chase(self, session: Session, state: AgentState, action: Chase) -> _Executed:
        """Draft, park the draft for a human, and wait. **Nothing is sent.**

        The order matters: the approval task is written *before* the status moves
        and the round is counted, so there is no interleaving in which a
        quotation is recorded as awaiting a supplier who was never going to be
        written to.
        """
        quote = self._require_quote(session, state.quote_id)
        run = self._runs.require(session, state.quote_id)
        now = self._clock.now()
        round_no = run.round_no + 1

        outcome = self._draft(session, quote, action, round_no=round_no)
        match outcome:
            case DraftGuardFailure():
                # Two attempts, both inventing numbers. No approval task is
                # written at all: asking a human to approve a draft the guard
                # rejected is asking them to launder it.
                return self._escalate(
                    session,
                    state,
                    outcome.escalation,
                    quote=quote,
                    executed_as="CHASE",
                    extra={"draft_attempts": outcome.attempts},
                )
            case ChaseDraft():
                task = self._approval_task(session, quote, run, outcome, round_no=round_no, at=now)
            case _:  # pragma: no cover - DraftOutcome is sealed
                assert_never(outcome)

        if quote.status is not QuoteStatus.AWAITING_SUPPLIER:
            # A second chase on a quotation already awaiting one is not a state
            # change, and spec §3.4 draws no AWAITING_SUPPLIER -> AWAITING_SUPPLIER
            # edge. Every chase after a silence starts from that status, so an
            # unconditional transition would raise on every silent supplier.
            self._quotes.transition(
                session,
                quote.id,
                QuoteStatus.AWAITING_SUPPLIER,
                reason="agent chased: fields outstanding, within both budgets",
                payload={"action": "CHASE", "approval_task_id": task.id, "round_no": round_no},
            )

        run = self._runs.increment_round(session, quote.id)
        self._runs.set_outstanding_fields(session, quote.id, action.fields)
        self._runs.set_last_action(session, quote.id, "CHASE")
        self._runs.set_next_wake(session, quote.id, self._next_wake(now, run.deadline_virtual))

        return _Executed(
            quote_status=QuoteStatus.AWAITING_SUPPLIER,
            run_state=AgentRunState.ACTIVE,
            offers_written=0,
            payload={
                "approval_task_id": str(task.id),
                "approval_status": task.status,
                "round_no": round_no,
                "subject": task.draft_subject,
                "outstanding_fields": dict(task.outstanding_fields),
                "cost_usd": task.cost_usd,
                "regenerated": outcome.regenerated,
                # Said in the trace as well as in the schema: there is no send
                # path in this branch, and a reader of the trace should not have
                # to infer that from the absence of one.
                "sent": False,
            },
            approval_task_id=task.id,
        )

    def _draft(
        self, session: Session, quote: Quote, action: Chase, *, round_no: int
    ) -> DraftOutcome:
        """Ask the drafter for this round's chase. One call per attempt, at most two."""
        if self._drafter is None:
            raise DrafterNotConfiguredError(quote.id)
        return _run_sync(
            self._drafter.draft(
                quote=quote_document(quote),
                supplier=SupplierContact(name=quote.supplier.name),
                outstanding_fields=action.fields,
                round_no=round_no,
                # Bounded by the round being written, so a chase is drafted
                # against the correspondence that preceded it and nothing else.
                history=self.thread_for(session, quote.id, round_no),
            )
        )

    def _approval_task(
        self,
        session: Session,
        quote: Quote,
        run: AgentRun,
        draft: ChaseDraft,
        *,
        round_no: int,
        at: datetime,
    ) -> ApprovalTask:
        """The draft, parked. ``PENDING`` is the only status this module writes."""
        task = ApprovalTask(
            quote_id=quote.id,
            agent_run_id=run.id,
            round_no=round_no,
            draft_subject=draft.subject,
            draft_body=draft.body,
            outstanding_fields=_fields_json(draft.outstanding_fields),
            # Every call the draft cost, discarded attempts included: a
            # regenerated draft that reported only the accepted call would
            # under-report its own spend by half.
            cost_usd=sum((call.cost_usd for call in draft.calls), Decimal(0)),
            status=ApprovalStatus.PENDING.value,
            created_at_virtual=at,
        )
        session.add(task)
        session.flush()
        return task

    def _next_wake(self, now: datetime, deadline: datetime) -> datetime:
        """One chase interval, capped at the run's own deadline.

        :func:`titrate.orchestration.scheduler.next_wake_after` and not a local
        ``now + interval``: the sweep leases with that same function, and two
        different answers would make a chase move a wake the sweep just set. The
        import is deferred because ``scheduler`` imports *this* module — the
        dependency runs that way and only that way.
        """
        from titrate.orchestration.scheduler import next_wake_after  # noqa: PLC0415

        return next_wake_after(
            now=now,
            deadline=deadline,
            chase_interval_hours=self._settings.agent.chase_interval_hours,
        )

    # -- the ESCALATE branch ----------------------------------------------

    def _escalate(
        self,
        session: Session,
        state: AgentState,
        action: Escalate,
        *,
        quote: Quote | None = None,
        executed_as: str | None = None,
        extra: Mapping[str, Any] | None = None,
    ) -> _Executed:
        """Open (or refresh) the reviewer's task, hand the quotation over, stop the loop.

        ``executed_as`` names the action that *led* here when it was not an
        ``ESCALATE`` — a ``CHASE`` whose draft failed the guard escalates, and a
        trace that hid that would show a decision to chase followed by a review
        task nobody can attribute.
        """
        resolved = quote if quote is not None else self._require_quote(session, state.quote_id)
        at = self._clock.now()
        flagged = self._flagged_fields(state, action)
        task = self._review_task(session, resolved, state, action, flagged=flagged, at=at)

        if resolved.status is not QuoteStatus.IN_REVIEW:
            self._quotes.transition(
                session,
                resolved.id,
                QuoteStatus.IN_REVIEW,
                reason=action.reason.value,
                payload={"action": "ESCALATE", "review_task_id": task.id},
            )
        self._runs.set_state(session, resolved.id, AgentRunState.ESCALATED)
        self._runs.set_last_action(session, resolved.id, f"ESCALATE:{action.reason.value}")
        # NULL: an escalated run waits for a person, not for a clock. Spec §3.4
        # draws IN_REVIEW -> ASSESSED, so a reviewer's correction is what
        # reschedules it (plan.md Prompt 33).
        self._runs.set_next_wake(session, resolved.id, None)
        self._persist_escalation(session, resolved.id, action, task, flagged=flagged, at=at)

        payload: dict[str, Any] = {
            "review_task_id": str(task.id),
            "reason": action.reason.value,
            "flagged_fields": flagged,
            "detail": _jsonable(dict(action.detail)),
        }
        if executed_as is not None:
            payload["escalated_from"] = executed_as
        if extra:
            payload.update(_jsonable(dict(extra)))
        return _Executed(
            quote_status=QuoteStatus.IN_REVIEW,
            run_state=AgentRunState.ESCALATED,
            offers_written=0,
            payload=payload,
            review_task_id=task.id,
        )

    def _review_task(
        self,
        session: Session,
        quote: Quote,
        state: AgentState,
        action: Escalate,
        *,
        flagged: Mapping[str, list[str]],
        at: datetime,
    ) -> ReviewTask:
        """The reviewer's whole case: flagged fields, risk findings, source snippets.

        An already-open task for the same reason is **refreshed rather than
        duplicated**. The executor re-escalates on every wake for as long as the
        cause persists, and a queue holding six copies of one unapproved supplier
        is a queue nobody reads.
        """
        payload = {
            "reason_code": action.reason.value,
            "flagged_fields": dict(flagged),
            "risk_findings": _jsonable(list(state.risk_findings)),
            "source_snippets": self._source_snippets(
                quote, self._case_lines(quote, state, flagged)
            ),
            "detail": _jsonable(dict(action.detail)),
            "round_no": state.round_no,
            "escalated_at_virtual": at.isoformat(),
        }
        existing = session.execute(
            select(ReviewTask)
            .where(
                ReviewTask.quote_id == quote.id,
                ReviewTask.reason_code == action.reason.value,
                ReviewTask.status == ReviewStatus.PENDING.value,
            )
            .limit(1)
        ).scalar_one_or_none()
        if existing is not None:
            existing.payload = payload
            session.flush()
            return existing

        task = ReviewTask(
            quote_id=quote.id,
            line_id=self._sole_flagged_line(quote, state, flagged),
            reason_code=action.reason.value,
            payload=payload,
            status=ReviewStatus.PENDING.value,
            created_at_virtual=at,
        )
        session.add(task)
        session.flush()
        return task

    @staticmethod
    def _flagged_fields(state: AgentState, action: Escalate) -> dict[str, list[str]]:
        """``{line_no: fields}`` a human has to look at, from every source that names one.

        The outstanding set is always in it, because "what is still missing" is
        the first thing a reviewer needs whatever the reason was. The escalation's
        own detail adds to it: a contradiction names a field that is *present*
        and wrong, which no outstanding set can contain.
        """
        flagged: dict[int, set[str]] = {
            line_no: set(names) for line_no, names in state.outstanding_fields.items()
        }
        detail = action.detail
        for key in ("outstanding", "outstanding_fields"):
            named = detail.get(key)
            if isinstance(named, Mapping):
                for line_no, names in named.items():
                    flagged.setdefault(int(line_no), set()).update(str(n) for n in names)
        for item in detail.get("contradictions", ()):
            if isinstance(item, Mapping) and item.get("line_no") is not None:
                flagged.setdefault(int(item["line_no"]), set()).add(str(item["field"]))
        return {str(line_no): sorted(names) for line_no, names in sorted(flagged.items()) if names}

    @staticmethod
    def _sole_flagged_line(
        quote: Quote, state: AgentState, flagged: Mapping[str, list[str]]
    ) -> UUID | None:
        """The one line this escalation is about, or ``NULL`` for a quote-level one.

        Spec §9.1 makes ``line_id`` nullable and calls ``NULL`` quote-level. An
        escalation naming three lines is not three tasks, and pointing at one of
        them would tell the reviewer the wrong story — so the column is only set
        when the whole case is about a single line.
        """
        by_no = {line.line_no: line.id for line in quote.lines}
        candidates = {by_no[int(no)] for no in flagged if int(no) in by_no}
        candidates |= {f.line_id for f in state.risk_findings if f.line_id is not None}
        return candidates.pop() if len(candidates) == 1 else None

    @staticmethod
    def _case_lines(
        quote: Quote, state: AgentState, flagged: Mapping[str, list[str]]
    ) -> tuple[int, ...]:
        """Every line this escalation is about, by line number.

        The union of two sources, because either alone leaves a reviewer short.
        A ``ROUND_BUDGET_EXHAUSTED`` names lines through its outstanding fields
        and no finding; a ``RISK_BLOCKING`` on a *complete* quotation names a
        line through its finding and has no outstanding fields at all — and that
        second one is precisely the case where the reviewer most needs the text.
        """
        numbers = {int(key) for key in flagged}
        flagged_ids = {f.line_id for f in state.risk_findings if f.line_id is not None}
        numbers |= {line.line_no for line in quote.lines if line.id in flagged_ids}
        return tuple(sorted(numbers))

    @staticmethod
    def _source_snippets(quote: Quote, line_nos: Iterable[int]) -> dict[str, str]:
        """A window of ``quote.raw_text`` around each named line's product text.

        Spans are not persisted on ``quote_line`` (seam I3 carries them, the
        table does not), so the snippet is located by searching the raw text for
        the line's own product description. A line whose text cannot be found in
        the document gets the head of the document rather than nothing: a
        reviewer with the wrong 300 characters is better off than one with an
        empty pane, and both are visibly approximate.
        """
        raw = quote.raw_text or ""
        by_no = {line.line_no: line for line in quote.lines}
        snippets: dict[str, str] = {}
        for line_no in line_nos:
            key = str(line_no)
            line = by_no.get(line_no)
            if line is None:
                continue
            needle = (line.product_text or line.inn or "").strip()
            index = raw.find(needle) if needle else -1
            if index < 0:
                snippets[key] = raw[: 2 * _SNIPPET_RADIUS].strip()
                continue
            start = max(0, index - _SNIPPET_RADIUS)
            end = min(len(raw), index + len(needle) + _SNIPPET_RADIUS)
            snippets[key] = (
                ("..." if start else "")
                + raw[start:end].strip()
                + ("..." if end < len(raw) else "")
            )
        return snippets

    # -- the ABANDON branch -----------------------------------------------

    def _abandon(self, session: Session, state: AgentState, action: Abandon) -> _Executed:
        """Stop, and record what was still missing when we stopped.

        The snapshot is the whole value of the event. Everything else about an
        abandoned quotation can be recomputed from its rows; *what the agent was
        still waiting for at the instant it gave up* cannot, because the loop
        stops recomputing it and a later correction to a line would silently
        rewrite the answer.

        It rides in the ``ACTION`` event rather than in an event type of its own:
        :class:`~titrate.domain.events_model.QuoteEventType` is spec §10.1's
        closed vocabulary and is rendered into a ``CHECK`` constraint, so adding
        ``ABANDONMENT`` is a migration and a decision for the wave integrator
        rather than for this branch. The payload key is ``abandonment`` so a
        reader looks for one thing either way.
        """
        quote = self._require_quote(session, state.quote_id)
        at = self._clock.now()
        snapshot = {
            "reason": action.reason,
            "round_no": state.round_no,
            "rounds_budget": state.rounds_budget,
            "deadline_virtual": state.deadline_virtual.isoformat(),
            "abandoned_at_virtual": at.isoformat(),
            "outstanding_fields": _fields_json(state.outstanding_fields),
            "consecutive_no_progress": state.consecutive_no_progress,
        }

        if quote.status is not QuoteStatus.ABANDONED:
            self._quotes.transition(
                session,
                quote.id,
                QuoteStatus.ABANDONED,
                reason=action.reason,
                payload={"action": "ABANDON", "abandonment": snapshot},
            )
        self._runs.set_state(session, quote.id, AgentRunState.ABANDONED)
        self._runs.set_last_action(session, quote.id, "ABANDON")
        # Kept, not cleared: the row is what the operator's list view reads, and
        # a run that gave up on nothing reads as a run that finished.
        self._runs.set_outstanding_fields(session, quote.id, state.outstanding_fields)
        self._runs.set_next_wake(session, quote.id, None)

        return _Executed(
            quote_status=QuoteStatus.ABANDONED,
            run_state=AgentRunState.ABANDONED,
            offers_written=0,
            payload={"abandonment": snapshot},
        )

    # -- reply ingestion --------------------------------------------------

    def ingest_reply(
        self,
        session: Session,
        quote_id: UUID,
        reply: SupplierReply,
        *,
        received_at: datetime | None = None,
    ) -> None:
        """:class:`titrate.orchestration.scheduler.ReplyIngestor`, exactly.

        Returns nothing and — apart from the one case noted on
        :meth:`merge_reply_into` — commits nothing: the scheduler commits after
        this returns, deliberately, because a received reply is a fact
        independent of the round that then reasons about it.
        """
        self.merge_reply_into(session, quote_id, reply, received_at=received_at)

    def merge_reply_into(
        self,
        session: Session,
        quote_id: UUID,
        reply: SupplierReply,
        *,
        received_at: datetime | None = None,
    ) -> ReplyMerged:
        """Merge one supplier reply into the quotation — spec §4.6.

        Six things happen, in this order, and each is load-bearing:

        1.  The reply becomes a document (:class:`ReplyExtractor`).
        2.  :func:`~titrate.decision.merge.merge_reply` decides what changed,
            measured against **the outstanding set**, not against activity. A
            reply supplying three fields nobody asked for has made no progress
            (spec §4.3 rule 5 would otherwise be unreachable).
        3.  Filled values are written to the line rows. Contradicted values are
            not: spec §4.6 keeps both and overwrites neither.
        4.  The no-progress streak moves, one way or the other.
        5.  Risk is re-evaluated. Nothing else in the system does this, so
            without it a reply introducing a price outside the band would be
            invisible until a human happened to look. Contradicted prices are
            persisted in the same evaluation as ``PRICE_REVISED_MID_THREAD``.
        6.  A contradiction escalates. That path — and only that path — commits,
            because an escalation is a decision and spec §4.4 step 3 requires a
            decision to be durable before its execution.
        """
        at = received_at if received_at is not None else self._clock.now()
        self._ensure_run(session, quote_id)
        state = build_state(session, quote_id, self._settings)
        quote = self._require_quote(session, quote_id)

        existing = quote_document(quote)
        result = merge_reply(existing, self._extract(existing, reply), state.outstanding_fields)
        self._write_merged_lines(session, quote, result)

        run = (
            self._runs.reset_no_progress(session, quote_id)
            if result.made_progress
            else self._runs.record_no_progress(session, quote_id)
        )
        self._runs.set_outstanding_fields(session, quote_id, result.outstanding)
        self._reevaluate_risk(session, quote, result, at=at, round_no=run.round_no)
        merge_event_id = self._persist_merge(session, quote_id, reply, result, at=at)

        if quote.status is QuoteStatus.AWAITING_SUPPLIER:
            for target in _REPLY_PATH:
                self._quotes.transition(
                    session,
                    quote_id,
                    target,
                    reason=f"supplier replied in round {reply.round_no}",
                    payload={
                        "merge_event_id": merge_event_id,
                        "filled": _fields_json(result.filled),
                    },
                )

        escalation = result.escalation()
        review_task_id: UUID | None = None
        if escalation is not None:
            # Re-built rather than reused: the decision snapshot must describe
            # the quotation *after* the merge, or a reviewer replaying the policy
            # against it gets a different action.
            after = build_state(session, quote_id, self._settings)
            review_task_id = self._execute(session, after, escalation, now=at).review_task_id

        return ReplyMerged(
            quote_id=quote_id,
            made_progress=result.made_progress,
            filled=result.filled,
            outstanding=result.outstanding,
            contradictions=result.contradictions,
            consecutive_no_progress=run.consecutive_no_progress,
            merge_event_id=merge_event_id,
            escalated=escalation is not None,
            review_task_id=review_task_id,
        )

    def receive_reply(
        self,
        session: Session,
        quote_id: UUID,
        reply: SupplierReply,
        *,
        received_at: datetime | None = None,
    ) -> RoundOutcome | None:
        """Ingest a reply and re-enter the loop — plan.md Prompt 29's "re-enters run_round".

        For a caller that is not the scheduler. The scheduler keeps the two apart
        on purpose (it collects, commits, then runs its own round), so this is
        the composed form rather than the only form. ``None`` means the merge
        itself escalated: the quotation is with a human and a further round would
        decide about a quotation that is no longer the agent's.
        """
        merged = self.merge_reply_into(session, quote_id, reply, received_at=received_at)
        session.commit()
        if merged.escalated:
            return None
        return self.run_round(session, quote_id)

    def _write_merged_lines(self, session: Session, quote: Quote, result: MergeResult) -> None:
        """Persist the values the reply filled, and nothing else.

        Only ``result.filled`` — a contradicted field keeps the value we already
        held (spec §4.6 rule 2), and a field the reply did not mention is not
        cleared. Values are read off the *merged* document rather than off the
        reply, so anything the merge normalised on the way through is what lands
        in the column.
        """
        merged_by_no = {line.line_no: line for line in result.merged.lines}
        rows_by_no = {line.line_no: line for line in quote.lines}
        for line_no, names in result.filled.items():
            merged_line = merged_by_no[line_no]
            values = {
                name: getattr(merged_line, name) for name in names if name in EXTRACTED_LINE_COLUMNS
            }
            if values:
                self._quotes.update_line(session, rows_by_no[line_no].id, **values)

    def _reevaluate_risk(
        self, session: Session, quote: Quote, result: MergeResult, *, at: datetime, round_no: int
    ) -> RiskReport:
        """Re-run spec §8's rules over the merged quotation, plus the contradictions.

        One evaluation, one ``created_at_virtual``: the state builder reads only
        the rows carrying the maximum, so a contradiction written in a second
        pass would hide every rule finding of the first.

        The contradiction findings are built here rather than by
        :func:`~titrate.decision.risk.rules.price_revised_mid_thread`, and that is
        a consequence of spec §4.6 rather than a shortcut. The rule compares the
        line's current price against a previous one — but the merge deliberately
        does **not** overwrite a contradicted value, so the row still holds the
        first price and the pair "current vs previous" does not exist on it. What
        does exist is the contradiction itself, with both numbers, and this is
        where it becomes the blocking finding a reviewer sees.
        """
        context = build_context(
            session,
            quote_id=quote.id,
            as_of=at,
            # The configured thresholds, not the pure layer's defaults: a
            # deployment that raised min_shelf_life_months would otherwise have
            # the first evaluation obey it and every re-evaluation ignore it.
            thresholds=RiskThresholds.from_settings(self._settings.risk),
        )
        report = evaluate(context)
        contradictions = self._contradiction_findings(quote, result, round_no=round_no)
        if contradictions:
            report = RiskReport(tuple(report) + contradictions)
        persist_risk(report, session, quote_id=quote.id, evaluated_at_virtual=at)
        session.flush()
        return report

    @staticmethod
    def _contradiction_findings(
        quote: Quote, result: MergeResult, *, round_no: int
    ) -> tuple[RiskFinding, ...]:
        """Contradicted unit prices, as ``PRICE_REVISED_MID_THREAD`` findings.

        Only ``unit_price``: :class:`~titrate.decision.risk.codes.RuleCode` is
        spec §8.1's closed set and ``risk_finding.rule_code`` is a ``CHECK``
        rendered from it, so a contradicted shelf life has no code to be filed
        under. It is not lost — every contradiction is on the ``MERGE`` event and
        in the ``CONTRADICTORY_VALUE`` review task — but it does not block, and
        that asymmetry is spec §8.1's, not this module's.
        """
        by_no = {line.line_no: line for line in quote.lines}
        findings: list[RiskFinding] = []
        for item in result.contradictions:
            if item.field != "unit_price" or item.line_no is None:
                continue
            line = by_no.get(item.line_no)
            if line is None:  # pragma: no cover - the merge matched it to a line
                continue
            label = f"line {item.line_no}"
            currency = line.currency or ""
            findings.append(
                RiskFinding(
                    rule_code=str(RuleCode.PRICE_REVISED_MID_THREAD),
                    severity=Severity.BLOCKING,
                    line_id=line.id,
                    observed_value=f"{label}: now {currency} {item.incoming}".strip(),
                    expected_bound=f"{currency} {item.existing}".strip()
                    + f", as quoted before round {round_no}",
                    message=(
                        f"{label} was quoted at {currency} {item.existing} and the reply in "
                        f"round {round_no} states {currency} {item.incoming}. Confirm with the "
                        "supplier which price stands; the agent will not choose between them."
                    ),
                )
            )
        return tuple(findings)

    # -- the thread -------------------------------------------------------

    def chase_for(self, session: Session, quote_id: UUID, round_no: int) -> str | None:
        """The text of the chase drafted for ``round_no``, or ``None`` if there is none.

        :class:`titrate.orchestration.scheduler.ChaseSource`, satisfied. Seam I7
        forbids handing the simulator the outstanding-field list, so the prose is
        the only channel by which a supplier — real or simulated — learns what
        was asked, and ``approval_task`` is where that prose lives.

        A reviewer's edit wins over the draft, because that is what a supplier
        would have received. **Nothing wires this into the scheduler yet**: doing
        so replaces ``recording.SCRIPTED_CHASES`` and therefore invalidates the
        seven committed conversations, which is a re-recording decision with a
        price on it (see this wave's HANDOFF), not a wiring decision.
        """
        task = session.execute(
            select(ApprovalTask)
            .where(ApprovalTask.quote_id == quote_id, ApprovalTask.round_no == round_no)
            .limit(1)
        ).scalar_one_or_none()
        if task is None:
            return None
        return task.edited_body or task.draft_body

    def thread_for(
        self, session: Session, quote_id: UUID, round_no: int | None = None
    ) -> tuple[Message, ...]:
        """The correspondence so far, oldest first — agent turns and supplier turns.

        Reconstructed from the two rows that hold the words: ``approval_task``
        carries what we wrote (there is nowhere else — a chase is a draft until a
        human approves it) and the ``MERGE`` event carries what they wrote,
        including the structured ``supplied`` triples the next round's drafter
        digests. ``round_no`` bounds it exclusively, so "the thread before round
        3" is what round 3's chase is written against.

        This is also what the scheduler's ``SimulatedSupplier(history=...)``
        wants: the ``contradictory`` persona revises a price it can only know
        about by reading its own earlier turn.
        """
        messages: list[Message] = []
        drafts = session.execute(
            select(ApprovalTask)
            .where(ApprovalTask.quote_id == quote_id)
            .order_by(ApprovalTask.round_no)
        ).scalars()
        for draft in drafts:
            if round_no is not None and draft.round_no >= round_no:
                continue
            messages.append(
                Message(
                    role=MessageRole.AGENT,
                    round_no=draft.round_no,
                    body=draft.edited_body or draft.draft_body,
                    sent_at_virtual=draft.created_at_virtual,
                )
            )

        merges = session.execute(
            select(QuoteEvent)
            .where(
                QuoteEvent.quote_id == quote_id,
                QuoteEvent.event_type == QuoteEventType.MERGE.value,
            )
            .order_by(QuoteEvent.created_at_real)
        ).scalars()
        for event in merges:
            payload = event.payload.get("reply") or {}
            reply_round = int(payload.get("round_no", 0))
            if round_no is not None and reply_round >= round_no:
                continue
            messages.append(
                Message(
                    role=MessageRole.SUPPLIER,
                    round_no=reply_round,
                    body=str(payload.get("body", "")),
                    sent_at_virtual=event.created_at_virtual,
                    supplied=tuple(
                        SuppliedField.from_dict(item) for item in payload.get("supplied", ())
                    ),
                )
            )

        # Round first, then the agent's turn before the supplier's: within one
        # round we wrote and they answered, and a digest that reversed them would
        # tell the drafter it was replying to itself.
        return tuple(
            sorted(messages, key=lambda m: (m.round_no, 0 if m.role is MessageRole.AGENT else 1))
        )

    # -- the events -------------------------------------------------------

    def _require_quote(self, session: Session, quote_id: UUID) -> Quote:
        quote = self._quotes.get_with_lines(session, quote_id)
        if quote is None:  # pragma: no cover - build_state already raised on this
            raise QuoteNotFound(quote_id)
        return quote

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

    def _persist_escalation(
        self,
        session: Session,
        quote_id: UUID,
        action: Escalate,
        task: ReviewTask,
        *,
        flagged: Mapping[str, list[str]],
        at: datetime,
    ) -> UUID:
        """The ``ESCALATION`` row — spec §10.1's own event type, finally written.

        Distinct from the ``ACTION`` row on purpose: ``ACTION`` is "what this
        round did", one per round, and an escalation is a thing that happened to
        the *quotation* and that a reviewer's queue is built from.
        """
        event = QuoteEvent(
            quote_id=quote_id,
            event_type=QuoteEventType.ESCALATION.value,
            payload=_jsonable(
                {
                    "reason": action.reason.value,
                    "review_task_id": task.id,
                    "flagged_fields": dict(flagged),
                    "detail": dict(action.detail),
                }
            ),
            created_at_virtual=at,
        )
        session.add(event)
        session.flush()
        return event.id

    def _persist_merge(
        self,
        session: Session,
        quote_id: UUID,
        reply: SupplierReply,
        result: MergeResult,
        *,
        at: datetime,
    ) -> UUID:
        """The ``MERGE`` row: the reply, and what merging it changed.

        The reply's own body and ``supplied`` triples are carried because this is
        the only record of the supplier's words in the database — and
        :meth:`thread_for` reads them back to rebuild the correspondence for the
        next round's drafter.
        """
        event = QuoteEvent(
            quote_id=quote_id,
            event_type=QuoteEventType.MERGE.value,
            payload=_jsonable(
                {
                    "reply": {
                        "round_no": reply.round_no,
                        "persona": str(reply.persona),
                        "body": reply.body,
                        "supplied": [item.to_dict() for item in reply.supplied],
                        "received_at_virtual": at,
                    },
                    "filled": _fields_json(result.filled),
                    "document_filled": sorted(result.document_filled),
                    "made_progress": result.made_progress,
                    "outstanding": _fields_json(result.outstanding),
                    "contradictions": [item.as_json() for item in result.contradictions],
                    "unmatched_lines": list(result.unmatched_lines),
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
    payload: dict[str, Any] = field(default_factory=dict)
    approval_task_id: UUID | None = None
    review_task_id: UUID | None = None


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Await ``coro`` from synchronous code, loop or no loop.

    A round is synchronous because Celery tasks are, and drafting (seam I2) is
    ``async``. ``asyncio.run`` alone would explode when a caller already has a
    loop running — an async test, or a future FastAPI-hosted demo — so a running
    loop gets its own thread instead. The coroutine touches no session; only the
    draft comes back across.

    A near-twin of ``scheduler._run_sync``. Not shared: ``scheduler`` imports
    this module, so a helper in either one is a cycle, and duplicating ten lines
    beats inverting that dependency. Seam I8's wave should lift both into
    ``infra/``; see this wave's HANDOFF.
    """
    import asyncio  # noqa: PLC0415 - only this helper needs it

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

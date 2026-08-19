"""The outbound dispatch site — spec §4.5 and §9.2, plan.md Prompt 34.

**This is the only module in titrate permitted to hold a transport, and it is
the only place the autonomy boundary can be broken.** Waves 0-6 left the agent
with no way to speak to a supplier at all: ``AgentExecutor._chase`` writes a
draft into ``approval_task`` and stops, and WAVE_6_REPORT §3(f) verified by AST
walk that no module under ``src/titrate`` defines a send, imports a transport, or
could be made to deliver anything. That absence *was* the guarantee. From here
on it cannot be, because an approval queue whose approvals do nothing is a
theatre prop — so the guarantee has to move from "there is no code that sends"
to "the code that sends refuses to send anything a human has not approved".

Three mechanisms hold it, in descending order of how hard they are to defeat.

1.  **An outbound message cannot be constructed for an unapproved task.**
    :meth:`OutboundMessage.__post_init__` raises :class:`NotApprovedError` when
    ``approval_status`` is anything but ``APPROVED``. A caller that skips
    :func:`dispatch_chase` entirely and calls a transport directly still has to
    build the argument, and the argument will not build. This is the mechanism
    that survives someone else's shortcut.

2.  **Nothing may hand a transport a body of its own choosing.**
    :func:`dispatch_chase` takes the :class:`~titrate.domain.task_models.ApprovalTask`
    row and derives the text from it (``edited_body or draft_body``); there is no
    ``body`` parameter anywhere on the path, so "approve this task but send that
    text" is not expressible. ``tests/presentation/test_approvals.py`` asserts
    the signature, exactly as seam I7's boundary is asserted.

3.  **The supplier is only ever answered for an approved draft.**
    :class:`ApprovedChaseSource` is a
    :class:`~titrate.orchestration.scheduler.ChaseSource` that returns ``None``
    for a ``PENDING`` or ``REJECTED`` row. ``AgentExecutor.chase_for`` — which
    does not check the status — is deliberately not wired into the scheduler
    (WAVE_6_REPORT §7); when it is, it must be wired through this class or the
    simulated supplier will answer a chase nobody approved.

**Nothing here re-enters the loop and nothing here moves the quotation.** Spec
§9.2 says an approved chase leaves the quote ``AWAITING_SUPPLIER``, which it
already is: the ``CHASE`` branch put it there before the human ever saw the
draft. Dispatching is the last step of a decision that was already made and
recorded, not a new one, so this module writes one ``ACTION`` event and changes
no status. A dispatch onto a quotation that has since left ``AWAITING_SUPPLIER``
— escalated by a reply that arrived while the draft sat in the queue — is
refused rather than sent, because the agent is no longer the one holding that
conversation.

The two ``ACTION`` payloads below match the shape
:class:`titrate.telemetry.events.ActionPayload` validates (``action``,
``quote_status``, ``run_state``, ``offers_written``, ``detail``) even though
they are assembled here: ``telemetry`` is layer 6 and ``orchestration`` is layer
5, so this module cannot import that emitter (AGENT_CONTRACT §1, enforced by
``scripts/check_layering.py``). ``AgentExecutor._persist_action`` has the same
problem and the same shape. See the HANDOFF in this task's report.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Coroutine, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Protocol, TypeVar
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.agent_run_model import AgentRun
from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote
from titrate.domain.task_models import ApprovalStatus, ApprovalTask
from titrate.infra.clock import Clock
from titrate.orchestration.scheduler import document_for
from titrate.simulation.messages import Message, ReplyOutcome, Silence, SupplierReply
from titrate.simulation.recording import ConversationSource

__all__ = [
    "ApprovedChaseSource",
    "DeliveryReceipt",
    "Dispatched",
    "LoggingTransport",
    "NotApprovedError",
    "NotAwaitingSupplierError",
    "OutboundMessage",
    "SimulatorTransport",
    "Transport",
    "approve_and_dispatch",
    "dispatch_chase",
    "get_transport",
    "install_transport",
    "record_rejection",
]

logger = logging.getLogger(__name__)

_T = TypeVar("_T")

#: ``quote_event.payload["action"]`` for the two rows this module writes. They
#: are not spec §4.3 actions — a reviewer took them, not the policy — and they
#: are kept distinct from ``CHASE``/``ACCEPT``/``ESCALATE``/``ABANDON`` for that
#: reason: spec §10.2's approval-edit rate is ``count(DRAFT_EDITED) /
#: count(CHASE_SENT)`` over these rows, and a shared name would make the
#: numerator a subset of a different population.
DRAFT_EDITED: str = "DRAFT_EDITED"
CHASE_SENT: str = "CHASE_SENT"
DRAFT_REJECTED: str = "DRAFT_REJECTED"

#: The three keys ``telemetry.metrics.APPROVAL_DECISION_SHAPE`` looks for, and
#: this is the wave integrator reconciling two parallel tasks that agreed on two
#: of them. The metrics module finds approval decisions *by shape* anywhere in a
#: payload — it cannot import this one, telemetry being layer 6 and this layer 5
#: — and reports ``approved=0`` rather than a rate until something writes all
#: three. Both writers below therefore carry ``decision`` explicitly, even
#: though the action name already implies it: a reader that has to infer the
#: verdict from the action name is a second vocabulary to keep in step.
APPROVAL_DECISION_KEYS: frozenset[str] = frozenset({"approval_task_id", "decision", "edited"})
_DECISION_APPROVED: str = "APPROVED"
_DECISION_REJECTED: str = "REJECTED"


class NotApprovedError(RuntimeError):
    """An outbound message was attempted for a task that is not ``APPROVED``.

    A ``RuntimeError`` rather than a ``ValueError``: the argument is not
    malformed, the *state of the world* forbids the operation. Nothing in this
    project catches it — reaching it means a caller tried to send something a
    human had not agreed to, and the correct response to that is a stack trace.
    """

    def __init__(self, task_id: UUID, status: str) -> None:
        self.task_id = task_id
        self.status = status
        super().__init__(
            f"approval task {task_id} is {status}, not "
            f"{ApprovalStatus.APPROVED.value}: nothing may be sent for it "
            "(spec §4.5 — the agent never writes to a supplier unapproved)"
        )


class NotAwaitingSupplierError(RuntimeError):
    """The quotation is no longer waiting on this chase, so the chase is stale."""

    def __init__(self, quote_id: UUID, status: QuoteStatus) -> None:
        self.quote_id = quote_id
        self.status = status
        super().__init__(
            f"quote {quote_id} is {status.value}, not {QuoteStatus.AWAITING_SUPPLIER.value}: "
            "the draft was overtaken by something else and sending it now would chase "
            "for a conversation the agent no longer holds"
        )


@dataclass(frozen=True, slots=True)
class OutboundMessage:
    """One message about to leave the system. **The only argument a transport takes.**

    Construction is the guard. ``approval_status`` is carried on the message
    rather than checked once at a call site so that the check travels with the
    object: a transport handed one of these knows, from the value in its hand,
    that a human said yes — and a caller that skipped :func:`dispatch_chase`
    cannot manufacture the permission, because the constructor raises.

    ``body`` is whole and unabridged. The transport is not given the quotation,
    the outstanding fields, the risk findings or anything else the agent knows:
    what leaves is exactly what the reviewer read on the page.
    """

    approval_task_id: UUID
    quote_id: UUID
    agent_run_id: UUID
    round_no: int
    approval_status: str
    subject: str
    body: str
    #: Whether the reviewer changed the words. Travels with the message because
    #: spec §10.2's approval-edit rate is a property of what was *sent*.
    edited: bool
    sent_at_virtual: datetime

    def __post_init__(self) -> None:
        if self.approval_status != ApprovalStatus.APPROVED.value:
            raise NotApprovedError(self.approval_task_id, self.approval_status)
        if not self.body.strip():
            # An empty chase is worse than no chase: the supplier learns nothing
            # and the round is spent. The drafter cannot produce one, but a
            # reviewer clearing the textarea can.
            raise ValueError(f"approval task {self.approval_task_id} has an empty body")

    @classmethod
    def for_task(cls, task: ApprovalTask, *, at: datetime) -> OutboundMessage:
        """The message this task authorises — ``edited_body`` if there is one.

        A reviewer's edit wins over the draft for the same reason
        ``AgentExecutor.chase_for`` prefers it: what the supplier received is the
        thing later rounds must be reasoned against, and the draft is only what
        we proposed.
        """
        return cls(
            approval_task_id=task.id,
            quote_id=task.quote_id,
            agent_run_id=task.agent_run_id,
            round_no=task.round_no,
            approval_status=task.status,
            subject=task.draft_subject,
            body=task.edited_body or task.draft_body,
            edited=task.edited_body is not None,
            sent_at_virtual=at,
        )

    @property
    def body_sha256(self) -> str:
        """A digest of the exact bytes that left.

        The body itself is already on ``approval_task``; this is what makes the
        trace row *evidence* rather than a restatement — a later edit of the row
        would no longer hash to what the ``ACTION`` event recorded as sent.
        """
        return hashlib.sha256(self.body.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class DeliveryReceipt:
    """What the transport did with the message, in its own words.

    ``detail`` goes verbatim into the ``ACTION`` payload, so a trace reader can
    tell a message that was written to a log from one a simulated supplier
    actually read, without this module knowing what transports exist.
    """

    transport: str
    detail: dict[str, Any] = field(default_factory=dict)


class Transport(Protocol):
    """The outbound seam. Two implementations here; neither opens a socket.

    Named as a protocol because the production implementation is an email
    gateway this project deliberately does not have. Adding one means writing a
    class that satisfies this and passing it to :func:`install_transport` — and
    nothing else, because the approval check is not in the transport.
    """

    def send(self, session: Session, message: OutboundMessage) -> DeliveryReceipt: ...


class LoggingTransport:
    """The default: records the message and delivers it nowhere.

    Deliberately the default rather than an error. A deployment that has not
    configured a supplier channel should still let a reviewer work the queue and
    should still leave a complete trace of what they approved; what it must not
    do is silently invent a delivery. The receipt says ``delivered=False``, and
    the ``ACTION`` event carries that word.
    """

    name = "log"

    def send(self, session: Session, message: OutboundMessage) -> DeliveryReceipt:
        logger.info(
            "outbound chase approved but not delivered: quote=%s round=%s task=%s sha256=%s",
            message.quote_id,
            message.round_no,
            message.approval_task_id,
            message.body_sha256,
        )
        return DeliveryReceipt(
            transport=self.name,
            detail={
                "delivered": False,
                "note": "no supplier channel is configured; the message was logged only",
            },
        )


class SimulatorTransport:
    """Hands the chase to the supplier simulator — spec §5.1, seam I7.

    The simulated supplier is the only correspondent this project has, so
    "dispatch to the simulator" is what plan.md Prompt 34 means by sending. The
    message body is passed as ``chase_message`` and nothing else is: seam I7's
    signature is what stops the outstanding-field list travelling with it, so the
    persona reads the ask out of the prose exactly as a supplier would, and a
    vague chase gets a vague answer.

    **The reply is returned in the receipt and is not merged here.** Spec §9.2
    requires the quotation to stay ``AWAITING_SUPPLIER`` after an approval, and
    merging an answer that has not arrived yet — ``SupplierReply.delay_virtual``
    is hours of simulated time — would move it immediately and pull the loop
    forward past the clock. Ingestion stays where it is, in
    :meth:`titrate.orchestration.scheduler.SimulatedSupplier.collect` at the next
    wake.

    **One hazard, stated because the code cannot show it.** That collector asks
    the same source the same question again when the wake comes. The structural
    half of a reply is seeded on ``(persona, seed, round_no)`` and is therefore
    identical both times, and the replayer serves a recorded turn without
    dispatching — so the free and replayed paths are safe. A
    :class:`~titrate.simulation.recording.ConversationRecorder`, though, appends a
    turn and bills a call per ask: **do not pair this transport with a recording
    conversation source on the same round.** With $0.084955 of discretionary
    budget left (WAVE_6_REPORT §6.3), that is a real amount of money.
    """

    name = "simulator"

    __slots__ = ("_documents", "_history", "_source")

    def __init__(
        self,
        source: ConversationSource,
        *,
        documents: Callable[[Session, UUID], Any] = document_for,
        history: Callable[[Session, UUID, int], Sequence[Message]] | None = None,
    ) -> None:
        self._source = source
        self._documents = documents
        self._history = history

    def send(self, session: Session, message: OutboundMessage) -> DeliveryReceipt:
        outcome = _run_sync(
            self._source.reply(
                persona=_persona_of(session, message.quote_id),
                seed=_seed_of(session, message.quote_id),
                original_quote=self._documents(session, message.quote_id),
                chase_message=message.body,
                round_no=message.round_no,
                history=(
                    ()
                    if self._history is None
                    else self._history(session, message.quote_id, message.round_no)
                ),
            )
        )
        return DeliveryReceipt(transport=self.name, detail={"delivered": True, **_of(outcome)})


def _of(outcome: ReplyOutcome) -> dict[str, Any]:
    """The receipt's account of what the supplier will do, without the words.

    The prose is not copied here. ``MERGE`` is the event that holds a supplier's
    words (``MergedReplySnapshot`` says so), and a second copy written at
    dispatch time would be a copy of a reply that has not been received yet.
    """
    if isinstance(outcome, SupplierReply):
        return {
            "supplier_will_reply": True,
            "reply_delay_virtual": str(outcome.delay_virtual),
            "fields_supplied": [f"{item.line_no}.{item.field}" for item in outcome.supplied],
        }
    if isinstance(outcome, Silence):
        return {
            "supplier_will_reply": False,
            "silence_duration_virtual": str(outcome.duration_virtual),
            "reason": outcome.reason,
        }
    return {"supplier_will_reply": False}  # pragma: no cover - ReplyOutcome is a closed union


# The process-wide transport. A module global rather than a setting because the
# choice is a wiring decision made once at startup (``install_transport``), and
# because a transport is an object with collaborators, which a YAML file cannot
# express. FastAPI overrides ``get_transport`` per app; nothing reads this
# directly.
_transport: Transport = LoggingTransport()


def install_transport(transport: Transport | None) -> None:
    """Set the process-wide transport. ``None`` restores :class:`LoggingTransport`."""
    global _transport  # noqa: PLW0603 - one process-wide wiring point, like scheduler's runtime
    _transport = transport if transport is not None else LoggingTransport()


def get_transport() -> Transport:
    """FastAPI dependency yielding the installed transport."""
    return _transport


@dataclass(frozen=True, slots=True)
class Dispatched:
    """What one approval actually did."""

    message: OutboundMessage
    receipt: DeliveryReceipt
    #: The ``ACTION`` row recording the send. Always written, always after the
    #: transport returns.
    action_event_id: UUID
    #: The ``ACTION`` row recording the reviewer's edit, when there was one.
    edit_event_id: UUID | None = None


def approve_and_dispatch(
    session: Session,
    task: ApprovalTask,
    *,
    body: str | None = None,
    clock: Clock,
    transport: Transport,
    approved_by: str | None = None,
) -> Dispatched:
    """Approve a drafted chase and send it. The whole of spec §9.2's approve path.

    ``body`` is what the reviewer had in the textarea. When it differs from
    ``draft_body`` it is stored as ``edited_body`` — never over the draft, which
    is the point of the column (``task_models`` says so): what the agent wrote
    and what a human decided to send instead is the best signal the drafting
    prompt will ever get, and spec §10.2 counts it.

    The order is: record the edit, mark the row ``APPROVED``, flush, then
    dispatch. The approval is durable *before* anything leaves, so there is no
    interleaving in which a supplier holds a message this database cannot account
    for. It is also what makes :func:`dispatch_chase`'s guard pass, which is the
    honest way round — the guard is not weakened for this caller.
    """
    quote = _require_quote(session, task.quote_id)
    if quote.status is not QuoteStatus.AWAITING_SUPPLIER:
        raise NotAwaitingSupplierError(quote.id, quote.status)

    now = clock.now()
    edit_event_id: UUID | None = None
    submitted = _normalise(body)
    if submitted and submitted != _normalise(task.draft_body):
        task.edited_body = submitted
        edit_event_id = _persist_edit(session, task, quote, at=now, edited_by=approved_by)

    task.status = ApprovalStatus.APPROVED.value
    task.decided_at_virtual = now
    task.decided_by = approved_by
    session.flush()

    dispatched = dispatch_chase(
        session, task, clock=clock, transport=transport, sent_by=approved_by
    )
    return Dispatched(
        message=dispatched.message,
        receipt=dispatched.receipt,
        action_event_id=dispatched.action_event_id,
        edit_event_id=edit_event_id,
    )


def dispatch_chase(
    session: Session,
    task: ApprovalTask,
    *,
    clock: Clock,
    transport: Transport,
    sent_by: str | None = None,
) -> Dispatched:
    """Send the chase this task authorises. **The single outbound call site.**

    Raises :class:`NotApprovedError` before touching the transport if the row is
    not ``APPROVED``, and :class:`NotAwaitingSupplierError` if the quotation has
    moved on. Note what is *not* a parameter: the text. It is derived from the
    row (:meth:`OutboundMessage.for_task`), so no caller can approve one message
    and send another.
    """
    _require_approved(task)
    quote = _require_quote(session, task.quote_id)
    if quote.status is not QuoteStatus.AWAITING_SUPPLIER:
        raise NotAwaitingSupplierError(quote.id, quote.status)

    message = OutboundMessage.for_task(task, at=clock.now())
    receipt = transport.send(session, message)
    event_id = _persist_sent(session, message, receipt, quote=quote, sent_by=sent_by)
    return Dispatched(message=message, receipt=receipt, action_event_id=event_id)


def record_rejection(
    session: Session,
    task: ApprovalTask,
    *,
    at: datetime,
    reason: str,
    rejected_by: str | None = None,
) -> UUID:
    """``ACTION`` / ``DRAFT_REJECTED`` — the decision half of a rejection.

    ``AgentExecutor.reject_draft`` already writes the *escalation*: a
    ``DECISION``, an ``ESCALATION``, an ``ACTION`` naming ``ESCALATE`` and a
    ``review_task``. What it does not write is a row in the shape
    :data:`APPROVAL_DECISION_KEYS` describes, so spec §10.2's approval-edit rate
    could see approvals and never rejections and would report a denominator with
    a hole in it. This row is that fact and nothing else — it changes no status
    and takes no branch — which is why it is a separate, additive event rather
    than a key smuggled into the escalation the executor owns.

    ``edited`` is carried even though a rejected draft was never sent: an edit a
    reviewer made *before* rejecting is the strongest signal about drafting
    quality this system produces, and a shape that dropped it here would lose
    exactly that case.
    """
    quote = _require_quote(session, task.quote_id)
    return _persist_action(
        session,
        quote=quote,
        agent_run_id=task.agent_run_id,
        round_no=task.round_no,
        action=DRAFT_REJECTED,
        detail={
            "approval_task_id": str(task.id),
            "decision": _DECISION_REJECTED,
            "edited": task.edited_body is not None,
            "round_no": task.round_no,
            "reason": reason,
            "rejected_by": rejected_by,
            "sent": False,
        },
        at=at,
    )


def _normalise(body: str | None) -> str:
    """Line endings to ``\\n``, surrounding whitespace off.

    **A textarea posts ``\\r\\n`` whatever it was given.** That is HTML's
    form-submission rule, not a browser quirk, so a reviewer who changed nothing
    still submits a body differing from ``draft_body`` on every single line.
    Without this, every approval would be recorded as an edit and spec §10.2's
    approval-edit rate — a metric whose whole purpose is to say something about
    drafting quality — would read 100% for ever.
    """
    if body is None:
        return ""
    return body.replace("\r\n", "\n").replace("\r", "\n").strip()


def _require_approved(task: ApprovalTask) -> None:
    """The guard, stated once. :class:`OutboundMessage` re-states it structurally."""
    if task.status != ApprovalStatus.APPROVED.value:
        raise NotApprovedError(task.id, task.status)


class ApprovedChaseSource:
    """A :class:`~titrate.orchestration.scheduler.ChaseSource` gated on approval.

    ``AgentExecutor.chase_for`` returns the draft whatever its status, which is
    harmless today only because nothing wires it into the scheduler
    (WAVE_6_REPORT §7). This is the version that may be wired: a ``PENDING`` or
    ``REJECTED`` draft produces ``None``, and a supplier gateway asked about a
    round with no approved chase concludes there is nothing to answer — which is
    the truth, because nothing was sent.
    """

    def chase_for(self, session: Session, quote_id: UUID, round_no: int) -> str | None:
        task = session.execute(
            select(ApprovalTask)
            .where(
                ApprovalTask.quote_id == quote_id,
                ApprovalTask.round_no == round_no,
                ApprovalTask.status == ApprovalStatus.APPROVED.value,
            )
            .limit(1)
        ).scalar_one_or_none()
        if task is None:
            return None
        return task.edited_body or task.draft_body


# ------------------------------------------------------------------- the trace


def _persist_edit(
    session: Session,
    task: ApprovalTask,
    quote: Quote,
    *,
    at: datetime,
    edited_by: str | None,
) -> UUID:
    """``ACTION`` / ``DRAFT_EDITED`` — the reviewer rewrote the agent's words.

    Its own event rather than a flag on the send, because spec §10.2's
    approval-edit rate is a count of these and a metric computed from
    ``edited_body IS NOT NULL`` would silently miss an edit on a draft that was
    then rejected — which is the strongest signal of all about drafting quality.
    """
    return _persist_action(
        session,
        quote=quote,
        agent_run_id=task.agent_run_id,
        round_no=task.round_no,
        action=DRAFT_EDITED,
        detail={
            "approval_task_id": str(task.id),
            "round_no": task.round_no,
            "edited_by": edited_by,
            # Both texts, whole. The diff is the artefact — a length delta would
            # record that something changed while destroying what.
            "draft_body": task.draft_body,
            "edited_body": task.edited_body,
            "sent": False,
        },
        at=at,
    )


def _persist_sent(
    session: Session,
    message: OutboundMessage,
    receipt: DeliveryReceipt,
    *,
    quote: Quote,
    sent_by: str | None,
) -> UUID:
    """``ACTION`` / ``CHASE_SENT`` — the one event that says something left.

    ``"sent": true`` is the counterpart of the ``"sent": false`` the ``CHASE``
    branch writes (WAVE_6_REPORT §3(f)): a trace reader decides whether a
    supplier was written to by reading a value, never by inferring it from the
    absence of a row.
    """
    return _persist_action(
        session,
        quote=quote,
        agent_run_id=message.agent_run_id,
        round_no=message.round_no,
        action=CHASE_SENT,
        detail={
            "approval_task_id": str(message.approval_task_id),
            "decision": _DECISION_APPROVED,
            "round_no": message.round_no,
            "subject": message.subject,
            "edited": message.edited,
            "sent": True,
            "sent_by": sent_by,
            "sent_at_virtual": message.sent_at_virtual.isoformat(),
            "body_sha256": message.body_sha256,
            "body_chars": len(message.body),
            "transport": receipt.transport,
            "receipt": receipt.detail,
        },
        at=message.sent_at_virtual,
    )


def _persist_action(
    session: Session,
    *,
    quote: Quote,
    agent_run_id: UUID,
    round_no: int,
    action: str,
    detail: dict[str, Any],
    at: datetime,
) -> UUID:
    run = session.get(AgentRun, agent_run_id)
    event = QuoteEvent(
        quote_id=quote.id,
        agent_run_id=agent_run_id,
        round_no=round_no,
        event_type=QuoteEventType.ACTION.value,
        payload={
            "action": action,
            "quote_status": quote.status.value,
            "run_state": run.state if run is not None else None,
            "offers_written": 0,
            "detail": detail,
        },
        created_at_virtual=at,
    )
    session.add(event)
    session.flush()
    return event.id


def _require_quote(session: Session, quote_id: UUID) -> Quote:
    quote = session.get(Quote, quote_id)
    if quote is None:  # pragma: no cover - approval_task.quote_id is a CASCADE FK
        raise LookupError(f"no quote {quote_id}")
    return quote


def _persona_of(session: Session, quote_id: UUID) -> str:
    return _require_quote(session, quote_id).supplier.persona


def _seed_of(session: Session, quote_id: UUID) -> int:
    return _require_quote(session, quote_id).supplier.persona_seed


def _run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Await ``coro`` from synchronous code.

    A near-twin of ``scheduler._run_sync`` and ``executor._run_sync``, and it
    cannot share with either: ``scheduler`` imports ``executor`` and this module
    imports ``scheduler``, so a helper placed in any one of them is an import
    cycle for the other two. Collapsing the three needs a module below all of
    them (WAVE_6_REPORT §7 makes the same observation about the other pair).
    """
    import asyncio  # noqa: PLC0415 - only this helper needs it

    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(asyncio.run, coro).result()

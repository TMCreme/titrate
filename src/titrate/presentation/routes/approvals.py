"""The approval queue — spec §9.2, plan.md Prompt 34.

**This is what makes spec §4.5's autonomy boundary real rather than claimed.**
The agent may read anything, decide anything and draft anything; the one thing it
may not do is speak to a supplier in the buyer's name. Waves 0-6 held that by
having no transport at all. This wave gives it one
(:mod:`titrate.orchestration.dispatch`), so from here the boundary is held by a
person clicking a button — and by the fact that the send path refuses a task the
person did not approve.

Four routes, in the shape spec §9.2 asks for and the same deliberately ugly
server-rendered Jinja2 as the review UI: no JavaScript, no CSS framework, and no
new stylesheet — every class used here is one ``presentation/static/titrate.css``
already defines for the review views.

``GET /approvals``
    The queue: quote ref, supplier, round number, the fields this chase asks
    about, and the age on the **virtual** clock.

``GET /approvals/{id}``
    The draft, in a textarea, beside the quotation it is about and the fields
    that are still outstanding — because the question a reviewer is being asked
    is *"is this the right ask?"*, and that cannot be answered from the prose
    alone.

``POST /approvals/{id}/approve``
    Approve as written or as edited, and send.

``POST /approvals/{id}/reject``
    Refuse it, which escalates the quotation with
    :attr:`~titrate.decision.agent_types.EscalationReason.DRAFT_REJECTED`.

Three things this module deliberately does not do.

**It does not send anything itself.** Every outbound path goes through
:func:`~titrate.orchestration.dispatch.approve_and_dispatch`, which lives in
``orchestration`` with the invariant. A presentation module that could reach a
transport directly would put the autonomy boundary in a template.

**It does not write a ``quote_event`` row.** The trace belongs to the layer that
owns the decision: ``dispatch`` writes the edit and the send, ``AgentExecutor``
writes the rejection's decision, escalation and action. This module's job is to
turn a form post into exactly one call.

**It offers no editable subject.** Spec §9.1's ``approval_task`` has
``edited_body`` and no ``edited_subject``, so an editable subject field would be
a control whose value is discarded on submit — worse than a read-only one, which
at least tells the truth. See this task's HANDOFF.

One implementation note that is not a design decision. The two ``POST`` routes
read their fields with :func:`_form` rather than FastAPI's ``Form(...)``, because
``Form`` requires ``python-multipart`` and this project does not depend on it —
a dependency belongs in ``pyproject.toml``, which is the wave integrator's file
(AGENT_CONTRACT §6). An HTML form posts ``application/x-www-form-urlencoded``,
which is six lines of stdlib to parse. When the dependency lands, :func:`_form`
and its two call sites collapse into ordinary ``Annotated[str, Form()]``
parameters with no other change.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import parse_qsl
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, QuoteLine, Supplier
from titrate.domain.repositories import EXTRACTED_LINE_COLUMNS
from titrate.domain.schemas import ExtractedLine
from titrate.domain.task_models import ApprovalStatus, ApprovalTask
from titrate.infra.clock import Clock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.orchestration.dispatch import (
    CHASE_SENT,
    NotAwaitingSupplierError,
    Transport,
    approve_and_dispatch,
    get_transport,
    record_rejection,
)
from titrate.orchestration.executor import AgentExecutor
from titrate.presentation.routes.review import render_age

__all__ = ["ApprovalRow", "DispatchRecord", "LineRow", "OutstandingRow", "router"]

_HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = _HERE.parent / "templates"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["approvals"])

SessionDep = Annotated[Session, Depends(get_session)]
ClockDep = Annotated[Clock, Depends(get_clock)]
SettingsDep = Annotated[Settings, Depends(get_settings)]
#: The outbound transport, as a dependency so a test — or a demo wired to the
#: simulator — replaces it with ``dependency_overrides`` rather than by patching
#: a module global. The default is ``LoggingTransport``, which delivers nothing.
TransportDep = Annotated[Transport, Depends(get_transport)]

#: What the middle column of the detail view shows about each quote line. Fewer
#: fields than the review UI's editable table on purpose: nothing is editable
#: here, and the question is "does this ask make sense against the quotation",
#: which is answered by the product and the commercial terms.
LINE_FIELDS: tuple[str, ...] = tuple(
    name for name in ExtractedLine.model_fields if name in EXTRACTED_LINE_COLUMNS
)


@dataclass(frozen=True, slots=True)
class OutstandingRow:
    """One line's worth of "what this chase is asking for"."""

    line_no: str
    fields: tuple[str, ...]

    @property
    def label(self) -> str:
        return f"line {self.line_no}: {', '.join(self.fields)}"


@dataclass(frozen=True, slots=True)
class ApprovalRow:
    """One row of ``GET /approvals``."""

    task_id: UUID
    quote_id: UUID
    quote_ref: str
    quote_short_id: str
    supplier: str
    round_no: int
    outstanding: tuple[OutstandingRow, ...]
    field_count: int
    age: str
    created_at_virtual: datetime
    cost_usd: str

    @property
    def asks_for(self) -> str:
        return " · ".join(row.label for row in self.outstanding) or "(no fields recorded)"


@dataclass(frozen=True, slots=True)
class LineRow:
    """One quote line, read-only, as the detail view shows it.

    ``missing`` — asked for and not extracted — is the ordinary case and the
    reason the chase exists. It is computed here rather than in the template
    because a set has no order, and a list of fields that reordered itself
    between two page loads would make a reviewer doubt the page.
    """

    line_no: int
    values: tuple[tuple[str, str], ...]
    outstanding: tuple[str, ...]
    missing: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DispatchRecord:
    """The ``CHASE_SENT`` event for a decided task — proof of what left, and when.

    Read back out of the trace rather than off the ``approval_task`` row on
    purpose: the row says a human approved, the event says a message was
    dispatched, and those are two different facts. A row marked ``APPROVED`` with
    no event beside it means the send failed, and the page should be able to show
    that rather than imply delivery from a status.
    """

    at_virtual: datetime
    sent_by: str
    transport: str
    edited: bool
    body_sha256: str
    body_chars: int
    receipt: str


def _quote_ref(quote: Quote) -> str:
    """The document's own name — the same handle ``routes/review.py`` shows.

    Duplicated rather than imported because it is a private helper there and
    both copies exist only because ``quote`` has no ``quote_ref`` column
    (seam I3's ``QuoteDocument.quote_ref`` is not persisted). One column would
    delete both.
    """
    name = quote.source_uri.rstrip("/").rsplit("/", 1)[-1]
    return name or str(quote.id)[:8]


def _outstanding(task: ApprovalTask) -> tuple[OutstandingRow, ...]:
    """``approval_task.outstanding_fields`` as ``{line_no: [field, ...]}`` rows.

    Sorted numerically where the key is a line number, because JSONB keys are
    strings and ``"10"`` sorts before ``"2"`` as text — a ten-line quotation
    would otherwise list its lines in an order no reviewer would expect.
    """
    fields = task.outstanding_fields or {}
    rows = [
        OutstandingRow(line_no=str(line_no), fields=tuple(str(name) for name in sorted(names)))
        for line_no, names in fields.items()
    ]
    return tuple(sorted(rows, key=lambda row: (_as_int(row.line_no), row.line_no)))


def _as_int(value: str) -> int:
    try:
        return int(value)
    except ValueError:
        return 1 << 30


def _render(value: Any) -> str:  # noqa: ANN401 - column values are genuinely open
    if value is None:
        return ""
    if isinstance(value, Decimal):
        return f"{value.normalize():f}"
    return str(value)


def _cost(task: ApprovalTask) -> str:
    """What the draft cost, including attempts the guard rejected (spec §10.2)."""
    return "—" if task.cost_usd is None else f"{Decimal(task.cost_usd):.6f}"


def _pending(task: ApprovalTask) -> bool:
    return task.status == ApprovalStatus.PENDING.value


def _dispatch_record(session: Session, task: ApprovalTask) -> DispatchRecord | None:
    event = session.execute(
        select(QuoteEvent)
        .where(
            QuoteEvent.quote_id == task.quote_id,
            QuoteEvent.event_type == QuoteEventType.ACTION.value,
            QuoteEvent.payload["action"].astext == CHASE_SENT,
            QuoteEvent.payload["detail"]["approval_task_id"].astext == str(task.id),
        )
        .order_by(QuoteEvent.created_at_real.desc())
        .limit(1)
    ).scalar_one_or_none()
    if event is None:
        return None
    detail = (event.payload or {}).get("detail") or {}
    receipt = detail.get("receipt") or {}
    return DispatchRecord(
        at_virtual=event.created_at_virtual,
        sent_by=str(detail.get("sent_by") or "—"),
        transport=str(detail.get("transport") or "—"),
        edited=bool(detail.get("edited")),
        body_sha256=str(detail.get("body_sha256") or "—"),
        body_chars=int(detail.get("body_chars") or 0),
        receipt=", ".join(f"{key}={value}" for key, value in sorted(receipt.items())) or "—",
    )


async def _form(request: Request) -> dict[str, str]:
    """The posted ``application/x-www-form-urlencoded`` fields.

    See the module docstring for why this is not ``Form(...)``. ``keep_blank_values``
    so that a cleared textarea arrives as ``""`` rather than disappearing — an
    empty body is a thing this code has an opinion about, and it cannot form one
    about a key that is not there.
    """
    content_type = request.headers.get("content-type", "").split(";")[0].strip()
    if content_type and content_type != "application/x-www-form-urlencoded":
        raise HTTPException(
            status_code=415,
            detail=(
                f"{content_type} is not supported; these forms post "
                "application/x-www-form-urlencoded"
            ),
        )
    body = (await request.body()).decode("utf-8")
    return dict(parse_qsl(body, keep_blank_values=True))


def _require_task(session: Session, task_id: UUID) -> ApprovalTask:
    task = session.get(ApprovalTask, task_id)
    if task is None:
        raise HTTPException(status_code=404, detail=f"no approval task {task_id}")
    return task


def _require_pending(task: ApprovalTask) -> None:
    """Refuse a second decision on the same draft.

    409 rather than a redirect: two reviewers on one queue is the normal case,
    and the loser of that race must be told their click did nothing rather than
    be shown a page that looks as though it worked. Without this, a double
    submit would dispatch the same chase twice.
    """
    if not _pending(task):
        raise HTTPException(
            status_code=409,
            detail=(
                f"approval task {task.id} is already {task.status}"
                f"{f' (decided by {task.decided_by})' if task.decided_by else ''}"
            ),
        )


# --------------------------------------------------------------------- views


@router.get("/approvals", response_class=HTMLResponse)
async def approvals_list(request: Request, session: SessionDep, clock: ClockDep) -> HTMLResponse:
    """Pending chase drafts, oldest first.

    Oldest first, where the review queue is newest first, and the difference is
    the point: a review task is a thing to understand and the freshest context is
    the most useful, while an approval task is a **supplier waiting**. The oldest
    unapproved draft is the one whose thread is going coldest, and it is also the
    one closest to spec §4.3's time budget expiring underneath it.
    """
    stmt = (
        select(ApprovalTask, Quote, Supplier)
        .join(Quote, Quote.id == ApprovalTask.quote_id)
        .join(Supplier, Supplier.id == Quote.supplier_id)
        .where(ApprovalTask.status == ApprovalStatus.PENDING.value)
        .order_by(ApprovalTask.created_at_virtual, ApprovalTask.created_at)
    )
    now = clock.now()
    rows = []
    for task, quote, supplier in session.execute(stmt).all():
        outstanding = _outstanding(task)
        rows.append(
            ApprovalRow(
                task_id=task.id,
                quote_id=quote.id,
                quote_ref=_quote_ref(quote),
                quote_short_id=str(quote.id)[:8],
                supplier=supplier.name,
                round_no=task.round_no,
                outstanding=outstanding,
                field_count=sum(len(row.fields) for row in outstanding),
                age=render_age(now - task.created_at_virtual),
                created_at_virtual=task.created_at_virtual,
                cost_usd=_cost(task),
            )
        )
    return templates.TemplateResponse(
        request, "approvals_list.html", {"rows": rows, "now_virtual": now}
    )


@router.get("/approvals/{task_id}", response_class=HTMLResponse)
async def approval_detail(
    request: Request, task_id: UUID, session: SessionDep, clock: ClockDep
) -> HTMLResponse:
    """The draft, editable, beside the quotation and the outstanding fields."""
    task = _require_task(session, task_id)
    quote = session.get(Quote, task.quote_id)
    if quote is None:  # pragma: no cover - approval_task.quote_id is a CASCADE FK
        raise HTTPException(status_code=404, detail=f"no quote {task.quote_id}")
    supplier = session.get(Supplier, quote.supplier_id)

    outstanding = _outstanding(task)
    asked_by_line = {row.line_no: row.fields for row in outstanding}
    lines = []
    for line in session.execute(
        select(QuoteLine).where(QuoteLine.quote_id == quote.id).order_by(QuoteLine.line_no)
    ).scalars():
        present = tuple(
            (name, _render(getattr(line, name, None)))
            for name in LINE_FIELDS
            if getattr(line, name, None) is not None
        )
        asked = asked_by_line.get(str(line.line_no), ())
        held = {name for name, _ in present}
        lines.append(
            LineRow(
                line_no=line.line_no,
                values=present,
                outstanding=asked,
                missing=tuple(name for name in asked if name not in held),
            )
        )

    context = {
        "task": task,
        "quote": quote,
        "quote_ref": _quote_ref(quote),
        "supplier": supplier,
        "raw_text": quote.raw_text or "",
        "lines": lines,
        "outstanding": outstanding,
        "field_count": sum(len(row.fields) for row in outstanding),
        "age": render_age(clock.now() - task.created_at_virtual),
        "pending": _pending(task),
        # What the reviewer edits: the edited body if one exists, so re-opening a
        # decided task shows what was actually sent rather than the superseded
        # draft. Both are on the page regardless — the draft is kept visible
        # beside the edit, because the difference is the signal.
        "editable_body": task.edited_body or task.draft_body,
        "cost_usd": _cost(task),
        "dispatch": _dispatch_record(session, task),
        "approve_action": f"/approvals/{task.id}/approve",
        "reject_action": f"/approvals/{task.id}/reject",
    }
    return templates.TemplateResponse(request, "approval_detail.html", context)


# ------------------------------------------------------------------- actions


@router.post("/approvals/{task_id}/approve")
async def approve(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    transport: TransportDep,
) -> RedirectResponse:
    """Approve the draft — as written, or as the reviewer rewrote it — and send it.

    One call into ``orchestration``. Everything that makes this safe is there:
    the row is marked ``APPROVED`` and flushed before the transport is touched,
    the body is derived from the row rather than from this form, and an edit is
    stored in ``edited_body`` and traced as its own event.

    The redirect is 303 See Other, so a reload of the resulting page does not
    re-post the form and send a second chase. That is the whole of this project's
    double-submit protection and it is deliberately not JavaScript.
    """
    task = _require_task(session, task_id)
    _require_pending(task)
    form = await _form(request)
    submitted = form.get("body")
    if submitted is not None and not submitted.strip():
        # The textarea arrives prefilled with the draft, so an empty one is a
        # reviewer who deleted it — never a reviewer who meant "send as drafted".
        # Falling back to the draft here would send words they had just removed.
        raise HTTPException(
            status_code=400,
            detail="the body is empty: approve with the text to send, or reject the draft",
        )
    try:
        approve_and_dispatch(
            session,
            task,
            body=submitted,
            clock=clock,
            transport=transport,
            approved_by=form.get("decided_by", "").strip() or None,
        )
    except NotAwaitingSupplierError as exc:
        # The quotation moved while the draft sat in the queue — a reply landed
        # and escalated it, most likely. Nothing was sent and nothing is marked.
        session.rollback()
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    session.commit()
    return RedirectResponse(f"/approvals/{task_id}", status_code=303)


@router.post("/approvals/{task_id}/reject")
async def reject(
    request: Request,
    task_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
) -> RedirectResponse:
    """Refuse the draft, which escalates the quotation with ``DRAFT_REJECTED``.

    :meth:`~titrate.orchestration.executor.AgentExecutor.reject_draft` and not a
    status write here: rejecting is not a UI state change, it is the end of the
    agent's attempt to get this information by itself, and it has to produce a
    ``DECISION``, an ``ESCALATION``, an ``ACTION`` and a ``review_task`` like
    every other escalation. The executor is built without a drafter because
    ``ESCALATE`` never drafts — a rejection that quietly wrote another draft
    would be the opposite of what the reviewer asked for.
    """
    task = _require_task(session, task_id)
    _require_pending(task)
    form = await _form(request)
    reason = form.get("reason", "")
    rejected_by = form.get("decided_by", "").strip() or None
    AgentExecutor(clock=clock, settings=settings).reject_draft(
        session,
        task.quote_id,
        task_id=task.id,
        reason=reason,
        rejected_by=rejected_by,
    )
    # After the escalation, not instead of it. The executor records why the loop
    # stopped; this records that a person decided it, in the shape spec §10.2's
    # approval-edit rate reads — without it the metric sees approvals and never
    # rejections, which is a denominator with a hole rather than a missing one.
    record_rejection(session, task, at=clock.now(), reason=reason, rejected_by=rejected_by)
    session.commit()
    return RedirectResponse(f"/approvals/{task_id}", status_code=303)

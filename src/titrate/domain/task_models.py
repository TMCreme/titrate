"""The two human-in-the-loop tables — spec §9.1, plan.md Prompt 29.

``approval_task`` and ``review_task`` are the only two places where the agent
stops and waits for a person, and they are deliberately different shapes because
they interrupt the loop for opposite reasons:

``approval_task``
    **The autonomy boundary made durable.** Spec §4.5 lets the agent read the
    world freely but never speak to a supplier in the buyer's name, so a
    ``CHASE`` does not send an email — it writes the draft here and stops. There
    is no ``sent_at`` column and no transport reference on this row because
    nothing in Waves 0-6 can send anything; Wave 7's approval UI is what turns a
    ``PENDING`` row into an outbound message. A row here is a question asked of a
    human, not a queued job.

``review_task``
    **Where an ``ESCALATE`` lands.** It carries the reason code the review UI
    renders verbatim and a payload holding the flagged fields, the risk findings
    and the source snippets, because the reviewer's first action is to judge a
    value against the text it came from and a task that cannot show both is a
    task that sends them back to the raw document.

Three decisions in the schema are worth stating.

**``approval_task`` is unique on (``agent_run_id``, ``round_no``).** One chase
per round, ever. A round re-executed after a crash must not put two drafts of
the same email in front of a reviewer, who would then have to work out which one
the agent meant — and, worse, could approve both.

**An open ``review_task`` is unique on (``quote_id``, ``reason_code``).** A
partial unique index over ``status = 'PENDING'`` only, so a resolved task never
blocks a later recurrence of the same problem. The failure it prevents is a
queue filling with duplicates of one escalation: the executor re-escalates on
every wake for as long as the cause persists, and each of those is the same fact
restated, not a new one.

**``cost_usd`` on ``approval_task`` is the cost of the whole draft, discarded
attempts included** (``ChaseDraft.calls``, not ``ChaseDraft.model_call``). A
draft the guard rejected and regenerated cost two model calls; recording only
the accepted one would under-report spec §10.2's per-stage attribution by half
exactly when the agent had the most trouble.

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the tables. A missing entry does not error — it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    Text,
    UniqueConstraint,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from titrate.domain.enums import sql_value_list
from titrate.infra.db import Base

__all__ = ["ApprovalStatus", "ApprovalTask", "ReviewStatus", "ReviewTask"]

_UUID_PK = text("gen_random_uuid()")
_EMPTY_JSON_OBJECT = text("'{}'::jsonb")


class ApprovalStatus(StrEnum):
    """The three states of spec §9.1's ``approval_task.status``.

    Declared beside its table for the reason :class:`ApprovalTask`'s ``CHECK`` is
    rendered from it: a copy in another module is a copy that can drift from the
    constraint. ``REJECTED`` is terminal for the *draft*, not for the quotation —
    spec §9.2 says a rejection escalates the quote, which is
    ``EscalationReason.DRAFT_REJECTED``.
    """

    PENDING = "PENDING"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"


class ReviewStatus(StrEnum):
    """The three states of spec §9.1's ``review_task.status``."""

    PENDING = "PENDING"
    RESOLVED = "RESOLVED"
    DISMISSED = "DISMISSED"


class ApprovalTask(Base):
    """A chase draft waiting for a human. **Nothing has been sent.**"""

    __tablename__ = "approval_task"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE on both parents, matching offer and agent_run: an approval task is
    # a question *about* a quotation's run and has no meaning without it.
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    agent_run_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("agent_run.id", ondelete="CASCADE"), nullable=False
    )
    # The round this draft chases for — ``agent_run.round_no`` *after* the
    # increment, i.e. the number of the chase the supplier would receive.
    round_no: Mapped[int] = mapped_column(Integer, nullable=False)

    draft_subject: Mapped[str] = mapped_column(Text, nullable=False)
    draft_body: Mapped[str] = mapped_column(Text, nullable=False)
    # NULL until a reviewer edits it. Kept separate from ``draft_body`` rather
    # than overwriting it: what the agent wrote and what a human decided to send
    # instead is the single most useful signal the drafting prompt will ever get,
    # and an in-place edit destroys it.
    edited_body: Mapped[str | None] = mapped_column(Text, nullable=True)

    # {line_no: [field, ...]} — what this chase asks for, in the same JSONB shape
    # ``agent_run.outstanding_fields`` uses, so one reader parses both.
    outstanding_fields: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSON_OBJECT, default=dict
    )
    # numeric(10,6), matching quote_event.cost_usd in spec §10.1: drafting costs
    # fractions of a cent and a scale that rounded them away would make the
    # cheapest stage of the pipeline look free.
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)

    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default=ApprovalStatus.PENDING.value,
        server_default=ApprovalStatus.PENDING.value,
    )
    # Simulated clock (spec §6), no server default: when the agent decided to
    # chase is a business fact, and defaulting it to wall time would record every
    # chase of a fast-forwarded demo as having happened today.
    created_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    decided_at_virtual: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    decided_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Wall clock audit metadata, exactly like every other created_at here.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        UniqueConstraint("agent_run_id", "round_no", name="uq_approval_task_run_round"),
        CheckConstraint(
            f"status IN ({sql_value_list(ApprovalStatus)})",
            name="status_allowed",
        ),
        CheckConstraint("round_no >= 1", name="round_no_positive"),
        CheckConstraint("cost_usd IS NULL OR cost_usd >= 0", name="cost_non_negative"),
        # The approvals queue (spec §9.2): pending tasks, oldest first.
        Index("ix_approval_task_status_created_at_virtual", "status", "created_at_virtual"),
        Index("ix_approval_task_quote_id", "quote_id"),
    )

    def __repr__(self) -> str:
        return f"<ApprovalTask {self.status} round {self.round_no} on {self.quote_id}>"


class ReviewTask(Base):
    """One escalation, waiting for a human (spec §9.1)."""

    __tablename__ = "review_task"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    # NULL is quote-level, per spec §9.1. Set only when exactly one line is
    # implicated: an escalation naming three lines is not three tasks, and
    # picking one of them to point at would tell the reviewer the wrong story.
    line_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("quote_line.id", ondelete="CASCADE"), nullable=True
    )
    # Free text rather than a CHECK over EscalationReason: that enum lives in
    # decision/, which is the pure layer and must not be imported by a table
    # declaration. The executor is the only writer and it writes
    # ``EscalationReason.value``.
    reason_code: Mapped[str] = mapped_column(Text, nullable=False)
    # Flagged fields, risk findings and source snippets — spec §9.1's own list.
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSON_OBJECT, default=dict
    )
    status: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default=ReviewStatus.PENDING.value,
        server_default=ReviewStatus.PENDING.value,
    )
    created_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    resolved_at_virtual: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    resolved_by: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            f"status IN ({sql_value_list(ReviewStatus)})",
            name="status_allowed",
        ),
        # One *open* task per reason. Partial, so a resolved task never blocks the
        # same problem recurring later; the executor re-escalates on every wake
        # for as long as the cause persists, and those are one fact restated.
        Index(
            "uq_review_task_open_quote_reason",
            "quote_id",
            "reason_code",
            unique=True,
            postgresql_where=text(f"status = '{ReviewStatus.PENDING.value}'"),
        ),
        # The review queue (spec §9.2): open tasks, newest first.
        Index("ix_review_task_status_created_at_virtual", "status", "created_at_virtual"),
    )

    def __repr__(self) -> str:
        return f"<ReviewTask {self.status} {self.reason_code} on {self.quote_id}>"

"""The append-only trace row — the full spec §10.1 schema.

Spec §3.4 says a quote's status is never mutated without a ``quote_event`` row.
That sentence is only true if the table exists, so the six columns the
transition guard needs landed in Wave 2, ahead of the telemetry wave that owns
the rest of it.

**Wave 7 (Prompt 35) completed it, and the extension was additive exactly as
Wave 2 promised.** The six original columns — ``id``, ``quote_id``,
``event_type``, ``payload``, ``created_at_real``, ``created_at_virtual`` — are
the ones §10.1 marks ``not null`` and not one of them changed type, lost a
constraint or was backfilled. The six added below (``agent_run_id``,
``round_no``, ``cost_usd``, ``latency_ms``, ``model_id``, ``purpose``) are all
nullable there, so the migration is ``ADD COLUMN`` only and every row written
before it stays readable: a Wave 2 ``STATE_CHANGE`` row simply has no round
number, which is the truth about it.

``purpose`` carries no ``CHECK`` even though ``event_type`` does, and the
asymmetry is deliberate. ``event_type`` is a closed vocabulary this project
defines (:class:`QuoteEventType`); ``purpose`` is
:data:`titrate.infra.llm.base.Purpose` **plus** whatever an embedding adapter
passes — ``EmbeddingClient.embed`` takes ``purpose: str``, unconstrained — and a
constraint that rejected a traced embedding call would leave that call untraced
rather than mistyped. Spec §10.1 says ``text``.

Nothing here writes an event by itself. Emission goes through
:meth:`titrate.domain.repositories.QuoteRepository.transition` and through seam
I8's typed emitter (:mod:`titrate.telemetry.events`), so no call site ever
assembles a free-form event dict.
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
    Uuid,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from titrate.domain.enums import sql_value_list
from titrate.infra.db import Base

__all__ = ["QuoteEvent", "QuoteEventType"]

_UUID_PK = text("gen_random_uuid()")
_EMPTY_JSONB = text("'{}'::jsonb")

# clock_timestamp(), not now(). PostgreSQL's now() is the *transaction* start, so
# a round that writes a decision, an action and a state change in one transaction
# would stamp all three with the same instant and lose their order to anyone
# reading the trace by wall time. clock_timestamp() advances within the
# transaction, which is what "real time debugs the system" (spec §10.1) needs.
_REAL_NOW = text("clock_timestamp()")


class QuoteEventType(StrEnum):
    """The trace vocabulary of spec §10.1.

    All eight members are declared now even though this wave only writes
    ``STATE_CHANGE``: the list is the spec's, and rendering the check constraint
    from a partial copy would mean Wave 7 has to migrate the constraint before it
    can emit its first ``MODEL_CALL``.
    """

    DECISION = "DECISION"
    ACTION = "ACTION"
    MODEL_CALL = "MODEL_CALL"
    STATE_CHANGE = "STATE_CHANGE"
    RISK_EVAL = "RISK_EVAL"
    MERGE = "MERGE"
    ESCALATION = "ESCALATION"
    CORRECTION = "CORRECTION"


class QuoteEvent(Base):
    """One append-only fact about a quote (spec §10.1).

    Append-only is a discipline, not a constraint the schema can express: there
    is no ``UPDATE``/``DELETE`` path to these rows anywhere in the codebase, and
    the repository only ever ``add``s. A row that needs correcting is superseded
    by a ``CORRECTION`` event, never edited.
    """

    __tablename__ = "quote_event"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE, matching quote_line: the trace is evidence *about* a quote and has
    # no meaning once the quote is gone. Nothing in the application deletes a
    # quote; this is about what a manual cleanup of test data does.
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    # Nullable, and not only because spec §10.1 says so: the trace starts before
    # the run does. Ingestion, extraction and the risk pass all happen while the
    # quotation has no ``agent_run`` row, so their events carry a quote and no
    # run — which is the fact, rather than a gap. CASCADE matches approval_task
    # and review_task: a run is deleted only when its quotation is, and the
    # quotation takes the whole trace with it anyway.
    agent_run_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("agent_run.id", ondelete="CASCADE"), nullable=True
    )
    # The round this event belongs to. NULL means "not part of a round" — the
    # same distinction ``agent_run_id`` draws, kept as its own column because
    # "every round has exactly one DECISION and one ACTION" (plan.md Prompt 35)
    # is a query, and a query cannot dig it out of a JSONB payload cheaply.
    round_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    # Shape is per event_type and deliberately unvalidated at this layer. The
    # typed emitter is what stops call sites inventing keys (seam I8).
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSONB, default=dict
    )
    # The four model-call columns. Populated together or not at all: they are
    # what makes spec §10.2's "cost per quote, split by purpose" a GROUP BY
    # rather than a JSONB scan, and a MODEL_CALL row missing any of them is the
    # one thing the Prompt 35 audit test refuses to let through.
    #
    # numeric(10,6), matching the ledger and spec §10.1 exactly: six decimal
    # places because a cached Haiku call rounds to $0.000005, and NUMERIC rather
    # than a float because money is never binary floating point
    # (AGENT_CONTRACT §8).
    cost_usd: Mapped[Decimal | None] = mapped_column(Numeric(10, 6), nullable=True)
    latency_ms: Mapped[int | None] = mapped_column(Integer, nullable=True)
    model_id: Mapped[str | None] = mapped_column(Text, nullable=True)
    purpose: Mapped[str | None] = mapped_column(Text, nullable=True)
    # Wall clock. A server default rather than an injected clock, exactly as the
    # created_at columns in models.py: infra/clock.py is the only module in src/
    # permitted to read real time (AGENT_CONTRACT §2 I1), and PostgreSQL is not
    # bound by that rule.
    created_at_real: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_REAL_NOW
    )
    # Simulated clock (spec §6). No server default, ever — this column is what
    # reconstructs the business timeline, and defaulting it to wall time would
    # silently record that a chase sent at virtual T+48h happened "now".
    # The writer takes it from its injected Clock.
    created_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)

    __table_args__ = (
        CheckConstraint(
            f"event_type IN ({sql_value_list(QuoteEventType)})",
            name="event_type_allowed",
        ),
        # Every read of this table is "the trace of one quote, in order".
        Index("ix_quote_event_quote_id_created_at_real", "quote_id", "created_at_real"),
        # Spec §10.2's cost metrics read the other way round: every MODEL_CALL
        # over a window, grouped by purpose. Partial, because model calls are a
        # minority of the trace and an index over the STATE_CHANGE rows too
        # would be mostly dead weight on a table that only ever grows.
        Index(
            "ix_quote_event_purpose_created_at_virtual",
            "purpose",
            "created_at_virtual",
            postgresql_where=text("purpose IS NOT NULL"),
        ),
    )

    def __repr__(self) -> str:
        return f"<QuoteEvent {self.event_type} on {self.quote_id} at {self.created_at_virtual}>"

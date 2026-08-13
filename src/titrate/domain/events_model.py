"""The append-only trace row, in the minimal form the transition guard needs.

Spec §3.4 says a quote's status is never mutated without a ``quote_event`` row.
That sentence is only true if the table exists, so it lands here — with the six
columns Prompt 10 needs and nothing else — rather than waiting for the telemetry
wave that owns the rest of it.

**Wave 7 (Prompt 35) extends this to the full spec §10.1 schema, and every
extension is additive.** The six columns below are exactly the ones §10.1 marks
``not null``; the seven it adds (``agent_run_id``, ``round_no``, ``cost_usd``,
``latency_ms``, ``model_id``, ``purpose``, and the ``agent_run`` table they point
at) are all nullable there. So Wave 7 is ``ADD COLUMN`` only: no column below
changes type, loses a constraint, or gets backfilled, and the rows this wave
writes stay readable. The one thing Wave 7 must edit rather than append is
:class:`QuoteEventType` and the check constraint rendered from it — adding
members rewrites ``ck_quote_event_event_type_allowed``, which is the whole reason
these vocabularies are ``text`` + ``CHECK`` rather than a native ``ENUM``
(see :mod:`titrate.domain.enums`).

Nothing here writes an event by itself. Emission goes through
:meth:`titrate.domain.repositories.QuoteRepository.transition` today and through
seam I8's typed emitter (``telemetry/events.py``) from Wave 7, so no call site
ever assembles a free-form event dict.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Text, Uuid, text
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
    event_type: Mapped[str] = mapped_column(Text, nullable=False)
    # Shape is per event_type and deliberately unvalidated at this layer. The
    # typed emitter is what stops call sites inventing keys (seam I8).
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSONB, default=dict
    )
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
    )

    def __repr__(self) -> str:
        return f"<QuoteEvent {self.event_type} on {self.quote_id} at {self.created_at_virtual}>"

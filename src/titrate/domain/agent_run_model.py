"""The ``agent_run`` row — spec §4.1, the agent loop's own persisted state.

One row per quote, ever: ``quote_id`` is ``UNIQUE``, because "how far through the
follow-up loop is this quotation" is a single fact and a second row would give
two answers to it. History belongs in ``quote_event`` (spec §9.1), which is
append-only and already records every decision; this table is the *current*
position and is updated in place.

Three columns carry the whole loop and each one is on the **virtual** clock (spec
§6), with no server default, so they can only be written by a caller holding a
:class:`~titrate.infra.clock.Clock`:

``started_at_virtual``
    When the run began. ``deadline_virtual`` is measured from it.
``deadline_virtual``
    ``started_at_virtual + agent.time_budget_hours``. Spec §4.3 rule 5 compares
    virtual *now* against this, so a wall-clock value here would make the
    time-budget rule fire on how long the demo took to run rather than on how
    long the buyer has been waiting.
``next_wake_virtual``
    When the scheduler should re-enter (spec §4.7). ``NULL`` means "nothing is
    scheduled" — the run is either mid-round or finished — which is why it is
    the one nullable timestamp here: a sentinel far-future value would be swept
    up by the ``next_wake_virtual <= now()`` sweep the moment a demo
    fast-forwards past it.

``created_at`` and ``updated_at`` are the opposite: wall-clock audit metadata,
defaulted and refreshed by PostgreSQL, never read by any rule.

**``consecutive_no_progress`` is not in spec §4.1 and is required anyway.** Spec
§4.3 rule 5 — "no progress across two consecutive chases" — reads it, and seam I5
(``AgentState.consecutive_no_progress``) carries it into the pure policy. The
counter has to survive between rounds, and this row is the only place the loop's
own state lives; deriving it from ``quote_event`` on every wake would make the
policy's input depend on a scan of the trace. See this wave's report.

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the table. A missing entry does not error — it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Integer,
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

__all__ = ["AgentRun", "AgentRunState"]

_UUID_PK = text("gen_random_uuid()")

# `{}` rather than NULL: "this run has chased nothing" and "we do not know what
# this run outstands" are not different facts, and a NULL would make every reader
# of the column write the same `or {}`.
_EMPTY_JSON_OBJECT = text("'{}'::jsonb")


class AgentRunState(StrEnum):
    """The four run states of spec §4.1, rendered into the column's CHECK.

    Distinct from :class:`titrate.domain.enums.QuoteStatus`, which is the
    *quotation's* lifecycle: a quote can be ``IN_REVIEW`` while its run is
    ``ESCALATED``, and the two answer different questions — what a human sees in
    the queue, versus whether the loop will wake up again.

    Declared here rather than in ``domain/enums.py`` for the reason
    :class:`titrate.decision.risk.codes.RuleCode` is declared beside its table:
    the ``CHECK`` constraint is rendered from this list, and a copy in another
    module is a copy that can drift from the constraint.
    """

    ACTIVE = "ACTIVE"
    RESOLVED = "RESOLVED"
    ABANDONED = "ABANDONED"
    ESCALATED = "ESCALATED"


class AgentRun(Base):
    """One quotation's position in the spec §4 follow-up loop."""

    __tablename__ = "agent_run"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE, matching quote_line and risk_finding: a run is state *about* a
    # quotation and has no meaning once the quotation is gone.
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    round_no: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0"), default=0
    )
    # Defaulted in the schema as well as in config so a row inserted by psql or a
    # migration cannot come into existence with an unbounded round budget.
    rounds_budget: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("3"), default=3
    )
    started_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    deadline_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    next_wake_virtual: Mapped[datetime | None] = mapped_column(
        DateTime(timezone=True), nullable=True
    )
    state: Mapped[str] = mapped_column(
        Text,
        nullable=False,
        default=AgentRunState.ACTIVE.value,
        server_default=AgentRunState.ACTIVE.value,
    )
    # {line_no: [field, ...]} as of the last decision. This is a *record* of what
    # was chased, not the source of truth: the state builder recomputes the set
    # from the line rows on every wake, because a supplier's reply changes what is
    # outstanding without anything writing here first.
    outstanding_fields: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSON_OBJECT, default=dict
    )
    # Free text rather than a CHECK over the spec §4.2 action names: the executor
    # records the escalation *reason* alongside the verb, and a constraint that
    # forced "ESCALATE" to be stored without "RISK_BLOCKING" would throw away the
    # only part a reviewer reads.
    last_action: Mapped[str | None] = mapped_column(Text, nullable=True)
    # See the module docstring: spec §4.1 does not list this column and spec §4.3
    # rule 5 cannot work without it.
    consecutive_no_progress: Mapped[int] = mapped_column(
        Integer, nullable=False, server_default=text("0"), default=0
    )
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )
    # Refreshed server-side on every UPDATE. Doing it in Python would need a
    # clock this layer does not hold, and would put wall time in a place
    # scripts/check_time_usage.py rightly forbids.
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now(), onupdate=func.now()
    )

    __table_args__ = (
        UniqueConstraint("quote_id", name="uq_agent_run_quote_id"),
        CheckConstraint(
            f"state IN ({sql_value_list(AgentRunState)})",
            name="state_allowed",
        ),
        CheckConstraint("round_no >= 0", name="round_no_non_negative"),
        CheckConstraint("rounds_budget >= 0", name="rounds_budget_non_negative"),
        CheckConstraint("consecutive_no_progress >= 0", name="no_progress_non_negative"),
        # The scheduler's only query (spec §4.7): state = 'ACTIVE' AND
        # next_wake_virtual <= now(). Both columns, in that order, so the sweep
        # is an index range scan rather than a filter over every run ever made.
        Index("ix_agent_run_state_next_wake_virtual", "state", "next_wake_virtual"),
    )

    def __repr__(self) -> str:
        rounds = f"{self.round_no}/{self.rounds_budget}"
        return f"<AgentRun {self.state} round {rounds} on {self.quote_id}>"

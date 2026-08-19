"""The alert table — spec §10.3, plan.md Prompt 37.

Two alerts, three types, one table. The vocabularies live here rather than in
``telemetry/alerts.py`` for the same reason :class:`ReviewStatus` lives beside
``review_task``: the ``CHECK`` constraints below are *rendered* from these enums,
and a copy in another layer is a copy that can drift from the constraint it is
supposed to describe.

**Why the escalation-rate alert is two types rather than one with a direction
field.** Spec §10.3 asks for both directions to be labelled differently, and a
label that only exists inside JSONB is a label no query can group by. A rising
escalation rate is ordinary degradation: the agent is escalating more, a human
sees more work, and the failure announces itself. A *falling* rate is the
dangerous one — the agent may simply have become confident, and nobody is
looking at the quotations it stopped escalating. Those are different incidents
with different responses, so they are different rows with different types and
different severities, and "how often has the agent gone quiet on us" is a
``WHERE alert_type = 'ESCALATION_RATE_FALLING'``.

**There is no ``quote_id`` column**, deliberately. Spec §10.3 enumerates the
columns and does not include one, and the two alerts disagree about whether it
would ever be populated: ``CONFIDENTLY_WRONG`` is about exactly one quotation,
drift is about twenty. The quotation ids ride in the payload of the alerts that
have any, which is also what spec §10.3's own design requires of the payload —
an alert nobody can act on without a follow-up query is an alert nobody acts on.

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the table. A missing entry does not error; it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, Index, Text, Uuid, text
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from titrate.domain.enums import sql_value_list
from titrate.infra.db import Base

__all__ = ["AlertRow", "AlertSeverity", "AlertType"]

_UUID_PK = text("gen_random_uuid()")
_EMPTY_JSONB = text("'{}'::jsonb")

# clock_timestamp(), not now(), for the same reason quote_event uses it: several
# alerts can be raised inside one transaction — a scan over a backlog of
# corrections does exactly that — and a transaction-start timestamp would stamp
# them all with the same instant and lose the order they were raised in.
_REAL_NOW = text("clock_timestamp()")


class AlertType(StrEnum):
    """The closed vocabulary of spec §10.3.

    Three members for two alerts: the drift alert fires in both directions and
    the two directions are separate incidents. See the module docstring.
    """

    ESCALATION_RATE_RISING = "ESCALATION_RATE_RISING"
    ESCALATION_RATE_FALLING = "ESCALATION_RATE_FALLING"
    CONFIDENTLY_WRONG = "CONFIDENTLY_WRONG"


class AlertSeverity(StrEnum):
    """How loud the alert is, and the ordering is an argument, not a convention.

    ``CONFIDENTLY_WRONG`` and ``ESCALATION_RATE_FALLING`` are both ``CRITICAL``
    and a *rising* escalation rate is only ``WARNING``, which is the inverse of
    the intuitive ranking. That inversion is the design position of spec §10.3:
    a system escalating too much is visibly struggling and someone is already
    looking at it; a system that has quietly stopped escalating, or that was
    confident and wrong, is failing where nobody is looking. Severity here ranks
    by *how likely the failure is to go unnoticed*, not by how loud it is.
    """

    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


class AlertRow(Base):
    """One fired alert (spec §10.3).

    Append-only in the same sense ``quote_event`` is: nothing updates a row here
    except :attr:`acknowledged_at`, which records a human's answer to it rather
    than editing the fact that it fired. There is no ``resolved`` state and no
    delete path — an alert that fired is a thing that happened.

    Named ``AlertRow`` rather than ``Alert`` because
    :class:`titrate.telemetry.alerts.Alert` is the value object the detectors
    produce and the sinks consume; only one of the two touches a database, and
    the names should say which.
    """

    __tablename__ = "alert"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    alert_type: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    # Everything needed to act on the alert without querying anything else
    # (spec §10.3). Shape is per alert_type and validated at the layer above by
    # the payload models in telemetry/alerts.py, exactly as quote_event.payload
    # is validated by the emitter rather than by the column.
    payload: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, server_default=_EMPTY_JSONB, default=dict
    )
    # Wall clock, from PostgreSQL: infra/clock.py is the only module in src/
    # permitted to read real time (AGENT_CONTRACT §I1) and the database is not
    # bound by that rule.
    created_at_real: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=_REAL_NOW
    )
    # Simulated clock (spec §6), never defaulted: "the escalation rate fell over
    # these twenty quotations" is a claim about the business timeline, and a
    # five-day simulated drift stamped with today's wall time would be
    # unreadable against the quotations it describes.
    created_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    # NULL means nobody has looked yet. On the same clock as created_at_virtual
    # so that "acknowledged four hours after it fired" is a subtraction rather
    # than a comparison between two different timelines.
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    __table_args__ = (
        CheckConstraint(
            f"alert_type IN ({sql_value_list(AlertType)})",
            name="alert_type_allowed",
        ),
        CheckConstraint(
            f"severity IN ({sql_value_list(AlertSeverity)})",
            name="severity_allowed",
        ),
        # "Has this type fired recently, and how often" — the drift detector asks
        # it to avoid restating one incident, and §10.2's dashboard asks it to
        # count.
        Index("ix_alert_alert_type_created_at_virtual", "alert_type", "created_at_virtual"),
        # GET /alerts, whose default view is the unacknowledged ones. Partial,
        # because an acknowledged alert is history: the queue is a small and
        # shrinking slice of a table that only grows.
        Index(
            "ix_alert_unacknowledged",
            "created_at_virtual",
            postgresql_where=text("acknowledged_at IS NULL"),
        ),
    )

    def __repr__(self) -> str:
        return f"<AlertRow {self.severity} {self.alert_type} at {self.created_at_virtual}>"

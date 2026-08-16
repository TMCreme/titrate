"""The ``risk_finding`` row — spec §8's audit trail, one row per rule firing.

Spec §8: *"Every evaluation writes a ``risk_finding`` row with rule code,
severity, the observed value, the expected bound, and the line it applies to. The
review UI renders this verbatim."* All five are ``NOT NULL`` here, which is the
schema-level form of the same guarantee
:class:`~titrate.decision.risk.types.RiskFinding` enforces in Python: a finding
that cannot explain itself is a bug, so there is no path — ORM, migration or
``psql`` — that stores one.

**Why this table is declared in ``decision/`` rather than in ``domain/``.** The
rows are the engine's output and their vocabulary is
:class:`~titrate.decision.risk.codes.RuleCode`, which lives here; declaring the
table next to the enum keeps the ``CHECK`` constraint rendered from the single
list of codes rather than from a copy in another layer. The consequence is that
this module and ``context.py`` are the two places in ``decision/`` that import
downward into ``infra``/``domain``, which ``scripts/check_layering.py`` flags —
see this wave's report for the allowlist that has to accompany them.

**Rows accumulate; they are never edited.** Re-evaluating a quote after a reply
appends a fresh set stamped with a new ``created_at_virtual`` rather than
mutating the old one, matching the append-only discipline of ``quote_event``: the
review UI's "why was this blocked in round 2" question is only answerable if
round 1's findings are still there.

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the table. A missing entry does not error — it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from uuid import UUID

from sqlalchemy import CheckConstraint, DateTime, ForeignKey, Index, Text, Uuid, func, text
from sqlalchemy.orm import Mapped, mapped_column

from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.types import Severity
from titrate.infra.db import Base

__all__ = ["RiskFindingRow"]

_UUID_PK = text("gen_random_uuid()")


def _sql_value_list(vocabulary: type[StrEnum]) -> str:
    """``'A', 'B'`` for a ``CHECK ... IN (...)`` clause.

    A local two-liner rather than an import of
    ``titrate.domain.enums.sql_value_list``: this module already reaches down to
    ``infra.db`` for ``Base``, and adding a second downward import to save two
    lines widens the layering exception for no benefit. The constraint is pinned
    by a test that inserts a bad code, not by comparing the rendered string.
    """
    return ", ".join(f"'{member.value}'" for member in vocabulary)


class RiskFindingRow(Base):
    """One rule firing on one value, as persisted.

    Named ``RiskFindingRow`` rather than ``RiskFinding`` on purpose: the pure
    dataclass in ``types.py`` owns that name, is what every rule returns and what
    the policy function reads, and confusing the two would put an ORM object —
    and therefore a session — inside ``select_action``.
    """

    __tablename__ = "risk_finding"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE, matching quote_line and quote_event: findings are evidence *about*
    # a quote and have no meaning once the quote is gone.
    quote_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote.id", ondelete="CASCADE"), nullable=False
    )
    # NULL is a quote-level finding — an unapproved supplier applies to the whole
    # quotation, not to any one line (spec §8.1 row 1).
    line_id: Mapped[UUID | None] = mapped_column(
        Uuid, ForeignKey("quote_line.id", ondelete="CASCADE"), nullable=True
    )
    rule_code: Mapped[str] = mapped_column(Text, nullable=False)
    severity: Mapped[str] = mapped_column(Text, nullable=False)
    # The two columns that make a finding appealable. Text, not numeric: they are
    # pre-rendered with their units by the rule that made the comparison, and a
    # bare number in the review UI would need the reader to know what it meant.
    observed_value: Mapped[str] = mapped_column(Text, nullable=False)
    expected_bound: Mapped[str] = mapped_column(Text, nullable=False)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    # Virtual clock (spec §6). No server default, ever: defaulting it to now()
    # would record a finding made at virtual T+72h as having happened today, and
    # the trace is what reconstructs the business timeline.
    created_at_virtual: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            f"rule_code IN ({_sql_value_list(RuleCode)})",
            name="rule_code_allowed",
        ),
        CheckConstraint(
            f"severity IN ({_sql_value_list(Severity)})",
            name="severity_allowed",
        ),
        # The two reads this table has: "everything blocking this quote" and
        # "everything against this line".
        Index("ix_risk_finding_quote_id_created_at_virtual", "quote_id", "created_at_virtual"),
        Index("ix_risk_finding_line_id", "line_id"),
    )

    def __repr__(self) -> str:
        return f"<RiskFindingRow {self.rule_code} {self.severity} on {self.quote_id}>"

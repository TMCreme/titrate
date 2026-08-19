"""``correction`` — spec §9.1, plan.md Prompt 33.

**Spec §9.1 calls this "the most important table in the system", and the reason
is in the columns rather than in the sentence.** A table recording only *what a
reviewer typed* would let the project say "a human fixed it". These six columns
record what the agent had believed at the moment it was overruled — the value,
the confidence it carried, and the tier that resolved its catalogue match — and
that is what makes the two questions worth asking answerable later:

*Is the confidence calibrated?* Group by ``agent_confidence`` and count how
often a band was corrected. Spec §10.3's alert 2 is the ``>= 0.85`` bucket of
exactly that query, fired per occurrence instead of in aggregate.

*Does a tier buy what it costs?* Group by ``match_tier``. Spec §7.2's cascade
spends real money at tier 4, and the correction rate per tier is the only
evidence that the spend is doing anything.

**Both are recorded at the time of correction and neither can be recovered
afterwards.** Writing the corrected value into ``quote_line`` overwrites the
value the agent extracted, and recomputing the line's confidence overwrites the
number the agent had. A join added later would read whatever the reviewer left
behind and quietly report perfect calibration.

Three shape decisions:

**``agent_value`` NULL means the agent had nothing there.** It is the same
signal every extracted column on ``quote_line`` carries — absence, not an empty
string — so "the reviewer supplied a field the extractor missed" and "the
reviewer replaced a field the extractor got wrong" stay distinguishable, and
they are different failures.

**``corrected_value`` is ``NOT NULL`` per spec §9.1, and a reviewer clearing a
field stores the JSON ``null`` literal rather than SQL ``NULL``.** ``JSONB``
distinguishes them: ``corrected_value IS NULL`` stays false while
``corrected_value = 'null'::jsonb`` is true. Clearing a wrong value is a
correction like any other and must not be the one kind of correction the table
cannot hold.

**Values are stored as JSON scalars with money as a string.** ``Decimal("1.2345")``
persists as ``"1.2345"`` and comes back equal to itself; as a JSON number it
would come back as a float, and a calibration study that rounded the price it
was studying would be worthless (AGENT_CONTRACT §8).

``created_at`` is wall clock and there is deliberately no virtual counterpart,
because spec §9.1 declares one column and a reviewer's own clock is the real
one. The business timeline is not lost: the ``CORRECTION`` event written beside
every row carries ``created_at_virtual`` like every other trace row (spec §10.1).

Registering this module in ``MODEL_MODULES`` in ``alembic/env.py`` is what makes
``--autogenerate`` see the table. A missing entry does not error — it emits an
empty migration and the schema drifts silently.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Any
from uuid import UUID

from sqlalchemy import (
    CheckConstraint,
    DateTime,
    ForeignKey,
    Index,
    Numeric,
    Text,
    Uuid,
    func,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from titrate.domain.enums import MatchTier, sql_value_list
from titrate.infra.db import Base

__all__ = ["Correction"]

_UUID_PK = text("gen_random_uuid()")


class Correction(Base):
    """One field a reviewer changed, with what the agent had believed about it."""

    __tablename__ = "correction"

    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, server_default=_UUID_PK)
    # CASCADE on both parents, matching every other child of ``quote``: a
    # correction is a fact about a line of a quotation and has no meaning
    # without it. Nothing in the application deletes either; this is about what
    # a manual cleanup of test data does.
    review_task_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("review_task.id", ondelete="CASCADE"), nullable=False
    )
    quote_line_id: Mapped[UUID] = mapped_column(
        Uuid, ForeignKey("quote_line.id", ondelete="CASCADE"), nullable=False
    )
    field_name: Mapped[str] = mapped_column(Text, nullable=False)

    # NULL = the agent had no value here. See the module docstring.
    agent_value: Mapped[Any | None] = mapped_column(JSONB, nullable=True)
    # NOT NULL, per spec §9.1. A cleared field stores the JSON null literal,
    # which is a value; SQLAlchemy's JSON type writes Python ``None`` that way
    # by default (``none_as_null`` is False), so the two never collide.
    corrected_value: Mapped[Any] = mapped_column(JSONB, nullable=False)

    # numeric(4,3), identical to quote_line.confidence: this column is compared
    # against that one by every calibration query, and a different scale would
    # make the comparison a rounding argument. NULL where the agent never scored
    # the field — a field it did not extract has no confidence, and attributing
    # the line's score to it would put a fabricated number into the one table
    # calibration is computed from.
    agent_confidence: Mapped[Decimal | None] = mapped_column(Numeric(4, 3), nullable=True)
    # The tier that resolved the *line's* catalogue match, copied at correction
    # time. NULL where the line was never matched.
    match_tier: Mapped[str | None] = mapped_column(Text, nullable=True)

    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False, server_default=func.now()
    )

    __table_args__ = (
        CheckConstraint(
            f"match_tier IS NULL OR match_tier IN ({sql_value_list(MatchTier)})",
            name="match_tier_allowed",
        ),
        CheckConstraint(
            "agent_confidence IS NULL OR (agent_confidence >= 0 AND agent_confidence <= 1)",
            name="agent_confidence_normalised",
        ),
        CheckConstraint("field_name <> ''", name="field_name_not_blank"),
        # "what did this reviewer change on this task", which is how the review
        # UI reads the table back.
        Index("ix_correction_review_task_id", "review_task_id"),
        # "has this line ever been corrected", which is the join spec §10.4's
        # golden-set growth walks.
        Index("ix_correction_quote_line_id", "quote_line_id"),
        # Spec §10.2's confidently-wrong rate over a trailing window: the
        # corrections of a period, by field.
        Index("ix_correction_created_at_field_name", "created_at", "field_name"),
    )

    def __repr__(self) -> str:
        return (
            f"<Correction {self.field_name} on line {self.quote_line_id} "
            f"{self.agent_value!r} -> {self.corrected_value!r}>"
        )

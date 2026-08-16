"""Cross-cutting invariants the Wave 4 integration depends on.

Four things are guarded here, each of which is invisible everywhere else until
it costs something.

**The two new tables exist in the MIGRATED database, not just in the metadata.**
``risk_finding`` and ``catalogue_embedding`` are declared in modules outside
``domain/`` — ``decision/risk/finding_model.py`` and
``enrichment/matching/embedding_model.py`` — and a module missing from
``MODEL_MODULES`` in ``alembic/env.py`` does not error: autogenerate emits an
empty migration and the schema drifts silently. That has bitten this project
once already, so it is asserted against ``information_schema`` on a database
built by ``alembic upgrade head`` rather than against ``Base.metadata``.

**The CHECK constraints are the enums.** ``risk_finding.rule_code`` and
``severity`` are guarded in the schema by lists rendered from ``RuleCode`` and
``Severity``. The point of rendering them is that a code Python knows and
PostgreSQL does not is rejected at insert time; that is tested by inserting one.

**MatchTier has exactly one declaration.** ``tests/test_wave2_integration.py``
already asserts identity between ``domain.enums.MatchTier`` and the seam I4
alias. What is added here is the schema half: the persisted vocabulary in
``ck_quote_line_match_tier_allowed`` must be the enum's members, because a
drifted copy writes rows PostgreSQL rejects — in production, for one member.

**The required-field set has one definition.** spec §3.5 calls it configurable,
so it is a config key; ``decision/`` is pure and may not read settings, so
``decision/confidence.py`` mirrors it. Two copies drift, unless something
compares them.
"""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import uuid4

import pytest
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from titrate.decision.confidence import DEFAULT_REQUIRED_FIELDS
from titrate.decision.risk.codes import RuleCode
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.types import Severity
from titrate.domain.enums import MatchTier
from titrate.enrichment.matching.embedding_model import CatalogueEmbedding
from titrate.infra.config import Settings

WAVE_4_TABLES = (RiskFindingRow.__tablename__, CatalogueEmbedding.__tablename__)


def _columns(session: Session, table: str) -> dict[str, tuple[str, str]]:
    rows = session.execute(
        text(
            "SELECT column_name, data_type, is_nullable "
            "FROM information_schema.columns WHERE table_name = :table"
        ),
        {"table": table},
    ).all()
    return {name: (data_type, nullable) for name, data_type, nullable in rows}


@pytest.mark.parametrize("table", WAVE_4_TABLES)
def test_the_wave_4_tables_exist_on_the_migrated_database(db_session: Session, table: str) -> None:
    assert _columns(db_session, table), (
        f"{table} is not in the migrated schema. The usual cause is a module missing from "
        "MODEL_MODULES in alembic/env.py: autogenerate then produces an EMPTY migration "
        "rather than failing."
    )


def test_created_at_virtual_has_no_server_default(db_session: Session) -> None:
    """Virtual time (spec §6) is never defaulted to wall time."""
    default = db_session.execute(
        text(
            "SELECT column_default FROM information_schema.columns "
            "WHERE table_name = 'risk_finding' AND column_name = 'created_at_virtual'"
        )
    ).scalar_one()

    assert default is None


def test_the_embedding_cache_is_unique_per_product_and_model(db_session: Session) -> None:
    """One row per (product, model): what makes warm-up idempotent."""
    constraint = db_session.execute(
        text(
            "SELECT constraint_type FROM information_schema.table_constraints "
            "WHERE table_name = 'catalogue_embedding' "
            "AND constraint_name = 'uq_catalogue_embedding_product_id_model_id'"
        )
    ).scalar_one_or_none()

    assert constraint == "UNIQUE"


def test_a_rule_code_postgres_does_not_know_is_refused(db_session: Session) -> None:
    row = RiskFindingRow(
        quote_id=uuid4(),
        line_id=None,
        rule_code="PRICE_LOOKS_ODD_TO_ME",
        severity=str(Severity.BLOCKING),
        observed_value="x",
        expected_bound="y",
        message="z",
        created_at_virtual=datetime(2026, 3, 1, tzinfo=UTC),
    )
    db_session.add(row)

    with pytest.raises(IntegrityError) as caught:
        db_session.flush()

    assert "rule_code_allowed" in str(caught.value)


def test_every_rule_code_the_engine_can_emit_is_accepted_by_the_constraint(
    db_session: Session,
) -> None:
    """The other half: the constraint must not be narrower than the enum either."""
    allowed = db_session.execute(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname = 'ck_risk_finding_rule_code_allowed'"
        )
    ).scalar_one()

    for code in RuleCode:
        assert f"'{code.value}'" in allowed, f"{code.value} would be rejected at insert time"


def test_the_persisted_match_tier_vocabulary_is_the_enum(db_session: Session) -> None:
    allowed = db_session.execute(
        text(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint "
            "WHERE conname = 'ck_quote_line_match_tier_allowed'"
        )
    ).scalar_one()

    for tier in MatchTier:
        assert f"'{tier.value}'" in allowed, (
            f"{tier.value} is a MatchTier member the database would reject. A second, "
            "drifted declaration of MatchTier is the usual cause."
        )


def test_the_configured_required_fields_are_the_pure_defaults(settings: Settings) -> None:
    """spec §3.5's set has one definition, in two layers that cannot import each other."""
    assert set(settings.confidence.required_fields) == set(DEFAULT_REQUIRED_FIELDS)


def test_lead_time_is_not_required(settings: Settings) -> None:
    """spec §3.5 names it optional outright: present in the schema, never chased for."""
    assert "lead_time_days" not in settings.confidence.required_fields

"""Cross-cutting invariants the Wave 3 integration depends on.

Three things are guarded here, each of which is invisible everywhere else until
it costs something.

**The migrated column, not the mapped one.** ``enrichment.pipeline`` writes
``quote.extraction_failed_after_repair`` through ``setattr`` guarded by
``hasattr``, so that the pipeline worked before the migration landed and needs
no edit now that it has. The consequence is that the ORM agreeing with itself
proves nothing: the attribute could exist on the class while the column does
not, and the write would fail at flush time in production and nowhere else.
These tests read ``information_schema`` on the migrated database.

**The scorer's holdout guard, executed rather than reviewed.** The holdout is
used once, after tuning (spec §5.4, §11). ``--commit`` on it is refused inside
``write_baseline``, which is the only function that writes the baseline file, so
the refusal cannot be routed around by a caller.

**The mypy surface.** ``eval/`` typechecks today only because ``tests/eval``
imports it; naming it in ``[tool.mypy] files`` is what keeps that true when the
tests are not collected.
"""

from __future__ import annotations

import tomllib
from pathlib import Path

import pytest
from eval.score_extraction import HoldoutCommitRefusedError, ensure_committable, write_baseline
from sqlalchemy import text
from sqlalchemy.orm import Session

from tests.enrichment.test_extraction import (
    ScriptedLLM,
    add_supplier,
    corpus_path,
    invalid_extraction,
    quote_with,
)
from titrate.domain.enums import QuoteStatus
from titrate.domain.models import Quote
from titrate.enrichment.extraction.service import ExtractionService
from titrate.enrichment.pipeline import ingest_and_extract
from titrate.infra.clock import Clock

REPO_ROOT = Path(__file__).resolve().parent.parent

EXTRACTION_FAILED_COLUMN = "extraction_failed_after_repair"


def test_the_extraction_failure_flag_exists_on_the_migrated_quote_table(
    db_session: Session,
) -> None:
    row = db_session.execute(
        text(
            "SELECT data_type, is_nullable, column_default "
            "FROM information_schema.columns "
            "WHERE table_name = 'quote' AND column_name = :column"
        ),
        {"column": EXTRACTION_FAILED_COLUMN},
    ).one_or_none()

    assert row is not None, (
        f"quote.{EXTRACTION_FAILED_COLUMN} is missing from the migrated schema; "
        "spec §4.3 rule 2 reads it"
    )
    data_type, is_nullable, column_default = row
    assert data_type == "boolean"
    # Not nullable: every quote that exists has an answer to "did extraction give
    # up on this", and NULL would be a third state the rule has no branch for.
    assert is_nullable == "NO"
    assert column_default == "false"


def test_the_flag_defaults_to_false_for_a_quote_nobody_has_extracted(
    db_session: Session,
) -> None:
    """The default is a fact about the row, not a coalesce at read time."""
    supplier_id = db_session.execute(
        text(
            "INSERT INTO supplier (name, country, email, persona, persona_seed, is_approved) "
            "VALUES ('Wave3 Ltd', 'GH', 'wave3@example.test', 'cooperative', 1, true) "
            "RETURNING id"
        )
    ).scalar_one()
    quote_id = db_session.execute(
        text(
            "INSERT INTO quote (supplier_id, source_type, source_uri, raw_text, received_at) "
            "VALUES (:supplier_id, 'email', 'wave3://x', 'body', now()) RETURNING id"
        ),
        {"supplier_id": supplier_id},
    ).scalar_one()

    stored = db_session.execute(
        text(f"SELECT {EXTRACTION_FAILED_COLUMN} FROM quote WHERE id = :id"),
        {"id": quote_id},
    ).scalar_one()
    assert stored is False
    assert getattr(Quote, EXTRACTION_FAILED_COLUMN) is not None


async def test_a_twice_invalid_extraction_writes_the_flag_to_the_row(
    db_session: Session, virtual_clock: Clock
) -> None:
    """The end of spec §4.3 rule 2's evidence chain, on the migrated column.

    ``tests/enrichment/test_extraction.py`` asserts the flag "wherever it can be
    written", which was the event payload before this wave's migration. Now that
    the column exists, this asserts the column itself — read back through raw SQL
    rather than the identity map, so a value that never reached PostgreSQL cannot
    pass.
    """
    quote_data = quote_with("email")
    add_supplier(db_session, quote_data["ground_truth"]["supplier_email"])
    quote = await ingest_and_extract(
        corpus_path(quote_data),
        db_session,
        clock=virtual_clock,
        service=ExtractionService(ScriptedLLM(invalid_extraction(), invalid_extraction())),
    )
    db_session.flush()

    stored = db_session.execute(
        text(f"SELECT {EXTRACTION_FAILED_COLUMN} FROM quote WHERE id = :id"),
        {"id": quote.id},
    ).scalar_one()
    assert stored is True
    assert quote.status is QuoteStatus.IN_REVIEW


def test_the_scorer_refuses_to_commit_a_holdout_baseline(tmp_path: Path) -> None:
    """Executed on the writer itself, not only on the CLI that calls it."""
    with pytest.raises(HoldoutCommitRefusedError):
        ensure_committable("holdout")

    destination = tmp_path / "extraction.json"
    with pytest.raises(HoldoutCommitRefusedError):
        write_baseline(destination, {"split": "holdout"}, split="holdout")
    assert not destination.exists()

    # And the same call on the train split does write, so the test above is
    # about the guard rather than about the writer being broken.
    write_baseline(destination, {"split": "train"}, split="train")
    assert destination.exists()


def test_mypy_typechecks_the_eval_tree() -> None:
    config = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    assert "eval" in config["tool"]["mypy"]["files"]

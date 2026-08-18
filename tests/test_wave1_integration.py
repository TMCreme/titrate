"""Cross-cutting invariants the Wave 1 integration depends on.

Like ``test_wave0_seams.py``, nothing here tests one module's behaviour. Each
assertion covers a decision that spans files owned by different agents and that
would otherwise only break somewhere expensive — on a deploy, or against a real
provider key.
"""

from __future__ import annotations

import subprocess
import sys
from decimal import Decimal
from pathlib import Path

import pytest
from alembic.script import ScriptDirectory

from tests.fixtures_db import alembic_config
from titrate.infra.config import Settings, load_settings
from titrate.infra.llm.budget import BudgetedLLMClient, resolve_budget
from titrate.infra.llm.recording import RecordingLLMClient
from titrate.infra.llm.replay import ReplayLLMClient

REPO_ROOT = Path(__file__).resolve().parent.parent
REPO_CONFIG = REPO_ROOT / "config" / "default.yaml"

BASELINE_REVISION = "0001_baseline"


# -- migrations ---------------------------------------------------------------


@pytest.fixture(scope="module")
def script_directory() -> ScriptDirectory:
    return ScriptDirectory.from_config(alembic_config())


def test_there_is_exactly_one_alembic_head(script_directory: ScriptDirectory) -> None:
    """Two heads is what parallel autogeneration produces, and it breaks upgrades.

    AGENT_CONTRACT §6 serialises migrations for exactly this reason: two agents
    each running ``alembic revision --autogenerate`` in the same wave produce two
    revisions that both claim the same parent, and ``alembic upgrade head`` then
    refuses to choose. Asserting it here means the mistake fails in the suite
    rather than on the first deploy after the merge.
    """
    heads = script_directory.get_heads()
    assert len(heads) == 1, f"expected one migration head, found {heads}"


def test_every_revision_chains_back_to_the_baseline(script_directory: ScriptDirectory) -> None:
    revisions = list(script_directory.walk_revisions())
    assert revisions, "no migrations found"
    assert revisions[-1].revision == BASELINE_REVISION
    assert revisions[-1].down_revision is None
    for revision in revisions[:-1]:
        assert revision.down_revision is not None, (
            f"{revision.revision} has no down_revision and would be a second root"
        )


# -- layer purity across the domain package -----------------------------------


def test_importing_the_pure_schemas_does_not_drag_in_the_orm() -> None:
    """``titrate.domain.schemas`` must stay importable without SQLAlchemy.

    ``decision/`` is allowed to import ``domain.schemas`` and ``domain.normalise``
    and nothing else (AGENT_CONTRACT §1). Importing a submodule executes its
    package ``__init__``, so re-exporting ``domain.models`` from
    ``titrate/domain/__init__.py`` would quietly put the ORM — and a database
    driver — inside the import closure of every pure module. That is why that
    file re-exports nothing, and this is the test that keeps it that way.
    """
    program = (
        "import sys; import titrate.domain.schemas, titrate.domain.normalise; "
        "leaked = sorted(m for m in sys.modules if m.split('.')[0] in "
        "{'sqlalchemy', 'psycopg', 'anthropic', 'fastapi'}); "
        "print(leaked)"
    )
    result = subprocess.run(
        [sys.executable, "-c", program],
        capture_output=True,
        text=True,
        check=True,
        cwd=REPO_ROOT,
    )
    assert result.stdout.strip() == "[]", (
        f"importing the pure domain modules pulled in infrastructure: {result.stdout.strip()}"
    )


# -- the budget guard is actually in the stack that spends money ---------------


def _settings(mode: str, tmp_path: Path) -> Settings:
    return load_settings(
        config_file=REPO_CONFIG,
        database={"url": "postgresql+psycopg://u:p@localhost:5432/t"},
        llm={"mode": mode, "api_key": "sk-not-a-real-key", "fixtures_dir": str(tmp_path)},
    )


def test_the_recording_stack_is_budget_guarded(tmp_path: Path) -> None:
    """Cache outside, recorder next, guard inside.

    Wave 6 added the outermost layer. The order for a request that is **not**
    recorded is unchanged — check -> dispatch -> book -> write fixture — and the
    order for one that **is** recorded is now simply "serve the fixture", where
    it used to be dispatch, book, and throw the answer away. That leak cost
    $0.212480; see :mod:`titrate.infra.llm.factory`.

    Asserted structurally rather than behaviourally because this is the wave
    integration guard: the point is that nobody can reassemble the stack in a way
    that puts the provider in front of either the cache or the ledger.
    """
    from titrate.infra.llm.factory import ReplayThenRecordLLMClient, build_llm_client

    stack = build_llm_client(_settings("record", tmp_path))
    assert isinstance(stack, ReplayThenRecordLLMClient)
    recorder = stack._recorder  # noqa: SLF001
    assert isinstance(recorder, RecordingLLMClient)
    assert isinstance(recorder._inner, BudgetedLLMClient)  # noqa: SLF001
    # The cache and the recorder must look in the same place, or the cache never
    # hits and the leak is back with an extra class in front of it.
    assert stack._replay.fixtures_dir == recorder.fixtures_dir  # noqa: SLF001


def test_the_live_stack_is_budget_guarded_too(tmp_path: Path) -> None:
    """A live call bills the same real money a recorded one does."""
    from titrate.infra.llm.factory import build_llm_client

    assert isinstance(build_llm_client(_settings("live", tmp_path)), BudgetedLLMClient)


def test_the_replay_stack_has_no_guard(tmp_path: Path) -> None:
    """Replay is free and must stay free — touching the ledger would imply otherwise."""
    from titrate.infra.llm.factory import build_llm_client

    stack = build_llm_client(_settings("replay", tmp_path))
    assert isinstance(stack, ReplayLLMClient)
    assert not isinstance(stack, BudgetedLLMClient)


def test_the_repo_config_carries_the_contract_ceiling() -> None:
    settings = load_settings(
        config_file=REPO_CONFIG, database={"url": "postgresql+psycopg://u:p@h:5432/d"}
    )
    ledger_path, ceiling = resolve_budget(settings)
    assert ceiling == Decimal("10.00"), "AGENT_CONTRACT §3.1 fixes the ceiling at USD 10.00"
    assert isinstance(ceiling, Decimal), "money is never float"
    # Unset in YAML, so it derives from llm.fixtures_dir and lands on the
    # committed file the contract names.
    assert ledger_path == Path("fixtures/llm/.ledger.json")

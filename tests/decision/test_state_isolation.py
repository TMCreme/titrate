"""THE CONSTRAINT TEST for seam I5 (AGENT_CONTRACT §2 I5, plan.md Prompt 21).

This module imports nothing but the standard library and
``titrate.decision.agent_types``. No database, no session, no mocks, no
fixtures — not even ``pytest``. If a future change makes ``AgentState`` need any
of those, this file stops being writable and the failure is loud.

The claim is asserted structurally in two ways, not merely by this file's good
behaviour:

1.  This file's own AST is scanned — every import must be stdlib or the seam.
2.  A fresh interpreter builds an ``AgentState`` and then inspects
    ``sys.modules``: importing the seam must not drag in ``titrate.infra``,
    ``titrate.domain``, SQLAlchemy, Pydantic or the Anthropic SDK.
"""

from __future__ import annotations

import ast
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from uuid import UUID

from titrate.decision.agent_types import AgentState, RiskReport

REPO_ROOT = Path(__file__).resolve().parents[2]

SEAM_MODULE = "titrate.decision.agent_types"

# Run in a fresh interpreter so the roster of loaded modules is the seam's own
# import closure, not whatever the rest of the test session has already pulled in.
_ISOLATION_SCRIPT = """
import sys
from datetime import UTC, datetime
from uuid import UUID

from titrate.decision.agent_types import AgentState, RiskReport

state = AgentState(
    quote_id=UUID("11111111-2222-4333-8444-555555555555"),
    round_no=1,
    rounds_budget=3,
    deadline_virtual=datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
    outstanding_fields={1: frozenset({"unit_price"})},
    risk_findings=RiskReport(),
    extraction_failed_after_repair=False,
    consecutive_no_progress=0,
    all_lines_confident=True,
)
assert state.round_no == 1

leaked_package = sorted(
    name
    for name in sys.modules
    if name.startswith("titrate.") and not name.startswith("titrate.decision")
)
banned_roots = ("sqlalchemy", "pydantic", "anthropic", "httpx", "psycopg", "fastapi", "pytest")
leaked_external = sorted(
    root
    for root in banned_roots
    if any(name == root or name.startswith(root + ".") for name in sys.modules)
)
if leaked_package or leaked_external:
    raise SystemExit(f"seam pulled in {leaked_package + leaked_external}")
print("ISOLATED")
"""


def _imported_modules(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "a relative import here would hide its true target"
            modules.add(node.module or "")
    return modules


def test_this_module_imports_only_stdlib_and_the_seam() -> None:
    for module in sorted(_imported_modules(Path(__file__))):
        root = module.split(".")[0]
        assert module == SEAM_MODULE or root in sys.stdlib_module_names, (
            f"{Path(__file__).name} imports {module!r}; the constraint test may use "
            f"only the standard library and {SEAM_MODULE}"
        )


def test_agent_state_builds_from_primitives_alone() -> None:
    state = AgentState(
        quote_id=UUID("11111111-2222-4333-8444-555555555555"),
        round_no=2,
        rounds_budget=4,
        deadline_virtual=datetime(2026, 3, 1, 12, 0, tzinfo=UTC),
        outstanding_fields={1: frozenset({"unit_price", "lead_time_days"}), 2: frozenset({"moq"})},
        risk_findings=RiskReport(),
        extraction_failed_after_repair=False,
        consecutive_no_progress=1,
        all_lines_confident=False,
    )

    assert state.quote_id == UUID("11111111-2222-4333-8444-555555555555")
    assert state.outstanding_fields[1] == frozenset({"unit_price", "lead_time_days"})
    assert state.risk_findings.has_blocking() is False


def test_seam_import_closure_touches_no_infrastructure() -> None:
    result = subprocess.run(
        [sys.executable, "-c", _ISOLATION_SCRIPT],
        capture_output=True,
        text=True,
        cwd=REPO_ROOT,
        check=False,
    )

    assert result.returncode == 0, result.stderr or result.stdout
    assert result.stdout.strip().endswith("ISOLATED")

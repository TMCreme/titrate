"""The import-layering rule: dependencies point downward only (AGENT_CONTRACT §1)."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_SCRIPT = REPO_ROOT / "scripts" / "check_layering.py"
PACKAGE_ROOT = REPO_ROOT / "src" / "titrate"


def run_check(package_root: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(CHECK_SCRIPT), str(package_root)],
        capture_output=True,
        text=True,
        check=False,
    )


def make_package(root: Path, files: dict[str, str]) -> Path:
    package = root / "titrate"
    for relative, source in files.items():
        path = package / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(source)
    for directory in {p.parent for p in package.rglob("*.py")} | {package}:
        init = directory / "__init__.py"
        if not init.exists():
            init.write_text("")
    return package


def test_real_package_satisfies_the_layer_rule() -> None:
    result = run_check(PACKAGE_ROOT)
    assert result.returncode == 0, result.stdout


def test_lower_layer_importing_a_higher_one_fails(tmp_path: Path) -> None:
    package = make_package(
        tmp_path,
        {"infra/db.py": "from titrate.presentation import routes\n"},
    )

    result = run_check(package)

    assert result.returncode == 1
    assert "infra/db.py:1" in result.stdout
    assert "dependencies point downward only" in result.stdout


def test_higher_layer_importing_a_lower_one_passes(tmp_path: Path) -> None:
    package = make_package(
        tmp_path,
        {"orchestration/executor.py": "from titrate.infra.clock import Clock\n"},
    )

    assert run_check(package).returncode == 0


@pytest.mark.parametrize(
    "source",
    [
        "from titrate.infra.config import get_settings\n",
        "import titrate.infra.db\n",
        "from titrate.domain.models import Quote\n",
    ],
)
def test_decision_layer_purity_is_enforced(tmp_path: Path, source: str) -> None:
    """decision/ is provable only while it holds no session and no adapter."""
    package = make_package(tmp_path, {"decision/policy.py": source})

    result = run_check(package)

    assert result.returncode == 1
    assert "decision/policy.py:1" in result.stdout


@pytest.mark.parametrize(
    "source",
    [
        "from titrate.domain.schemas import QuoteDocument\n",
        "from titrate.domain.normalise import normalise_inn\n",
        "from datetime import datetime\n",
    ],
)
def test_decision_layer_may_import_pure_domain_and_stdlib(tmp_path: Path, source: str) -> None:
    package = make_package(tmp_path, {"decision/policy.py": source})

    assert run_check(package).returncode == 0


class TestTheNamedImpurityExemption:
    """``DECISION_IMPURE_MODULES`` is a closed list, not a widened rule.

    plan.md Prompt 20 designs ``decision/risk/`` with exactly two impure modules.
    These three tests are what stop that exception from becoming a habit: it
    covers only the named files, and an entry that stops needing it is a failure
    rather than a comment nobody reads.
    """

    def test_a_named_module_may_reach_downward(self, tmp_path: Path) -> None:
        package = make_package(
            tmp_path,
            {"decision/risk/context.py": "from titrate.domain.models import Quote\n"},
        )

        assert run_check(package).returncode == 0

    def test_a_module_not_on_the_list_still_may_not(self, tmp_path: Path) -> None:
        package = make_package(
            tmp_path,
            {"decision/risk/engine.py": "from titrate.domain.models import Quote\n"},
        )

        result = run_check(package)

        assert result.returncode == 1
        assert "decision/risk/engine.py:1" in result.stdout

    def test_an_exemption_nothing_uses_is_itself_a_violation(self, tmp_path: Path) -> None:
        """Otherwise the list rots: the import goes, the exemption stays forever."""
        package = make_package(
            tmp_path,
            {"decision/risk/context.py": "from titrate.domain.schemas import QuoteDocument\n"},
        )

        result = run_check(package)

        assert result.returncode == 1
        assert "DECISION_IMPURE_MODULES" in result.stdout
        assert "remove the entry" in result.stdout


def test_relative_imports_are_resolved(tmp_path: Path) -> None:
    package = make_package(
        tmp_path,
        {"domain/repositories.py": "from ..telemetry import events\n"},
    )

    result = run_check(package)

    assert result.returncode == 1
    # `from ..telemetry import events` resolves to titrate.telemetry: the AST cannot
    # tell a submodule from an attribute, and the package is enough to place the layer.
    assert "imports layer 6 module titrate.telemetry" in result.stdout


def test_relative_import_within_a_package_init_is_resolved(tmp_path: Path) -> None:
    package = make_package(tmp_path, {"decision/risk/rules.py": ""})
    (package / "decision" / "__init__.py").write_text("from . import risk\n")

    assert run_check(package).returncode == 0

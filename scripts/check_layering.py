#!/usr/bin/env python3
"""Fail the build if a lower architectural layer imports a higher one.

Layer order (AGENT_CONTRACT §1). Dependencies point downward only::

    L1 infra
    L2 domain
    L3 enrichment
    L4 decision
    L5 orchestration, simulation
    L6 presentation, telemetry

Two rules are enforced:

1.  A module in layer N may import layers <= N only.
2.  ``decision/`` — the pure core — may additionally import nothing from
    ``infra`` and nothing from ``domain`` beyond ``schemas`` and ``normalise``.
    This is what keeps ``select_action`` testable with hand-built objects.

Usage::

    python scripts/check_layering.py [PACKAGE_ROOT]
"""

from __future__ import annotations

import argparse
import ast
import contextlib
import sys
from dataclasses import dataclass
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_PACKAGE_ROOT = REPO_ROOT / "src" / "titrate"
PACKAGE = "titrate"

LAYERS: dict[str, int] = {
    "infra": 1,
    "domain": 2,
    "enrichment": 3,
    "decision": 4,
    "orchestration": 5,
    "simulation": 5,
    "presentation": 6,
    "telemetry": 6,
}

# Top-level modules of the package that are not layers. main.py wires the app
# together and therefore sits at the top.
TOP_LEVEL_LAYER = 6

# The pure core's allowlist: fully-qualified modules it may import from below.
DECISION_ALLOWED_DOMAIN_MODULES = frozenset(
    {f"{PACKAGE}.domain.schemas", f"{PACKAGE}.domain.normalise"}
)


@dataclass(frozen=True)
class Violation:
    path: Path
    line_no: int
    message: str

    def render(self, *, relative_to: Path | None = None) -> str:
        shown = self.path
        if relative_to is not None:
            with contextlib.suppress(ValueError):
                shown = self.path.relative_to(relative_to)
        return f"{shown}:{self.line_no}: {self.message}"


def module_name_for(path: Path, package_root: Path) -> str:
    relative = path.relative_to(package_root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts.pop()
    return ".".join([PACKAGE, *parts])


def layer_of(module: str) -> int | None:
    """Layer index of a dotted module inside the package, or None if external.

    The bare package root is layer 0: it holds only a docstring and a version, so
    importing it never creates an upward dependency.
    """
    if module != PACKAGE and not module.startswith(PACKAGE + "."):
        return None
    parts = module.split(".")
    if len(parts) < 2:
        return 0
    return LAYERS.get(parts[1], TOP_LEVEL_LAYER)


def _resolve_relative(module: str | None, level: int, importer_package: str) -> str:
    """Resolve ``from ..x import y`` against the importing module's own package."""
    parts = importer_package.split(".")
    trimmed = parts[: len(parts) - (level - 1)] if level > 1 else parts
    return ".".join([*trimmed, *(module.split(".") if module else [])])


def imported_modules(tree: ast.AST, importer_package: str) -> list[tuple[int, str]]:
    found: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found.append((node.lineno, alias.name))
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                found.append(
                    (node.lineno, _resolve_relative(node.module, node.level, importer_package))
                )
            elif node.module:
                found.append((node.lineno, node.module))
    return found


def check_file(path: Path, package_root: Path) -> list[Violation]:
    importer = module_name_for(path, package_root)
    importer_package = importer if path.name == "__init__.py" else importer.rsplit(".", 1)[0]
    own_layer = layer_of(importer)
    if own_layer is None:  # pragma: no cover - importer is always in-package
        return []
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except SyntaxError as exc:
        return [Violation(path, exc.lineno or 1, f"could not parse: {exc.msg}")]

    violations: list[Violation] = []
    for line_no, imported in imported_modules(tree, importer_package):
        target_layer = layer_of(imported)
        if target_layer is None:
            continue
        if target_layer > own_layer:
            violations.append(
                Violation(
                    path,
                    line_no,
                    f"layer {own_layer} module {importer} imports layer "
                    f"{target_layer} module {imported}; dependencies point downward only",
                )
            )
        if importer.startswith(f"{PACKAGE}.decision"):
            violations.extend(_check_decision_purity(path, line_no, importer, imported))
    return violations


def _check_decision_purity(
    path: Path, line_no: int, importer: str, imported: str
) -> list[Violation]:
    if imported.startswith(f"{PACKAGE}.infra"):
        return [
            Violation(
                path,
                line_no,
                f"{importer} imports {imported}; decision/ is pure and must not touch infra",
            )
        ]
    if imported.startswith(f"{PACKAGE}.domain") and imported not in DECISION_ALLOWED_DOMAIN_MODULES:
        allowed = ", ".join(sorted(DECISION_ALLOWED_DOMAIN_MODULES))
        return [
            Violation(
                path,
                line_no,
                f"{importer} imports {imported}; decision/ may import only {allowed} from domain",
            )
        ]
    return []


def scan(package_root: Path) -> list[Violation]:
    violations: list[Violation] = []
    for path in sorted(package_root.rglob("*.py")):
        violations.extend(check_file(path, package_root))
    return violations


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "package_root",
        nargs="?",
        type=Path,
        default=DEFAULT_PACKAGE_ROOT,
        help="package root to scan (default: src/titrate)",
    )
    args = parser.parse_args(argv)
    package_root: Path = args.package_root

    if not package_root.is_dir():
        print(f"check_layering: no such directory: {package_root}")
        return 2

    violations = scan(package_root)
    if not violations:
        print(f"check_layering: OK ({package_root})")
        return 0

    print("check_layering: layer violations found")
    for violation in violations:
        print("  " + violation.render(relative_to=Path.cwd()))
    print(f"check_layering: {len(violations)} violation(s)")
    return 1


if __name__ == "__main__":
    sys.exit(main())

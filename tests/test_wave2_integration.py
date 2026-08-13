"""Cross-cutting invariants the Wave 2 integration depends on.

Two failure modes are guarded here, both of which cost this wave real time and
neither of which shows up as an error anywhere else.

The first is a model module that ``alembic/env.py`` does not import. Wave 2 added
two of them (``domain/price_models.py``, ``domain/events_model.py``) and
``MODEL_MODULES`` listed neither, so ``alembic revision --autogenerate`` compared
a metadata object that did not contain the new tables against a database that
also did not contain them, and cheerfully produced an empty migration. Nothing
raises. The schema simply drifts, and the only symptom is a test failing much
later for a reason that looks unrelated.

The second is ``MatchTier``, which is declared in ``domain/enums.py`` because
layer 2 may not import layer 3, and which seam I4 also names in
``enrichment/matching/types.py``. That file does not exist yet; when Wave 4
writes it, it must alias the domain enum rather than redeclare it. A redeclared
copy that drifts by one member writes rows ``ck_quote_line_match_tier_allowed``
rejects — at insert time, in production, not here.
"""

from __future__ import annotations

import ast
import importlib
from pathlib import Path

from titrate.domain.enums import MatchTier

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src"
PACKAGE_ROOT = SRC_ROOT / "titrate"
ALEMBIC_ENV = REPO_ROOT / "alembic" / "env.py"


def module_name(path: Path) -> str:
    return path.relative_to(SRC_ROOT).with_suffix("").as_posix().replace("/", ".")


def declared_model_modules() -> set[str]:
    """``MODEL_MODULES`` read out of ``alembic/env.py`` as source.

    Read rather than imported: importing ``env.py`` runs migrations against
    whatever database the settings point at, which is not a thing a test should
    do as a side effect of asking what a constant contains.
    """
    tree = ast.parse(ALEMBIC_ENV.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.AnnAssign | ast.Assign):
            targets = [node.target] if isinstance(node, ast.AnnAssign) else node.targets
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if "MODEL_MODULES" in names and node.value is not None:
                value = ast.literal_eval(node.value)
                return set(value)
    raise AssertionError(f"MODEL_MODULES not found in {ALEMBIC_ENV}")


def modules_declaring_tables() -> set[str]:
    """Every module under ``src/titrate`` holding a class that subclasses ``Base``."""
    found: set[str] = set()
    for path in sorted(PACKAGE_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ClassDef) and any(
                isinstance(base, ast.Name) and base.id == "Base" for base in node.bases
            ):
                found.add(module_name(path))
    return found


def test_every_module_declaring_a_table_is_imported_by_alembic_env() -> None:
    declared = declared_model_modules()
    holding_tables = modules_declaring_tables()
    missing = holding_tables - declared
    assert not missing, (
        f"{sorted(missing)} declare ORM tables but are absent from MODEL_MODULES in "
        f"{ALEMBIC_ENV.relative_to(REPO_ROOT)}. Autogenerate does not error on this — "
        "it emits an empty migration and the schema silently drifts."
    )


def test_model_modules_lists_nothing_that_does_not_exist() -> None:
    """A stale entry is harmless at runtime (``find_spec`` skips it) and misleading here."""
    for name in declared_model_modules():
        path = SRC_ROOT / (name.replace(".", "/") + ".py")
        assert path.is_file(), f"MODEL_MODULES names {name}, which is not a module"


def test_match_tier_has_exactly_one_declaration_and_any_other_is_an_alias() -> None:
    """Seam I4's enum is persisted vocabulary; two copies may not drift.

    While ``enrichment/matching/types.py`` does not exist this asserts the single
    declaration. The moment Wave 4 creates it, the second branch takes over and
    demands identity — not equality, identity, because two enums with the same
    members are still two types and only one of them is the one the CHECK
    constraint was rendered from.
    """
    declarations = {
        module_name(path)
        for path in sorted(PACKAGE_ROOT.rglob("*.py"))
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8")))
        if isinstance(node, ast.ClassDef) and node.name == "MatchTier"
    }
    assert declarations == {"titrate.domain.enums"}, (
        f"MatchTier is declared in {sorted(declarations)}. It is a persisted vocabulary backed "
        "by ck_quote_line_match_tier_allowed; enrichment/matching/types.py must alias "
        "titrate.domain.enums.MatchTier, never redeclare it."
    )

    seam = PACKAGE_ROOT / "enrichment" / "matching" / "types.py"
    if seam.is_file():
        # importlib rather than a plain import: the module does not exist yet, and
        # a static import of an absent module fails mypy for everyone until it does.
        module = importlib.import_module("titrate.enrichment.matching.types")
        assert module.MatchTier is MatchTier

"""Deterministic risk rules — spec §8. No model call appears in this package.

**This package root re-exports the pure vocabulary only, and that is a
constraint rather than an omission.** ``decision/agent_types.py`` — seam I5 —
imports ``RiskReport`` from here, and
``tests/decision/test_state_isolation.py`` runs a fresh interpreter that builds
an ``AgentState`` and then asserts nothing outside ``titrate.decision`` and no
SQLAlchemy is in ``sys.modules``. Anything this file imports is therefore in the
seam's import closure.

Three names are deliberately absent, and each one measurably breaks that test if
added: :func:`~titrate.decision.risk.engine.evaluate` and
:func:`~titrate.decision.risk.engine.persist` (``engine`` imports
``finding_model``, which imports ``infra.db`` for the declarative base),
:func:`~titrate.decision.risk.context.build_context` (a session and the ORM), and
:class:`~titrate.decision.risk.finding_model.RiskFindingRow` itself. Those are
the two modules named in ``scripts/check_layering.py``'s
``DECISION_IMPURE_MODULES``; import them by their full module path, which is
what the exception is for and what makes the dependency visible at the call
site::

    from titrate.decision.risk import RiskContext, RiskReport  # pure
    from titrate.decision.risk.engine import evaluate, persist  # holds a session
    from titrate.decision.risk.context import build_context     # holds a session
"""

from titrate.decision.risk.codes import (
    ADVISORY_CODES,
    BLOCKING_CODES,
    SEVERITY_BY_CODE,
    RuleCode,
)
from titrate.decision.risk.rules import (
    ALL_RULES,
    LineFacts,
    PriceBand,
    RiskContext,
    RiskThresholds,
    SupplierFacts,
)
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity

__all__ = [
    "ADVISORY_CODES",
    "ALL_RULES",
    "BLOCKING_CODES",
    "SEVERITY_BY_CODE",
    "LineFacts",
    "PriceBand",
    "RiskContext",
    "RiskFinding",
    "RiskReport",
    "RiskThresholds",
    "RuleCode",
    "Severity",
    "SupplierFacts",
]

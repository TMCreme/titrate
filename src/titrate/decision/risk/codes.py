"""The rule vocabulary of spec §8.1 — eight codes and their severities.

Its own module, and the only place either fact is written down, because both are
read from three directions that must not be allowed to drift:

* ``rules.py`` stamps a code onto every finding it builds;
* ``finding_model.py`` renders a ``CHECK`` constraint from this enum, so a code
  that exists only in Python cannot be inserted;
* the review UI (spec §9.2) prints the code verbatim to an operations person,
  who has to be able to look it up.

Severity is a property of the *rule*, not of the value that tripped it — spec
§8.1 fixes which five are blocking and which three are advisory — so it lives
here beside the code rather than being decided at each call site. Blocking means
immediate ``ESCALATE`` regardless of completeness or confidence; advisory does
not block a chase but does prevent auto-accept.

Pure module: nothing here imports a session, a settings object or an ORM row.
"""

from __future__ import annotations

from enum import StrEnum
from typing import Final

from titrate.decision.risk.types import Severity

__all__ = [
    "ADVISORY_CODES",
    "BLOCKING_CODES",
    "SEVERITY_BY_CODE",
    "RuleCode",
    "severity_of",
]


class RuleCode(StrEnum):
    """The eight rules of spec §8.1, in the order that table lists them.

    ``StrEnum`` so a code compares equal to, renders as and persists as the plain
    uppercase word — the row, the JSON payload and the UI all show the same
    string, and no mapping table is needed to read a ``risk_finding`` row by eye.
    """

    SUPPLIER_NOT_APPROVED = "SUPPLIER_NOT_APPROVED"
    PRODUCT_NOT_IN_CATALOGUE = "PRODUCT_NOT_IN_CATALOGUE"
    PRICE_OUTSIDE_BAND = "PRICE_OUTSIDE_BAND"
    SHELF_LIFE_BELOW_MIN = "SHELF_LIFE_BELOW_MIN"
    PRICE_REVISED_MID_THREAD = "PRICE_REVISED_MID_THREAD"
    QUANTITY_IMPLAUSIBLE = "QUANTITY_IMPLAUSIBLE"
    CURRENCY_UNEXPECTED = "CURRENCY_UNEXPECTED"
    LEAD_TIME_EXCESSIVE = "LEAD_TIME_EXCESSIVE"


SEVERITY_BY_CODE: Final[dict[RuleCode, Severity]] = {
    RuleCode.SUPPLIER_NOT_APPROVED: Severity.BLOCKING,
    RuleCode.PRODUCT_NOT_IN_CATALOGUE: Severity.BLOCKING,
    RuleCode.PRICE_OUTSIDE_BAND: Severity.BLOCKING,
    RuleCode.SHELF_LIFE_BELOW_MIN: Severity.BLOCKING,
    RuleCode.PRICE_REVISED_MID_THREAD: Severity.BLOCKING,
    RuleCode.QUANTITY_IMPLAUSIBLE: Severity.ADVISORY,
    RuleCode.CURRENCY_UNEXPECTED: Severity.ADVISORY,
    RuleCode.LEAD_TIME_EXCESSIVE: Severity.ADVISORY,
}

BLOCKING_CODES: Final[frozenset[RuleCode]] = frozenset(
    code for code, severity in SEVERITY_BY_CODE.items() if severity is Severity.BLOCKING
)
ADVISORY_CODES: Final[frozenset[RuleCode]] = frozenset(
    code for code, severity in SEVERITY_BY_CODE.items() if severity is Severity.ADVISORY
)


def severity_of(code: RuleCode) -> Severity:
    """The severity spec §8.1 assigns to ``code``.

    ``KeyError`` rather than a default: a new rule whose severity nobody decided
    must fail loudly here, not quietly become advisory and stop blocking quotes.
    """
    return SEVERITY_BY_CODE[code]


if set(SEVERITY_BY_CODE) != set(RuleCode):  # pragma: no cover - import-time guard
    missing = sorted(set(RuleCode) - set(SEVERITY_BY_CODE))
    raise RuntimeError(f"every RuleCode needs a severity; missing {missing}")

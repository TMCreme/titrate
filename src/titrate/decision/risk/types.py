"""Risk finding types — spec §8, plan.md Prompt 20 step 1.

Pure data. A finding exists so an operations person can be told *which rule
fired and on what value*; that is why ``observed_value`` and ``expected_bound``
are mandatory non-empty strings rather than optional decoration. A finding that
cannot explain itself is rejected at construction, not discovered in the review
UI as a blank cell.

Values are pre-rendered strings so the review UI can print them verbatim and the
persisted row needs no type tag: rules format their own ``Decimal`` prices,
dates and counts at the point where the units are still known.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from enum import StrEnum
from uuid import UUID

__all__ = ["RiskFinding", "RiskReport", "Severity"]


class Severity(StrEnum):
    """Blocking findings forbid ACCEPT outright; advisory ones forbid auto-accept.

    ``StrEnum`` so the value persists and renders as the plain word.
    """

    BLOCKING = "blocking"
    ADVISORY = "advisory"


def _require_text(value: str, *, label: str, rule_code: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(
            f"RiskFinding({rule_code or '<no rule_code>'}) requires a non-empty {label}: "
            "a finding that cannot explain itself is a bug"
        )
    return value


@dataclass(frozen=True, slots=True)
class RiskFinding:
    """One rule firing on one value.

    ``line_id`` is ``None`` for a quote-level finding (an unapproved supplier
    applies to the whole quote, not to a line).
    """

    rule_code: str
    severity: Severity
    line_id: UUID | None
    observed_value: str
    expected_bound: str
    message: str

    def __post_init__(self) -> None:
        _require_text(self.rule_code, label="rule_code", rule_code=self.rule_code)
        _require_text(self.observed_value, label="observed_value", rule_code=self.rule_code)
        _require_text(self.expected_bound, label="expected_bound", rule_code=self.rule_code)
        _require_text(self.message, label="message", rule_code=self.rule_code)
        if not isinstance(self.severity, Severity):
            raise ValueError(
                f"RiskFinding({self.rule_code}).severity must be a Severity, got {self.severity!r}"
            )

    @property
    def is_blocking(self) -> bool:
        return self.severity is Severity.BLOCKING


@dataclass(frozen=True, slots=True)
class RiskReport:
    """The findings of one evaluation pass, in the order the rules produced them.

    Constructing an empty report is the normal "nothing wrong" case, so
    ``RiskReport()`` is valid and deliberately cheap.
    """

    findings: tuple[RiskFinding, ...] = ()

    def __post_init__(self) -> None:
        # Accept any iterable at the call site (rules naturally build lists) but
        # store the immutable form, so a caller cannot mutate a report it was given.
        findings: Iterable[RiskFinding] = self.findings
        object.__setattr__(self, "findings", tuple(findings))
        for finding in self.findings:
            if not isinstance(finding, RiskFinding):
                raise TypeError(f"RiskReport takes RiskFinding objects, got {finding!r}")

    def blocking(self) -> tuple[RiskFinding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.BLOCKING)

    def advisory(self) -> tuple[RiskFinding, ...]:
        return tuple(f for f in self.findings if f.severity is Severity.ADVISORY)

    def has_blocking(self) -> bool:
        return any(f.severity is Severity.BLOCKING for f in self.findings)

    def has_advisory(self) -> bool:
        return any(f.severity is Severity.ADVISORY for f in self.findings)

    def __iter__(self) -> Iterator[RiskFinding]:
        return iter(self.findings)

    def __len__(self) -> int:
        return len(self.findings)

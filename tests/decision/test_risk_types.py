"""Risk finding types (spec §8): severity, self-explanation, and report queries."""

from __future__ import annotations

import dataclasses
from typing import Any
from uuid import UUID, uuid4

import pytest

from tests.factories import make_finding, make_report
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity

LINE_ID = UUID("00000000-0000-4000-8000-0000000000b2")


def blocking(rule_code: str = "SUPPLIER_NOT_APPROVED") -> RiskFinding:
    return make_finding(rule_code=rule_code, severity=Severity.BLOCKING, line_id=None)


def advisory(rule_code: str = "LEAD_TIME_EXCESSIVE") -> RiskFinding:
    return make_finding(rule_code=rule_code, severity=Severity.ADVISORY, line_id=LINE_ID)


# ------------------------------------------------------------------------- Severity


def test_severity_has_exactly_two_members() -> None:
    assert [member.name for member in Severity] == ["BLOCKING", "ADVISORY"]


def test_severity_renders_as_the_plain_word() -> None:
    # StrEnum: the value is persisted on risk_finding rows and shown in the review UI.
    assert Severity.BLOCKING.value == "blocking"
    assert Severity.ADVISORY.value == "advisory"
    assert isinstance(Severity.BLOCKING, str)
    assert f"{Severity.BLOCKING}" == "blocking"


# ---------------------------------------------------------------------- RiskFinding


def test_a_finding_carries_rule_value_and_bound() -> None:
    finding = RiskFinding(
        rule_code="PRICE_OUTSIDE_BAND",
        severity=Severity.BLOCKING,
        line_id=LINE_ID,
        observed_value="USD 12.50",
        expected_bound="USD 2.10 - USD 8.40",
        message="unit price outside the trailing band",
    )

    assert finding.is_blocking is True
    assert finding.line_id == LINE_ID
    assert finding.observed_value == "USD 12.50"
    assert finding.expected_bound == "USD 2.10 - USD 8.40"


def test_a_quote_level_finding_has_no_line() -> None:
    assert make_finding(line_id=None).line_id is None


@pytest.mark.parametrize(
    "blank_field", ["rule_code", "observed_value", "expected_bound", "message"]
)
@pytest.mark.parametrize("blank_value", ["", "   "])
def test_a_finding_that_cannot_explain_itself_is_rejected(
    blank_field: str, blank_value: str
) -> None:
    with pytest.raises(ValueError, match=blank_field):
        make_finding(**{blank_field: blank_value})


def test_severity_must_be_a_severity() -> None:
    with pytest.raises(ValueError, match="Severity"):
        make_finding(severity="blocking")


def test_findings_are_frozen() -> None:
    finding = make_finding()

    with pytest.raises(dataclasses.FrozenInstanceError):
        finding.severity = Severity.ADVISORY  # type: ignore[misc]


def test_findings_with_equal_values_are_equal() -> None:
    assert make_finding() == make_finding()
    assert make_finding() != make_finding(rule_code="SHELF_LIFE_BELOW_MIN")


# ----------------------------------------------------------------------- RiskReport


def test_empty_report_has_neither_severity() -> None:
    report = RiskReport()

    assert report.has_blocking() is False
    assert report.has_advisory() is False
    assert report.blocking() == ()
    assert report.advisory() == ()
    assert list(report) == []


def test_blocking_only_report() -> None:
    finding = blocking()
    report = make_report(finding)

    assert report.has_blocking() is True
    assert report.has_advisory() is False
    assert report.blocking() == (finding,)
    assert report.advisory() == ()


def test_advisory_only_report() -> None:
    finding = advisory()
    report = make_report(finding)

    assert report.has_blocking() is False
    assert report.has_advisory() is True
    assert report.blocking() == ()
    assert report.advisory() == (finding,)


def test_mixed_report_reports_both() -> None:
    block_1 = blocking("SUPPLIER_NOT_APPROVED")
    block_2 = blocking("SHELF_LIFE_BELOW_MIN")
    advise = advisory()
    report = make_report(block_1, advise, block_2)

    assert report.has_blocking() is True
    assert report.has_advisory() is True
    assert report.blocking() == (block_1, block_2)
    assert report.advisory() == (advise,)
    assert len(report) == 3


def test_report_preserves_the_order_rules_produced() -> None:
    findings = [blocking("A"), advisory("B"), blocking("C")]
    assert list(make_report(*findings)) == findings


def test_report_stores_an_immutable_copy_of_a_mutable_sequence() -> None:
    findings = [blocking()]
    report = RiskReport(findings)  # type: ignore[arg-type]

    findings.append(advisory())
    assert len(report) == 1
    assert isinstance(report.findings, tuple)


def test_report_rejects_anything_that_is_not_a_finding() -> None:
    not_a_finding: Any = ("PRICE_OUTSIDE_BAND", "blocking")

    with pytest.raises(TypeError, match="RiskFinding"):
        RiskReport((not_a_finding,))


def test_reports_are_frozen_and_comparable() -> None:
    report = make_report(blocking())

    with pytest.raises(dataclasses.FrozenInstanceError):
        report.findings = ()  # type: ignore[misc]

    assert make_report(blocking()) == make_report(blocking())
    assert make_report(blocking()) != make_report(advisory())


def test_a_finding_may_point_at_any_line() -> None:
    line_id = uuid4()
    assert make_finding(line_id=line_id).line_id == line_id

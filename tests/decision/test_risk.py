"""The deterministic risk engine — spec §8, plan.md Prompt 20.

Written before ``src/titrate/decision/risk/{codes,rules,engine,context}.py``
existed. This is the second-most safety-critical module in the project after
``select_action``, and its failure mode is quiet: a ``>=`` written as ``>`` moves
a *blocking* rule by exactly one unit and nothing downstream notices, because a
quote that should have been stopped simply proceeds.

So every rule is asserted three times — **at** its boundary, **just inside** it,
and **just outside** it — with the values chosen so that off-by-one in either
direction changes an answer. The boundary tests are the point of this file; the
rest is scaffolding around them.

Four structural properties are asserted separately, because they are the ones a
future edit is most likely to break without breaking a rule test:

* no model call appears anywhere in the package (spec §8's whole rationale);
* ``rules``/``engine``/``codes`` import without a database;
* ``evaluate`` is order-independent under a shuffled rule list;
* every code declared in ``codes.py`` is reachable from some context.
"""

from __future__ import annotations

import ast
import os
import random
import subprocess
import sys
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any
from uuid import UUID, uuid4

import pytest
from sqlalchemy import Table, select
from sqlalchemy.orm import Session

from titrate.decision.risk import context as context_module
from titrate.decision.risk import engine as engine_module
from titrate.decision.risk import rules as rules_module
from titrate.decision.risk.codes import (
    ADVISORY_CODES,
    BLOCKING_CODES,
    SEVERITY_BY_CODE,
    RuleCode,
)
from titrate.decision.risk.context import build_context
from titrate.decision.risk.engine import RULES, evaluate, persist
from titrate.decision.risk.finding_model import RiskFindingRow
from titrate.decision.risk.rules import (
    LineFacts,
    PriceBand,
    RiskContext,
    RiskThresholds,
    SupplierFacts,
    currency_unexpected,
    lead_time_excessive,
    price_outside_band,
    price_revised_mid_thread,
    product_not_in_catalogue,
    quantity_implausible,
    shelf_life_below_min,
    supplier_not_approved,
)
from titrate.decision.risk.types import RiskFinding, RiskReport, Severity
from titrate.domain.models import CatalogueProduct, Quote, QuoteLine, Supplier
from titrate.domain.price_models import PriceHistory
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.infra.clock import VirtualClock

# Virtual "now" for every pure test. Fixed, because SUPPLIER_NOT_APPROVED
# compares a date against it and a moving `now` would make the boundary tests
# pass on some days and fail on others.
NOW = datetime(2026, 3, 10, 9, 0, tzinfo=UTC)
TODAY = NOW.date()

QUOTE_ID = UUID("00000000-0000-4000-8000-000000000001")
LINE_ID = UUID("00000000-0000-4000-8000-0000000000a1")
SUPPLIER_ID = UUID("00000000-0000-4000-8000-0000000000b1")
PRODUCT_ID = UUID("00000000-0000-4000-8000-0000000000c1")

PACKAGE_DIR = Path(rules_module.__file__).parent


# --------------------------------------------------------------------------
# hand-built objects only: no fixtures, no database, no mocks (AGENT_CONTRACT §7)
# --------------------------------------------------------------------------

_LINE_DEFAULTS: dict[str, Any] = {
    "line_id": LINE_ID,
    "line_no": 1,
    "product_text": "amoxicillin 500 mg capsule",
    "matched_product_id": PRODUCT_ID,
    "match_tier": "exact",
    "unit_price": Decimal("5.0000"),
    "currency": "USD",
    "quantity": 10_000,
    "lead_time_days": 30,
    "shelf_life_months": 36,
    "price_band": None,
    "median_historical_quantity": None,
    "previous_unit_price": None,
    "previous_round_no": None,
}

_SUPPLIER_DEFAULTS: dict[str, Any] = {
    "supplier_id": SUPPLIER_ID,
    "name": "Meridian Generics Private Limited",
    "is_approved": True,
    "approved_until": None,
    "known_currencies": frozenset(),
}


def make_line(**overrides: Any) -> LineFacts:
    """A clean line: nothing about it fires any rule."""
    unknown = set(overrides) - set(_LINE_DEFAULTS)
    assert not unknown, f"LineFacts has no field(s) {sorted(unknown)}"
    return LineFacts(**{**_LINE_DEFAULTS, **overrides})


def make_supplier(**overrides: Any) -> SupplierFacts:
    unknown = set(overrides) - set(_SUPPLIER_DEFAULTS)
    assert not unknown, f"SupplierFacts has no field(s) {sorted(unknown)}"
    return SupplierFacts(**{**_SUPPLIER_DEFAULTS, **overrides})


def make_context(
    *lines: LineFacts,
    supplier: SupplierFacts | None = None,
    thresholds: RiskThresholds | None = None,
    as_of: datetime = NOW,
) -> RiskContext:
    return RiskContext(
        quote_id=QUOTE_ID,
        supplier=supplier if supplier is not None else make_supplier(),
        lines=lines if lines else (make_line(),),
        as_of=as_of,
        thresholds=thresholds if thresholds is not None else RiskThresholds(),
    )


def band(low: str, high: str, *, currency: str = "USD", observations: int = 36) -> PriceBand:
    return PriceBand(
        low=Decimal(low), high=Decimal(high), currency=currency, observations=observations
    )


def codes(findings: tuple[RiskFinding, ...] | RiskReport) -> list[str]:
    return [f.rule_code for f in findings]


class TestTheCleanContextFiresNothing:
    """The baseline every boundary test is a one-field departure from."""

    def test_a_clean_quote_produces_an_empty_report(self) -> None:
        report = evaluate(make_context())
        assert list(report) == []
        assert not report.has_blocking()
        assert not report.has_advisory()

    def test_every_rule_individually_returns_nothing_on_it(self) -> None:
        context = make_context()
        for rule in RULES:
            assert rule(context) == (), f"{rule.__name__} fired on the clean context"


class TestSupplierNotApproved:
    """spec §8.1: ``is_approved`` false, or ``approved_until`` past. Blocking."""

    def test_an_unapproved_supplier_is_blocking(self) -> None:
        findings = supplier_not_approved(make_context(supplier=make_supplier(is_approved=False)))
        assert len(findings) == 1
        assert findings[0].rule_code == RuleCode.SUPPLIER_NOT_APPROVED
        assert findings[0].severity is Severity.BLOCKING

    def test_the_finding_is_quote_level_not_line_level(self) -> None:
        (finding,) = supplier_not_approved(
            make_context(supplier=make_supplier(is_approved=False)),
        )
        assert finding.line_id is None

    def test_approval_lapsing_tomorrow_does_not_fire(self) -> None:
        supplier = make_supplier(approved_until=TODAY + timedelta(days=1))
        assert supplier_not_approved(make_context(supplier=supplier)) == ()

    def test_approval_lapsing_today_does_not_fire(self) -> None:
        # The boundary. ``approved_until`` names the last day the approval is
        # good for, so a quote received on that date is still covered.
        supplier = make_supplier(approved_until=TODAY)
        assert supplier_not_approved(make_context(supplier=supplier)) == ()

    def test_approval_that_lapsed_yesterday_fires(self) -> None:
        supplier = make_supplier(approved_until=TODAY - timedelta(days=1))
        (finding,) = supplier_not_approved(make_context(supplier=supplier))
        assert finding.rule_code == RuleCode.SUPPLIER_NOT_APPROVED
        assert (TODAY - timedelta(days=1)).isoformat() in finding.observed_value

    def test_the_boundary_is_read_off_as_of_not_wall_time(self) -> None:
        supplier = make_supplier(approved_until=date(2026, 1, 1))
        before = make_context(supplier=supplier, as_of=datetime(2026, 1, 1, 23, 59, tzinfo=UTC))
        after = make_context(supplier=supplier, as_of=datetime(2026, 1, 2, 0, 1, tzinfo=UTC))
        assert supplier_not_approved(before) == ()
        assert len(supplier_not_approved(after)) == 1

    def test_no_expiry_and_approved_is_silent(self) -> None:
        assert supplier_not_approved(make_context()) == ()

    def test_exactly_one_finding_when_both_conditions_hold(self) -> None:
        supplier = make_supplier(is_approved=False, approved_until=TODAY - timedelta(days=400))
        findings = supplier_not_approved(make_context(supplier=supplier))
        assert len(findings) == 1

    def test_a_complete_quote_from_an_unapproved_supplier_still_blocks(self) -> None:
        # plan.md Prompt 20's named case: nothing is missing, nothing else is
        # odd, and the quote must still not auto-accept.
        complete = make_line(
            unit_price=Decimal("1.2500"),
            quantity=5_000,
            currency="USD",
            lead_time_days=45,
            shelf_life_months=36,
            price_band=band("0.5000", "3.0000"),
        )
        report = evaluate(make_context(complete, supplier=make_supplier(is_approved=False)))
        assert report.has_blocking()
        assert codes(report) == [RuleCode.SUPPLIER_NOT_APPROVED]


class TestProductNotInCatalogue:
    """spec §8.1: no match at any cascade tier. Blocking."""

    def test_a_line_the_cascade_could_not_resolve_is_blocking(self) -> None:
        line = make_line(matched_product_id=None, match_tier="none", product_text="Serotivir")
        (finding,) = product_not_in_catalogue(make_context(line))
        assert finding.severity is Severity.BLOCKING
        assert finding.line_id == LINE_ID
        assert "Serotivir" in finding.observed_value

    def test_a_matched_line_is_silent(self) -> None:
        assert product_not_in_catalogue(make_context()) == ()

    def test_a_line_the_cascade_has_not_run_on_yet_is_silent(self) -> None:
        # match_tier NULL means "matching has not happened", which is not the
        # same fact as "matching happened and found nothing". Firing here would
        # block every quote in the window between extraction and matching.
        line = make_line(matched_product_id=None, match_tier=None)
        assert product_not_in_catalogue(make_context(line)) == ()

    def test_one_finding_per_unmatched_line_and_none_for_the_others(self) -> None:
        good = make_line(line_id=uuid4(), line_no=1)
        bad = make_line(line_id=uuid4(), line_no=2, matched_product_id=None, match_tier="none")
        findings = product_not_in_catalogue(make_context(good, bad))
        assert len(findings) == 1
        assert findings[0].line_id == bad.line_id


class TestPriceOutsideBand:
    """spec §8.1: outside ±sigma of the trailing mean. Blocking.

    The sigma lives in ``settings.risk.price_band_sigma`` and is applied by
    ``price_band()`` when the band is computed, so the rule's own boundary is
    the band's endpoints — inclusive, because a price *on* the bound is inside
    ±sigma and blocking it would be the off-by-one this class exists to catch.
    """

    BAND = band("2.0000", "8.0000")

    def _fire(self, price: str) -> tuple[RiskFinding, ...]:
        return price_outside_band(
            make_context(make_line(unit_price=Decimal(price), price_band=self.BAND))
        )

    def test_a_price_inside_the_band_is_silent(self) -> None:
        assert self._fire("5.0000") == ()

    def test_a_price_exactly_on_the_lower_bound_is_silent(self) -> None:
        assert self._fire("2.0000") == ()

    def test_a_price_exactly_on_the_upper_bound_is_silent(self) -> None:
        assert self._fire("8.0000") == ()

    def test_one_ten_thousandth_inside_the_lower_bound_is_silent(self) -> None:
        assert self._fire("2.0001") == ()

    def test_one_ten_thousandth_below_the_lower_bound_fires(self) -> None:
        (finding,) = self._fire("1.9999")
        assert finding.severity is Severity.BLOCKING
        assert "1.9999" in finding.observed_value

    def test_one_ten_thousandth_inside_the_upper_bound_is_silent(self) -> None:
        assert self._fire("7.9999") == ()

    def test_one_ten_thousandth_above_the_upper_bound_fires(self) -> None:
        (finding,) = self._fire("8.0001")
        assert finding.severity is Severity.BLOCKING
        assert "8.0001" in finding.observed_value

    def test_the_expected_bound_states_both_ends(self) -> None:
        (finding,) = self._fire("9.0000")
        assert "2.0000" in finding.expected_bound
        assert "8.0000" in finding.expected_bound

    def test_a_product_with_no_band_produces_no_finding(self) -> None:
        # price_band() raises InsufficientPriceHistoryError below two
        # observations; context.py turns that into ``price_band=None``, which is
        # "no band exists" and must never be read as a violation.
        line = make_line(unit_price=Decimal("9999.0000"), price_band=None)
        assert price_outside_band(make_context(line)) == ()

    def test_a_line_with_no_price_produces_no_finding(self) -> None:
        line = make_line(unit_price=None, price_band=self.BAND)
        assert price_outside_band(make_context(line)) == ()

    def test_a_currency_mismatch_is_named_in_the_finding(self) -> None:
        line = make_line(
            unit_price=Decimal("9.0000"), currency="GBP", price_band=band("2.0000", "8.0000")
        )
        (finding,) = price_outside_band(make_context(line))
        assert "GBP" in finding.observed_value
        assert "USD" in finding.expected_bound
        assert "no FX conversion" in finding.message


class TestShelfLifeBelowMin:
    """spec §8.1: below the configured minimum (default 24). Blocking."""

    def _fire(self, months: int | None, minimum: int = 24) -> tuple[RiskFinding, ...]:
        return shelf_life_below_min(
            make_context(
                make_line(shelf_life_months=months),
                thresholds=RiskThresholds(min_shelf_life_months=minimum),
            )
        )

    def test_one_month_above_the_minimum_is_silent(self) -> None:
        assert self._fire(25) == ()

    def test_exactly_the_minimum_is_silent(self) -> None:
        assert self._fire(24) == ()

    def test_one_month_below_the_minimum_fires(self) -> None:
        (finding,) = self._fire(23)
        assert finding.severity is Severity.BLOCKING
        assert "23" in finding.observed_value
        assert "24" in finding.expected_bound

    def test_the_minimum_comes_from_the_thresholds_not_a_constant(self) -> None:
        assert self._fire(30, minimum=36) != ()
        assert self._fire(30, minimum=24) == ()

    def test_an_unstated_shelf_life_is_not_a_violation(self) -> None:
        # Absence is an outstanding field for the chase loop, not a risk finding.
        assert self._fire(None) == ()


class TestPriceRevisedMidThread:
    """spec §8.1: a reply changes a previously supplied unit price. Blocking."""

    def test_an_unchanged_price_is_silent(self) -> None:
        line = make_line(unit_price=Decimal("5.0000"), previous_unit_price=Decimal("5.0000"))
        assert price_revised_mid_thread(make_context(line)) == ()

    def test_an_equal_price_written_at_a_different_scale_is_silent(self) -> None:
        # numeric(14,4) round-trips can change the scale; 5.0 and 5.0000 are the
        # same price and revising nothing must not block a quote.
        line = make_line(unit_price=Decimal("5.0000"), previous_unit_price=Decimal("5.0"))
        assert price_revised_mid_thread(make_context(line)) == ()

    def test_the_smallest_representable_change_fires(self) -> None:
        line = make_line(unit_price=Decimal("5.0001"), previous_unit_price=Decimal("5.0000"))
        (finding,) = price_revised_mid_thread(make_context(line))
        assert finding.severity is Severity.BLOCKING
        assert "5.0001" in finding.observed_value
        assert "5.0000" in finding.expected_bound

    def test_a_line_with_no_previous_price_is_silent(self) -> None:
        assert price_revised_mid_thread(make_context()) == ()

    def test_a_price_withdrawn_rather_than_revised_is_silent(self) -> None:
        line = make_line(unit_price=None, previous_unit_price=Decimal("5.0000"))
        assert price_revised_mid_thread(make_context(line)) == ()

    def test_the_round_it_was_first_quoted_in_is_reported_when_known(self) -> None:
        line = make_line(
            unit_price=Decimal("6.0000"),
            previous_unit_price=Decimal("5.0000"),
            previous_round_no=1,
        )
        (finding,) = price_revised_mid_thread(make_context(line))
        assert "round 1" in finding.expected_bound


class TestQuantityImplausible:
    """spec §8.1: more than 100x the median historical order. Advisory."""

    def _fire(
        self, quantity: int | None, median: int | None, limit: int = 100
    ) -> tuple[RiskFinding, ...]:
        return quantity_implausible(
            make_context(
                make_line(quantity=quantity, median_historical_quantity=median),
                thresholds=RiskThresholds(quantity_multiple_limit=limit),
            )
        )

    def test_just_under_the_multiple_is_silent(self) -> None:
        assert self._fire(49_999, 500) == ()

    def test_exactly_the_multiple_is_silent(self) -> None:
        # "> 100x", so 100x itself is inside.
        assert self._fire(50_000, 500) == ()

    def test_one_unit_above_the_multiple_fires(self) -> None:
        (finding,) = self._fire(50_001, 500)
        assert finding.severity is Severity.ADVISORY
        assert "50001" in finding.observed_value.replace(",", "")

    def test_the_multiple_comes_from_the_thresholds(self) -> None:
        assert self._fire(50_001, 500, limit=200) == ()

    def test_a_product_with_no_order_history_produces_no_finding(self) -> None:
        assert self._fire(5_000_000, None) == ()

    def test_a_zero_median_produces_no_finding(self) -> None:
        # 100 x 0 is 0, and a bound of "at most zero" would flag every quote for
        # a product whose only historical orders were themselves zero.
        assert self._fire(1, 0) == ()

    def test_an_unstated_quantity_produces_no_finding(self) -> None:
        assert self._fire(None, 500) == ()


class TestCurrencyUnexpected:
    """spec §8.1: not in the supplier's historical set. Advisory."""

    def test_a_currency_the_supplier_has_used_before_is_silent(self) -> None:
        supplier = make_supplier(known_currencies=frozenset({"USD", "EUR"}))
        assert currency_unexpected(make_context(supplier=supplier)) == ()

    def test_a_currency_the_supplier_has_never_used_fires(self) -> None:
        supplier = make_supplier(known_currencies=frozenset({"USD"}))
        line = make_line(currency="GBP")
        (finding,) = currency_unexpected(make_context(line, supplier=supplier))
        assert finding.severity is Severity.ADVISORY
        assert "GBP" in finding.observed_value
        assert "USD" in finding.expected_bound

    def test_a_supplier_with_no_history_produces_no_finding(self) -> None:
        # An empty set is "we have never seen this supplier quote", which cannot
        # make any currency unexpected. Firing here would flag every first quote.
        supplier = make_supplier(known_currencies=frozenset())
        assert currency_unexpected(make_context(make_line(currency="GBP"), supplier=supplier)) == ()

    def test_an_unstated_currency_produces_no_finding(self) -> None:
        supplier = make_supplier(known_currencies=frozenset({"USD"}))
        assert currency_unexpected(make_context(make_line(currency=None), supplier=supplier)) == ()

    def test_the_comparison_is_case_insensitive_on_the_iso_code(self) -> None:
        supplier = make_supplier(known_currencies=frozenset({"USD"}))
        assert currency_unexpected(make_context(make_line(currency="usd"), supplier=supplier)) == ()

    def test_one_finding_per_offending_line(self) -> None:
        supplier = make_supplier(known_currencies=frozenset({"USD"}))
        lines = (
            make_line(line_id=uuid4(), line_no=1, currency="USD"),
            make_line(line_id=uuid4(), line_no=2, currency="GBP"),
            make_line(line_id=uuid4(), line_no=3, currency="GBP"),
        )
        assert len(currency_unexpected(make_context(*lines, supplier=supplier))) == 2


class TestLeadTimeExcessive:
    """spec §8.1: over 180 days. Advisory."""

    def _fire(self, days: int | None, maximum: int = 180) -> tuple[RiskFinding, ...]:
        return lead_time_excessive(
            make_context(
                make_line(lead_time_days=days),
                thresholds=RiskThresholds(max_lead_time_days=maximum),
            )
        )

    def test_one_day_under_the_maximum_is_silent(self) -> None:
        assert self._fire(179) == ()

    def test_exactly_the_maximum_is_silent(self) -> None:
        assert self._fire(180) == ()

    def test_one_day_over_the_maximum_fires(self) -> None:
        (finding,) = self._fire(181)
        assert finding.severity is Severity.ADVISORY
        assert "181" in finding.observed_value
        assert "180" in finding.expected_bound

    def test_the_maximum_comes_from_the_thresholds(self) -> None:
        assert self._fire(181, maximum=365) == ()

    def test_an_unstated_lead_time_produces_no_finding(self) -> None:
        assert self._fire(None) == ()


class TestEveryFindingExplainsItself:
    """spec §8: an operations person must be told which rule fired, and on what."""

    @staticmethod
    def worst_case_context(line_id: UUID = LINE_ID) -> RiskContext:
        """One context that trips all eight rules at once."""
        return make_context(
            make_line(
                line_id=line_id,
                line_no=1,
                product_text="Serotivir 200 mg tablet",
                matched_product_id=None,
                match_tier="none",
                unit_price=Decimal("99.0000"),
                currency="GBP",
                quantity=5_000_000,
                lead_time_days=365,
                shelf_life_months=6,
                price_band=band("2.0000", "8.0000"),
                median_historical_quantity=10_000,
                previous_unit_price=Decimal("12.0000"),
                previous_round_no=1,
            ),
            supplier=make_supplier(
                is_approved=False,
                approved_until=TODAY - timedelta(days=30),
                known_currencies=frozenset({"USD"}),
            ),
        )

    def test_all_eight_rules_fire_on_the_worst_case(self) -> None:
        report = evaluate(self.worst_case_context())
        assert set(codes(report)) == {str(code) for code in RuleCode}

    def test_every_finding_carries_an_observed_and_an_expected_value(self) -> None:
        for finding in evaluate(self.worst_case_context()):
            assert finding.observed_value.strip(), finding.rule_code
            assert finding.expected_bound.strip(), finding.rule_code
            assert finding.message.strip(), finding.rule_code

    def test_the_observed_value_contains_the_number_that_was_compared(self) -> None:
        observed = {f.rule_code: f.observed_value for f in evaluate(self.worst_case_context())}
        assert "99.0000" in observed[RuleCode.PRICE_OUTSIDE_BAND]
        assert "6" in observed[RuleCode.SHELF_LIFE_BELOW_MIN]
        assert "365" in observed[RuleCode.LEAD_TIME_EXCESSIVE]
        assert "GBP" in observed[RuleCode.CURRENCY_UNEXPECTED]
        assert "5000000" in observed[RuleCode.QUANTITY_IMPLAUSIBLE].replace(",", "")

    def test_a_finding_cannot_be_constructed_without_its_values(self) -> None:
        # Enforced by RiskFinding itself (Wave 1); asserted here because it is
        # the guarantee the whole package rests on.
        with pytest.raises(ValueError, match="explain itself"):
            RiskFinding(
                rule_code=RuleCode.LEAD_TIME_EXCESSIVE,
                severity=Severity.ADVISORY,
                line_id=None,
                observed_value="",
                expected_bound="<= 180 days",
                message="lead time too long",
            )

    def test_line_level_findings_name_their_line(self) -> None:
        quote_level = {RuleCode.SUPPLIER_NOT_APPROVED}
        for finding in evaluate(self.worst_case_context()):
            if finding.rule_code in quote_level:
                assert finding.line_id is None
            else:
                assert finding.line_id == LINE_ID


class TestTheCodeTable:
    """Every code in codes.py is reachable, and its severity matches spec §8.1."""

    def test_the_eight_codes_are_exactly_the_spec_table(self) -> None:
        assert {str(code) for code in RuleCode} == {
            "SUPPLIER_NOT_APPROVED",
            "PRODUCT_NOT_IN_CATALOGUE",
            "PRICE_OUTSIDE_BAND",
            "SHELF_LIFE_BELOW_MIN",
            "PRICE_REVISED_MID_THREAD",
            "QUANTITY_IMPLAUSIBLE",
            "CURRENCY_UNEXPECTED",
            "LEAD_TIME_EXCESSIVE",
        }

    def test_every_code_has_a_severity(self) -> None:
        assert set(SEVERITY_BY_CODE) == set(RuleCode)

    def test_the_severities_are_the_ones_spec_8_1_assigns(self) -> None:
        assert (
            frozenset(
                {
                    RuleCode.SUPPLIER_NOT_APPROVED,
                    RuleCode.PRODUCT_NOT_IN_CATALOGUE,
                    RuleCode.PRICE_OUTSIDE_BAND,
                    RuleCode.SHELF_LIFE_BELOW_MIN,
                    RuleCode.PRICE_REVISED_MID_THREAD,
                }
            )
            == BLOCKING_CODES
        )
        assert (
            frozenset(
                {
                    RuleCode.QUANTITY_IMPLAUSIBLE,
                    RuleCode.CURRENCY_UNEXPECTED,
                    RuleCode.LEAD_TIME_EXCESSIVE,
                }
            )
            == ADVISORY_CODES
        )
        assert set(RuleCode) == BLOCKING_CODES | ADVISORY_CODES

    def test_every_code_is_reachable_from_some_context(self) -> None:
        # The check that codes.py is a description of the engine rather than an
        # aspiration: a code nobody can trigger is dead vocabulary.
        reached = set(codes(evaluate(TestEveryFindingExplainsItself.worst_case_context())))
        assert reached == {str(code) for code in RuleCode}

    def test_each_finding_carries_the_severity_its_code_declares(self) -> None:
        for finding in evaluate(TestEveryFindingExplainsItself.worst_case_context()):
            assert finding.severity is SEVERITY_BY_CODE[RuleCode(finding.rule_code)]

    def test_there_is_one_rule_function_per_code(self) -> None:
        assert len(RULES) == len(RuleCode)


class TestEvaluateIsOrderIndependent:
    def test_shuffling_the_rules_produces_an_identical_report(self) -> None:
        context = TestEveryFindingExplainsItself.worst_case_context()
        reference = evaluate(context)
        rng = random.Random(20260316)
        for _ in range(25):
            shuffled = list(RULES)
            rng.shuffle(shuffled)
            assert evaluate(context, rules=shuffled) == reference

    def test_shuffling_produces_the_same_order_not_just_the_same_set(self) -> None:
        context = TestEveryFindingExplainsItself.worst_case_context()
        reference = codes(evaluate(context))
        rng = random.Random(7)
        shuffled = list(RULES)
        rng.shuffle(shuffled)
        assert codes(evaluate(context, rules=shuffled)) == reference

    def test_the_report_is_stable_across_repeated_evaluation(self) -> None:
        context = TestEveryFindingExplainsItself.worst_case_context()
        assert evaluate(context) == evaluate(context)

    def test_findings_are_grouped_by_line_in_line_order(self) -> None:
        lines = tuple(
            make_line(
                line_id=UUID(int=index),
                line_no=index,
                lead_time_days=200,
                shelf_life_months=6,
            )
            for index in (1, 2, 3)
        )
        report = evaluate(make_context(*lines, supplier=make_supplier(is_approved=False)))
        # The quote-level finding first, then two findings per line in line order.
        assert [f.line_id for f in report] == [
            None,
            UUID(int=1),
            UUID(int=1),
            UUID(int=2),
            UUID(int=2),
            UUID(int=3),
            UUID(int=3),
        ]

    def test_a_rule_list_that_omits_a_rule_omits_only_its_findings(self) -> None:
        context = TestEveryFindingExplainsItself.worst_case_context()
        without = [rule for rule in RULES if rule is not lead_time_excessive]
        assert RuleCode.LEAD_TIME_EXCESSIVE not in codes(evaluate(context, rules=without))
        assert RuleCode.SHELF_LIFE_BELOW_MIN in codes(evaluate(context, rules=without))


class TestTheReportSeparatesBlockingFromAdvisory:
    def test_advisories_alone_do_not_block(self) -> None:
        line = make_line(lead_time_days=200, quantity=5_000_000, median_historical_quantity=1_000)
        report = evaluate(make_context(line))
        assert report.has_advisory()
        assert not report.has_blocking()

    def test_a_blocking_finding_is_reported_as_blocking(self) -> None:
        report = evaluate(make_context(make_line(shelf_life_months=6)))
        assert report.has_blocking()
        assert codes(report.blocking()) == [RuleCode.SHELF_LIFE_BELOW_MIN]


class TestThePackageIsDeterministic:
    """spec §8: 'wholly deterministic. No model call anywhere in this layer.'"""

    @staticmethod
    def _imports(path: Path) -> set[str]:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        found: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                found.update(alias.name for alias in node.names)
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module)
        return found

    def test_no_module_in_the_package_imports_a_model_client(self) -> None:
        forbidden = ("llm", "anthropic", "openai", "embeddings")
        for path in sorted(PACKAGE_DIR.rglob("*.py")):
            for imported in self._imports(path):
                assert not any(part in imported.split(".") for part in forbidden), (
                    f"{path.name} imports {imported}; spec §8 forbids a model call in this package"
                )

    def test_no_module_in_the_package_mentions_a_model_call_at_all(self) -> None:
        for path in sorted(PACKAGE_DIR.rglob("*.py")):
            source = path.read_text(encoding="utf-8")
            for banned in ("LLMClient", "structured(", "await client"):
                assert banned not in source, f"{path.name} contains {banned!r}"

    def test_the_pure_modules_declare_no_async_function(self) -> None:
        for name in ("codes.py", "rules.py", "engine.py"):
            tree = ast.parse((PACKAGE_DIR / name).read_text(encoding="utf-8"))
            assert not [n for n in ast.walk(tree) if isinstance(n, ast.AsyncFunctionDef)], name

    def test_rules_and_codes_import_nothing_outside_the_pure_core(self) -> None:
        # rules.py and codes.py are the pieces that must stay hand-testable:
        # no session, no settings object, no ORM row.
        for name in ("codes.py", "rules.py"):
            for imported in self._imports(PACKAGE_DIR / name):
                assert not imported.startswith("titrate.infra"), f"{name} imports {imported}"
                assert not imported.startswith("titrate.domain"), f"{name} imports {imported}"
                assert not imported.startswith("sqlalchemy"), f"{name} imports {imported}"

    def test_rules_engine_and_codes_import_without_a_database(self) -> None:
        # A subprocess with no DATABASE__URL at all: if importing these modules
        # needed configuration or a connection, this would fail.
        env = {k: v for k, v in os.environ.items() if not k.startswith(("DATABASE", "TITRATE"))}
        env.pop("LLM__MODE", None)
        result = subprocess.run(  # noqa: S603 - fixed argv, no shell
            [
                sys.executable,
                "-c",
                "import titrate.decision.risk.codes, titrate.decision.risk.rules, "
                "titrate.decision.risk.engine as e; print(len(e.RULES))",
            ],
            capture_output=True,
            text=True,
            env=env,
            check=False,
        )
        assert result.returncode == 0, result.stderr
        assert result.stdout.strip() == "8"


class TestRiskThresholds:
    def test_the_defaults_are_the_spec_defaults(self) -> None:
        thresholds = RiskThresholds()
        assert thresholds.min_shelf_life_months == 24
        assert thresholds.price_band_sigma == Decimal("2.5")
        assert thresholds.quantity_multiple_limit == 100
        assert thresholds.max_lead_time_days == 180

    def test_they_can_be_read_off_the_configured_settings(self, settings: Any) -> None:
        thresholds = RiskThresholds.from_settings(settings.risk)
        assert thresholds.min_shelf_life_months == settings.risk.min_shelf_life_months
        assert thresholds.price_band_sigma == settings.risk.price_band_sigma
        assert thresholds.quantity_multiple_limit == settings.risk.quantity_multiple_limit
        assert thresholds.max_lead_time_days == settings.risk.max_lead_time_days

    def test_a_naive_as_of_is_refused(self) -> None:
        with pytest.raises(ValueError, match="timezone-aware"):
            make_context(as_of=datetime(2026, 3, 10, 9, 0))  # noqa: DTZ001 - the point of the test


# --------------------------------------------------------------------------
# the impure half: context.py and engine.persist against a real database
# --------------------------------------------------------------------------


@pytest.fixture
def risk_table(db_session: Session) -> None:
    """Create ``risk_finding`` for the test if the migration has not landed yet.

    AGENT_CONTRACT §6 forbids a build agent from authoring an Alembic revision,
    so the wave that declares this table cannot also migrate it. ``checkfirst``
    makes this a no-op the moment the integrator's autogenerated revision exists,
    and the DDL is the same metadata the revision is generated from — so this
    never diverges from what production will have.
    """
    table = RiskFindingRow.__table__
    assert isinstance(table, Table)
    table.create(bind=db_session.connection(), checkfirst=True)


def _supplier(session: Session, **overrides: Any) -> Supplier:
    fields: dict[str, Any] = {
        "name": "Meridian Generics Private Limited",
        "email": "quotes@meridian.example",
        "is_approved": True,
        "persona": "cooperative",
        "persona_seed": 1,
        **overrides,
    }
    supplier = Supplier(**fields)
    session.add(supplier)
    session.flush()
    return supplier


def _product(session: Session) -> CatalogueProduct:
    product = CatalogueProduct(
        inn="amoxicillin",
        inn_normalised="amoxicillin",
        strength_value=Decimal("500"),
        strength_unit="mg",
        dosage_form="capsule",
    )
    session.add(product)
    session.flush()
    return product


def _observations(session: Session, product: CatalogueProduct, prices: list[str]) -> None:
    for index, price in enumerate(prices):
        session.add(
            PriceHistory(
                catalogue_product_id=product.id,
                unit_price=Decimal(price),
                currency="USD",
                observed_at=NOW - timedelta(days=30 * (index + 1)),
            )
        )
    session.flush()


def _quote(
    session: Session,
    supplier: Supplier,
    *,
    received_at: datetime = NOW,
    lines: list[dict[str, Any]] | None = None,
) -> Quote:
    repository = QuoteRepository(VirtualClock(received_at))
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=supplier.id,
            source_type="pdf",
            source_uri="file:///corpus/quote.pdf",
            raw_text="a quotation",
            received_at=received_at,
        ),
    )
    for index, fields in enumerate(lines or [], start=1):
        session.add(QuoteLine(quote_id=quote.id, line_no=index, **fields))
    session.flush()
    return quote


class TestBuildContext:
    def test_it_reads_the_supplier_and_the_lines_off_the_row(self, db_session: Session) -> None:
        supplier = _supplier(db_session, is_approved=False)
        product = _product(db_session)
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "product_text": "amoxicillin 500 mg capsule",
                    "unit_price": Decimal("1.5000"),
                    "currency": "USD",
                    "quantity": 1_000,
                    "lead_time_days": 30,
                    "shelf_life_months": 36,
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                }
            ],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.quote_id == quote.id
        assert context.supplier.is_approved is False
        assert context.supplier.name == supplier.name
        assert len(context.lines) == 1
        assert context.lines[0].unit_price == Decimal("1.5000")
        assert context.lines[0].matched_product_id == product.id

    def test_a_product_with_one_observation_yields_no_band_and_no_finding(
        self, db_session: Session
    ) -> None:
        # price_band() raises InsufficientPriceHistoryError below two
        # observations. The builder must read that as "no band" and the rule
        # must then say nothing — not invent a bound, not flag the line.
        supplier = _supplier(db_session)
        product = _product(db_session)
        _observations(db_session, product, ["1.0000"])
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "unit_price": Decimal("999.0000"),
                    "currency": "USD",
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                }
            ],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.lines[0].price_band is None
        assert codes(evaluate(context)) == []

    def test_two_observations_are_enough_for_a_band(self, db_session: Session) -> None:
        supplier = _supplier(db_session)
        product = _product(db_session)
        _observations(db_session, product, ["1.0000", "2.0000"])
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "unit_price": Decimal("999.0000"),
                    "currency": "USD",
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                }
            ],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.lines[0].price_band is not None
        assert context.lines[0].price_band.observations == 2
        assert RuleCode.PRICE_OUTSIDE_BAND in codes(evaluate(context))

    def test_the_sigma_from_the_thresholds_is_what_widens_the_band(
        self, db_session: Session
    ) -> None:
        supplier = _supplier(db_session)
        product = _product(db_session)
        _observations(db_session, product, ["1.0000", "2.0000", "3.0000"])
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "unit_price": Decimal("2.0000"),
                    "currency": "USD",
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                }
            ],
        )
        narrow = build_context(
            db_session,
            quote_id=quote.id,
            as_of=NOW,
            thresholds=RiskThresholds(price_band_sigma=Decimal("1.0")),
        ).lines[0]
        wide = build_context(
            db_session,
            quote_id=quote.id,
            as_of=NOW,
            thresholds=RiskThresholds(price_band_sigma=Decimal("3.0")),
        ).lines[0]
        assert narrow.price_band is not None and wide.price_band is not None
        assert wide.price_band.high > narrow.price_band.high
        assert wide.price_band.low < narrow.price_band.low

    def test_an_unmatched_line_gets_no_band_and_a_blocking_finding(
        self, db_session: Session
    ) -> None:
        supplier = _supplier(db_session)
        quote = _quote(
            db_session,
            supplier,
            lines=[{"product_text": "Serotivir", "match_tier": "none", "unit_price": Decimal("1")}],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.lines[0].price_band is None
        assert RuleCode.PRODUCT_NOT_IN_CATALOGUE in codes(evaluate(context))

    def test_the_supplier_currency_history_comes_from_earlier_quotes(
        self, db_session: Session
    ) -> None:
        supplier = _supplier(db_session)
        _quote(
            db_session,
            supplier,
            received_at=NOW - timedelta(days=10),
            lines=[{"currency": "USD", "unit_price": Decimal("1.0000")}],
        )
        quote = _quote(
            db_session,
            supplier,
            lines=[{"currency": "GBP", "unit_price": Decimal("1.0000")}],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.supplier.known_currencies == frozenset({"USD"})
        assert RuleCode.CURRENCY_UNEXPECTED in codes(evaluate(context))

    def test_a_suppliers_first_quote_has_no_currency_history(self, db_session: Session) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{"currency": "GBP"}])
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.supplier.known_currencies == frozenset()
        assert RuleCode.CURRENCY_UNEXPECTED not in codes(evaluate(context))

    def test_the_median_historical_quantity_comes_from_earlier_lines(
        self, db_session: Session
    ) -> None:
        supplier = _supplier(db_session)
        product = _product(db_session)
        for quantity in (100, 200, 300):
            _quote(
                db_session,
                supplier,
                received_at=NOW - timedelta(days=quantity),
                lines=[
                    {"quantity": quantity, "matched_product_id": product.id, "match_tier": "exact"}
                ],
            )
        quote = _quote(
            db_session,
            supplier,
            lines=[{"quantity": 20_001, "matched_product_id": product.id, "match_tier": "exact"}],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.lines[0].median_historical_quantity == 200
        assert RuleCode.QUANTITY_IMPLAUSIBLE in codes(evaluate(context))

    def test_the_quote_being_evaluated_is_not_its_own_history(self, db_session: Session) -> None:
        supplier = _supplier(db_session)
        product = _product(db_session)
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "quantity": 500,
                    "currency": "GBP",
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                },
            ],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert context.lines[0].median_historical_quantity is None
        assert context.supplier.known_currencies == frozenset()

    def test_previous_prices_are_supplied_by_the_caller(self, db_session: Session) -> None:
        # Until the merge layer lands there is no persisted "what they said last
        # round", so the contradiction rule's input is an explicit argument
        # rather than a silent default of "no previous price".
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{"unit_price": Decimal("6.0000")}])
        line_id = quote.lines[0].id
        context = build_context(
            db_session,
            quote_id=quote.id,
            as_of=NOW,
            previous_unit_prices={line_id: Decimal("5.0000")},
            previous_round_no=1,
        )
        assert context.lines[0].previous_unit_price == Decimal("5.0000")
        assert RuleCode.PRICE_REVISED_MID_THREAD in codes(evaluate(context))

    def test_an_unknown_quote_is_an_error_not_an_empty_context(self, db_session: Session) -> None:
        with pytest.raises(LookupError):
            build_context(db_session, quote_id=uuid4(), as_of=NOW)

    def test_a_naive_as_of_is_refused(self, db_session: Session) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        with pytest.raises(ValueError, match="timezone-aware"):
            build_context(db_session, quote_id=quote.id, as_of=datetime(2026, 3, 10))  # noqa: DTZ001

    def test_lines_arrive_in_line_number_order(self, db_session: Session) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}, {}, {}])
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        assert [line.line_no for line in context.lines] == [1, 2, 3]


class TestPersist:
    def test_it_writes_one_row_per_finding(self, db_session: Session, risk_table: None) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        report = evaluate(
            TestEveryFindingExplainsItself.worst_case_context(line_id=quote.lines[0].id)
        )
        persist(report, db_session, quote_id=quote.id, evaluated_at_virtual=NOW)
        db_session.flush()
        rows = list(db_session.execute(select(RiskFindingRow)).scalars())
        assert len(rows) == len(report)
        assert {row.rule_code for row in rows} == {str(code) for code in RuleCode}

    def test_the_persisted_row_carries_the_observed_and_expected_values(
        self, db_session: Session, risk_table: None
    ) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        line_id = quote.lines[0].id
        report = evaluate(
            make_context(
                make_line(line_id=line_id, shelf_life_months=6),
                supplier=make_supplier(),
            )
        )
        persist(report, db_session, quote_id=quote.id, evaluated_at_virtual=NOW)
        db_session.flush()
        row = db_session.execute(select(RiskFindingRow)).scalar_one()
        assert row.rule_code == RuleCode.SHELF_LIFE_BELOW_MIN
        assert row.severity == Severity.BLOCKING
        assert row.line_id == line_id
        assert "6" in row.observed_value
        assert "24" in row.expected_bound
        assert row.message
        assert row.created_at_virtual == NOW

    def test_a_quote_level_finding_stores_a_null_line(
        self, db_session: Session, risk_table: None
    ) -> None:
        supplier = _supplier(db_session, is_approved=False)
        quote = _quote(db_session, supplier, lines=[{}])
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        persist(evaluate(context), db_session, quote_id=quote.id, evaluated_at_virtual=NOW)
        db_session.flush()
        row = db_session.execute(select(RiskFindingRow)).scalar_one()
        assert row.rule_code == RuleCode.SUPPLIER_NOT_APPROVED
        assert row.line_id is None

    def test_an_empty_report_writes_nothing(self, db_session: Session, risk_table: None) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        assert persist(RiskReport(), db_session, quote_id=quote.id, evaluated_at_virtual=NOW) == []
        db_session.flush()
        assert db_session.execute(select(RiskFindingRow)).first() is None

    def test_a_naive_timestamp_is_refused(self, db_session: Session, risk_table: None) -> None:
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        report = evaluate(make_context(make_line(shelf_life_months=6)))
        with pytest.raises(ValueError, match="timezone-aware"):
            persist(
                report,
                db_session,
                quote_id=quote.id,
                evaluated_at_virtual=datetime(2026, 3, 10),  # noqa: DTZ001
            )

    def test_the_rule_code_vocabulary_is_enforced_by_the_database(
        self, db_session: Session, risk_table: None
    ) -> None:
        # A CHECK constraint, not just a Python enum: the review UI reads these
        # rows directly and a typo'd code would render as a rule nobody can look up.
        supplier = _supplier(db_session)
        quote = _quote(db_session, supplier, lines=[{}])
        db_session.add(
            RiskFindingRow(
                quote_id=quote.id,
                line_id=None,
                rule_code="PRICE_LOOKS_ODD",
                severity="blocking",
                observed_value="x",
                expected_bound="y",
                message="z",
                created_at_virtual=NOW,
            )
        )
        with pytest.raises(Exception, match="rule_code"):
            db_session.flush()

    def test_the_engine_and_the_row_share_one_severity_vocabulary(self) -> None:
        assert {member.value for member in Severity} == {"blocking", "advisory"}


class TestTheWholePathOnARealQuote:
    def test_a_persisted_quote_evaluates_and_its_findings_land_in_the_table(
        self, db_session: Session, risk_table: None
    ) -> None:
        supplier = _supplier(db_session, is_approved=True, approved_until=date(2026, 1, 1))
        product = _product(db_session)
        _observations(db_session, product, ["1.0000", "1.1000", "0.9000", "1.0500"])
        quote = _quote(
            db_session,
            supplier,
            lines=[
                {
                    "product_text": "amoxicillin 500 mg capsule",
                    "unit_price": Decimal("50.0000"),
                    "currency": "USD",
                    "quantity": 1_000,
                    "lead_time_days": 400,
                    "shelf_life_months": 12,
                    "matched_product_id": product.id,
                    "match_tier": "exact",
                }
            ],
        )
        context = build_context(db_session, quote_id=quote.id, as_of=NOW)
        report = evaluate(context)
        assert set(codes(report)) == {
            RuleCode.SUPPLIER_NOT_APPROVED,
            RuleCode.PRICE_OUTSIDE_BAND,
            RuleCode.SHELF_LIFE_BELOW_MIN,
            RuleCode.LEAD_TIME_EXCESSIVE,
        }
        assert report.has_blocking()
        persist(report, db_session, quote_id=quote.id, evaluated_at_virtual=NOW)
        db_session.flush()
        rows = list(db_session.execute(select(RiskFindingRow)).scalars())
        assert len(rows) == 4
        assert all(row.observed_value and row.expected_bound for row in rows)


class TestModuleLayering:
    """context.py is the only impure module; the others stay hand-testable."""

    def test_context_is_the_only_module_that_takes_a_session(self) -> None:
        assert "Session" in Path(context_module.__file__).read_text(encoding="utf-8")
        assert "Session" not in Path(rules_module.__file__).read_text(encoding="utf-8")

    def test_engine_touches_a_session_only_in_persist(self) -> None:
        tree = ast.parse(Path(engine_module.__file__).read_text(encoding="utf-8"))
        touching = {
            node.name
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef)
            and any(
                isinstance(arg.annotation, ast.Name) and arg.annotation.id == "Session"
                for arg in node.args.args
            )
        }
        assert touching == {"persist"}

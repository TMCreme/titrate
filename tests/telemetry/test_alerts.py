"""The two alerts — spec §10.3, plan.md Prompt 37.

**What these tests are really holding.** Alert 2 is the differentiating idea in
the project, and the way it fails is by being *plausible*: a detector that fires
on every correction looks like it works, catches the confidently-wrong cases
among everything else, and tells an operator nothing. So the two tests that
matter most are a pair — one high-confidence correction that must fire and one
low-confidence correction that must not — and the payload test asserts on
**keys**, because an alert that names a field and a quote id but forces the
reader to go and look up the supplier, the tier and the threshold is an alert
nobody acts on at 2am.

Alert 1 is tested at two levels. The statistics are a pure function over a
sequence of booleans, so the drift cases assert exact Decimals — a hand-built
series whose mean, sigma and deviation count can be read off the page — and one
case checks the sigma against ``statistics.stdev``, which is an independent
implementation rather than a restatement of ours. The two required directions
are then driven through the *database*, over quotations settled by
``QuoteRepository.transition`` along real spec §3.4 edges, because the thing
that would actually break in production is the series reader, not the arithmetic.

``alert`` has no migration yet — AGENT_CONTRACT §6 reserves migrations for the
wave integrator — so :func:`ensure_alert_table` creates it, once per session, on
a committed connection of its own. Both of those properties are load-bearing:
Wave 6 lost a run to a 2h20m hang caused by repeated DDL inside overlapping test
transactions (``tests/fixtures_db`` module docstring). The moment the migration
lands the call becomes a ``checkfirst`` no-op and the helper can be deleted.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Iterator, Sequence
from datetime import timedelta
from decimal import Decimal
from typing import Any, cast
from uuid import UUID, uuid4

import httpx
import pytest
import structlog
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import Engine, Table, func, select
from sqlalchemy.orm import Session

from tests.fixtures_db import VIRTUAL_EPOCH
from titrate.domain.alert_model import AlertRow, AlertSeverity, AlertType
from titrate.domain.enums import PersonaName, QuoteStatus
from titrate.domain.events_model import QuoteEvent
from titrate.domain.models import Quote, QuoteLine, Supplier
from titrate.domain.repositories import NewQuote, QuoteRepository
from titrate.domain.task_models import ReviewStatus, ReviewTask
from titrate.infra.clock import Clock, VirtualClock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.main import create_app
from titrate.presentation.routes import alerts_view
from titrate.telemetry.alerts import (
    BAND_NOT_ESTABLISHED,
    NOT_ENOUGH_QUOTES,
    WINDOW_SIZE,
    WITHIN_BAND,
    Alert,
    AlertService,
    Direction,
    QuoteOutcome,
    StructlogSink,
    WebhookSink,
    build_alert_service,
    build_sinks,
    escalation_outcomes,
    escalation_rate_drift,
    resolve_alert_settings,
)
from titrate.telemetry.events import CorrectionPayload, EventEmitter

AUTO_ACCEPT_MIN = Decimal("0.85")

#: Spec §10.3 asks Alert 2's payload to carry "everything needed to investigate
#: without querying anything else". This is that list, made executable.
REQUIRED_CONFIDENTLY_WRONG_KEYS = frozenset(
    {
        "quote_id",
        "quote_ref",
        "supplier",
        "line_no",
        "field",
        "agent_value",
        "corrected_value",
        "confidence",
        "confidence_source",
        "auto_accept_min",
        "match_tier",
        "product_text",
        "corrected_at_virtual",
        "interpretation",
    }
)

#: Spec §10.3 for Alert 1: "the window rate, the established mean, sigma, and
#: the direction", plus what it takes to check the claim.
REQUIRED_DRIFT_KEYS = frozenset(
    {
        "direction",
        "window_rate",
        "established_mean",
        "sigma",
        "sigma_used",
        "sigma_threshold",
        "deviations",
        "window_size",
        "window_escalated",
        "quotes_observed",
        "baseline_windows",
        "window_quote_ids",
        "interpretation",
    }
)


# --------------------------------------------------------------------- fixtures


def ensure_alert_table(engine: Engine) -> None:
    """Create ``alert`` if the wave's migration has not landed yet. Idempotent.

    Issued on the engine rather than inside a test transaction, so it commits
    once and no later test can block on the DDL lock (``tests/fixtures_db``
    module docstring records the 2h20m hang that rule comes from). A
    ``checkfirst`` no-op the moment the integrator's migration lands.
    """
    cast("Table", AlertRow.__table__).create(bind=engine, checkfirst=True)


@pytest.fixture(scope="session")
def alert_table(db_engine: Engine) -> None:
    ensure_alert_table(db_engine)


@pytest.fixture
def clock() -> VirtualClock:
    return VirtualClock(VIRTUAL_EPOCH)


class RecordingSink:
    """A sink that remembers what it was handed, and when.

    ``rows_at_emit`` is the point: it counts the ``alert`` rows visible *from
    inside* ``emit``, which is how the "table first, sinks second" ordering of
    :meth:`AlertService.raise_alert` is checked rather than assumed.
    """

    def __init__(self, session: Session | None = None) -> None:
        self.alerts: list[Alert] = []
        self.rows_at_emit: list[int] = []
        self._session = session

    def emit(self, alert: Alert) -> None:
        self.alerts.append(alert)
        if self._session is not None:
            self.rows_at_emit.append(
                int(self._session.execute(select(func.count(AlertRow.id))).scalar_one())
            )


@pytest.fixture
def sink() -> RecordingSink:
    return RecordingSink()


@pytest.fixture
def service(clock: VirtualClock, sink: RecordingSink) -> AlertService:
    return AlertService(clock, auto_accept_min=AUTO_ACCEPT_MIN, sinks=[sink])


@pytest.fixture
def supplier(db_session: Session) -> Supplier:
    row = Supplier(
        name="Cipla Ltd",
        email="quotes@cipla.example",
        country="IN",
        is_approved=True,
        persona=PersonaName.COOPERATIVE,
        persona_seed=17,
    )
    db_session.add(row)
    db_session.flush()
    return row


# --------------------------------------------------------------------- arrangers

RAW_TEXT = (
    "Cipla Ltd — quotation Q-2026-0184\n"
    "1. amoxicillin 500 mg capsule, pack of 100, 5,000 packs, USD 0.0410 each, CIF.\n"
)


def settle_quote(
    session: Session,
    clock: Clock,
    supplier_id: UUID,
    *,
    index: int,
    escalated: bool,
) -> UUID:
    """One quotation walked to a settled status along real spec §3.4 edges.

    Escalation is recorded the way the executor records it — a ``review_task``
    row beside an ``IN_REVIEW`` status — because that pair is what
    :func:`escalation_outcomes` reads. Writing the status alone would let a
    reader that keyed on status pass a test the real system would fail.
    """
    repository = QuoteRepository(clock)
    quote = repository.create(
        session,
        NewQuote(
            supplier_id=supplier_id,
            source_type="pdf",
            source_uri=f"fixtures/quotes/q-{index:04d}.pdf",
            raw_text=RAW_TEXT,
            received_at=VIRTUAL_EPOCH + timedelta(hours=index),
        ),
    )
    repository.transition(session, quote.id, QuoteStatus.EXTRACTED, reason="extracted")
    repository.transition(session, quote.id, QuoteStatus.ASSESSED, reason="assessed")
    if escalated:
        repository.transition(session, quote.id, QuoteStatus.IN_REVIEW, reason="escalated")
        session.add(
            ReviewTask(
                quote_id=quote.id,
                reason_code="low_confidence",
                payload={},
                status=ReviewStatus.PENDING.value,
                created_at_virtual=VIRTUAL_EPOCH + timedelta(hours=index),
            )
        )
    else:
        repository.transition(session, quote.id, QuoteStatus.ACTIONABLE, reason="actionable")
        repository.transition(session, quote.id, QuoteStatus.ACCEPTED, reason="accepted")
    session.flush()
    return quote.id


def settle_series(
    session: Session,
    clock: Clock,
    supplier_id: UUID,
    outcomes: Sequence[bool],
) -> list[UUID]:
    return [
        settle_quote(session, clock, supplier_id, index=index, escalated=escalated)
        for index, escalated in enumerate(outcomes)
    ]


def steady(rate_numerator: int, count: int) -> list[bool]:
    """``count`` outcomes with exactly ``rate_numerator`` in every five.

    Regular rather than random so that every trailing window has *identical*
    composition: the baseline this produces has a sigma of zero, which is the
    degenerate case the sigma floor exists for, and a test that used jitter
    would be testing the jitter.
    """
    return [index % 5 < rate_numerator for index in range(count)]


def quote_with_line(
    session: Session,
    clock: Clock,
    supplier_id: UUID,
    *,
    field_confidence: dict[str, Any] | None = None,
) -> tuple[Quote, QuoteLine]:
    quote = QuoteRepository(clock).create(
        session,
        NewQuote(
            supplier_id=supplier_id,
            source_type="pdf",
            source_uri="fixtures/quotes/q-0184.pdf",
            raw_text=RAW_TEXT,
        ),
    )
    line = QuoteLine(
        quote_id=quote.id,
        line_no=1,
        product_text="amoxicillin 500 mg capsule",
        inn="amoxicillin",
        unit_price=Decimal("0.0410"),
        currency="USD",
        match_tier="exact",
        confidence=Decimal("0.930"),
        field_confidence=field_confidence,
    )
    session.add(line)
    session.flush()
    return quote, line


def write_correction(
    session: Session,
    clock: Clock,
    quote_id: UUID,
    *,
    confidence: Decimal | None,
    field: str = "unit_price",
    line_no: int | None = 1,
    from_value: str | None = "0.0410",
    to_value: str | None = "0.4100",
) -> QuoteEvent:
    """A ``CORRECTION`` event through seam I8's emitter, not a hand-built row.

    Nothing in ``src/`` writes one yet (the review UI owns that call site), so
    the emitter is the only honest stand-in: it validates the payload against
    :class:`CorrectionPayload`, which is the shape the real writer will produce.
    """
    return EventEmitter(clock).correction(
        session,
        quote_id=quote_id,
        payload=CorrectionPayload(
            line_no=line_no,
            field=field,
            from_value=from_value,
            to_value=to_value,
            confidence_at_extraction=confidence,
            reviewer="ops@axmed.example",
        ),
        round_no=1,
    )


# =============================================================================
# Alert 1 — the statistics, pure
# =============================================================================


class TestTheBandIsNotEstablishedTooEarly:
    """Spec §10.3 establishes the band "once at least 20 quotes exist"."""

    @pytest.mark.parametrize("count", [0, 1, 19])
    def test_nothing_fires_before_twenty_quotes_exist(self, count: int) -> None:
        reading = escalation_rate_drift([True] * count)
        assert reading.window_rate is None
        assert reading.direction is None
        assert reading.withheld == NOT_ENOUGH_QUOTES

    def test_exactly_twenty_quotes_gives_a_window_but_no_band(self) -> None:
        # A rate exists — twenty quotations is a window — but there is no
        # history to compare it against, and comparing a window with itself is
        # how a monitor invents a drift on its first day.
        reading = escalation_rate_drift([True] * WINDOW_SIZE)
        assert reading.window_rate == Decimal(1)
        assert reading.baseline_windows == 0
        assert reading.direction is None
        assert reading.withheld == BAND_NOT_ESTABLISHED

    def test_the_baseline_excludes_every_window_overlapping_the_one_under_test(self) -> None:
        # 40 outcomes is two windows' worth, and still not enough: the only
        # earlier windows all share quotations with the trailing one. The first
        # band arrives at 2 x window + 1.
        assert escalation_rate_drift([True] * 40).withheld == BAND_NOT_ESTABLISHED
        assert escalation_rate_drift([True] * 41).baseline_windows == 2

    def test_a_short_window_is_rejected_rather_than_dividing_by_zero(self) -> None:
        with pytest.raises(ValueError, match="window_size"):
            escalation_rate_drift([True], window_size=0)


class TestTheDriftMaths:
    """Exact arithmetic on a series small enough to check by hand."""

    # window_size 4 over twelve outcomes: five baseline windows, all of them
    # ending before the trailing window starts, and every one of them containing
    # exactly one escalation. mean 0.25, sigma 0, floor 1/4.
    HAND_BUILT = [True, False, False, False, True, False, False, False]

    def test_the_mean_sigma_and_deviation_count_are_what_the_series_says(self) -> None:
        reading = escalation_rate_drift([*self.HAND_BUILT, True, True, True, True], window_size=4)
        assert reading.baseline_windows == 5
        assert reading.mean == Decimal("0.25")
        assert reading.sigma == Decimal(0)
        assert reading.sigma_floor == Decimal("0.25")
        assert reading.sigma_used == Decimal("0.25")
        assert reading.window_rate == Decimal(1)
        assert reading.deviations == Decimal(3)
        assert reading.direction is Direction.RISING

    def test_a_zero_sigma_band_cannot_be_tripped_by_one_quotation(self) -> None:
        """The floor, which is the whole reason it exists.

        Every baseline window agreed exactly, so the observed sigma is zero and
        *any* movement is infinitely many sigmas. Floored at one quotation's
        worth of rate, a single quotation moving is exactly 1σ and two is
        exactly 2σ — and the test is "more than", so neither fires.
        """
        one_more = escalation_rate_drift(
            [*self.HAND_BUILT, True, True, False, False], window_size=4
        )
        assert one_more.deviations == Decimal(1)
        assert one_more.direction is None

        two_more = escalation_rate_drift([*self.HAND_BUILT, True, True, True, False], window_size=4)
        assert two_more.deviations == Decimal(2)
        assert two_more.direction is None
        assert two_more.withheld == WITHIN_BAND

    def test_the_sigma_matches_an_independent_implementation(self) -> None:
        """Checked against ``statistics.stdev`` rather than against our own arithmetic.

        The series alternates blocks of escalated and settled quotations, so the
        baseline windows genuinely vary and the floor does not bind.
        """
        outcomes = ([True] * 20 + [False] * 20) * 3
        reading = escalation_rate_drift(outcomes)
        assert reading.sigma is not None
        rates = [
            statistics.mean(1.0 if flag else 0.0 for flag in outcomes[start : start + WINDOW_SIZE])
            for start in range(0, len(outcomes) - 2 * WINDOW_SIZE + 1)
        ]
        assert float(reading.sigma) == pytest.approx(statistics.stdev(rates), rel=1e-9)
        assert reading.sigma > reading.sigma_floor

    def test_a_steady_rate_fires_nothing(self) -> None:
        reading = escalation_rate_drift(steady(1, 60))
        assert reading.window_rate == Decimal("0.2")
        assert reading.mean == Decimal("0.2")
        assert reading.direction is None
        assert reading.withheld == WITHIN_BAND

    def test_an_upward_drift_is_labelled_rising(self) -> None:
        reading = escalation_rate_drift([*steady(1, 40), *([True] * 18 + [False] * 2)])
        assert reading.direction is Direction.RISING
        assert reading.deviations is not None and reading.deviations > 2

    def test_a_downward_drift_is_labelled_falling(self) -> None:
        reading = escalation_rate_drift([*steady(4, 40), *([True] + [False] * 19)])
        assert reading.direction is Direction.FALLING
        assert reading.deviations is not None and reading.deviations < -2

    def test_the_two_directions_are_never_the_same_label(self) -> None:
        rising = escalation_rate_drift([*steady(1, 40), *([True] * 18 + [False] * 2)])
        falling = escalation_rate_drift([*steady(4, 40), *([True] + [False] * 19)])
        assert rising.direction is not falling.direction


# =============================================================================
# Alert 1 — through the database
# =============================================================================


@pytest.mark.usefixtures("alert_table")
class TestEscalationRateDriftAgainstTheDatabase:
    """The required cases, driven through quotations the domain actually settled."""

    def test_an_upward_drift_fires_a_rising_alert(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        sink: RecordingSink,
        supplier: Supplier,
    ) -> None:
        settle_series(
            db_session, clock, supplier.id, [*steady(1, 40), *([True] * 18 + [False] * 2)]
        )

        alert = service.check_escalation_rate(db_session)

        assert alert is not None
        assert alert.alert_type is AlertType.ESCALATION_RATE_RISING
        assert alert.severity is AlertSeverity.WARNING
        assert alert.payload["direction"] == Direction.RISING.value
        assert Decimal(str(alert.payload["window_rate"])) == Decimal("0.9")
        assert Decimal(str(alert.payload["established_mean"])) == Decimal("0.2")
        assert sink.alerts == [alert]

        rows = db_session.execute(select(AlertRow)).scalars().all()
        assert [row.alert_type for row in rows] == [AlertType.ESCALATION_RATE_RISING.value]

    def test_a_downward_drift_fires_a_falling_alert_and_it_is_the_louder_one(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        """The direction a naive implementation misses.

        The severity assertion is not decoration: spec §10.3 calls the falling
        case the more dangerous one, so it outranks the rising case. If both
        directions ever land on the same severity, the alert has stopped making
        the distinction the spec exists to draw.
        """
        settle_series(db_session, clock, supplier.id, [*steady(4, 40), *([True] + [False] * 19)])

        alert = service.check_escalation_rate(db_session)

        assert alert is not None
        assert alert.alert_type is AlertType.ESCALATION_RATE_FALLING
        assert alert.severity is AlertSeverity.CRITICAL
        assert alert.payload["direction"] == Direction.FALLING.value
        assert Decimal(str(alert.payload["window_rate"])) == Decimal("0.05")
        assert "inappropriately confident" in alert.payload["interpretation"]

    def test_nothing_fires_before_twenty_quotes_exist(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        settle_series(db_session, clock, supplier.id, [True] * 19)

        assert service.check_escalation_rate(db_session) is None
        assert db_session.execute(select(func.count(AlertRow.id))).scalar_one() == 0

    def test_the_drift_payload_names_the_quotations_that_moved_the_rate(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        ids = settle_series(
            db_session, clock, supplier.id, [*steady(1, 40), *([True] * 18 + [False] * 2)]
        )

        alert = service.check_escalation_rate(db_session)

        assert alert is not None
        missing = REQUIRED_DRIFT_KEYS - set(alert.payload)
        assert missing == set(), (
            f"the drift payload cannot be read without a follow-up query: {missing}"
        )
        # The window is the trailing twenty quotations, named — "the rate fell"
        # is not actionable, "the rate fell over these twenty" is.
        assert alert.payload["window_quote_ids"] == [str(quote_id) for quote_id in ids[-20:]]
        assert alert.payload["window_size"] == WINDOW_SIZE
        assert alert.payload["quotes_observed"] == 60
        assert alert.payload["window_escalated"] == 18


@pytest.mark.usefixtures("alert_table")
class TestTheEscalationSeries:
    """What :func:`escalation_outcomes` counts, and what it refuses to count."""

    def test_unsettled_quotations_are_not_in_the_series(
        self, db_session: Session, clock: VirtualClock, supplier: Supplier
    ) -> None:
        """A quotation still in flight is neither escalated nor not-escalated.

        Counting it as "not escalated" would drag the trailing rate down on
        every burst of intake, and Alert 1 would report ``FALLING`` — the
        dangerous label — because business was good.
        """
        settle_quote(db_session, clock, supplier.id, index=0, escalated=True)
        in_flight = QuoteRepository(clock).create(
            db_session,
            NewQuote(
                supplier_id=supplier.id,
                source_type="pdf",
                source_uri="fixtures/quotes/in-flight.pdf",
                raw_text=RAW_TEXT,
            ),
        )
        QuoteRepository(clock).transition(
            db_session, in_flight.id, QuoteStatus.EXTRACTED, reason="extracted"
        )

        series = escalation_outcomes(db_session)

        assert [outcome.escalated for outcome in series] == [True]
        assert in_flight.id not in {outcome.quote_id for outcome in series}

    def test_a_quotation_escalated_and_then_accepted_still_counts_as_escalated(
        self, db_session: Session, clock: VirtualClock, supplier: Supplier
    ) -> None:
        """Read from the review task, not from the current status.

        Spec §3.4 draws ``IN_REVIEW → ACCEPTED``: a reviewer can agree with the
        agent. The quotation ends at ``ACCEPTED`` and a human was still asked,
        so a series keyed on status would understate the very rate this alert
        watches.
        """
        quote_id = settle_quote(db_session, clock, supplier.id, index=0, escalated=True)
        QuoteRepository(clock).transition(
            db_session, quote_id, QuoteStatus.ACCEPTED, reason="reviewer accepted"
        )

        series = escalation_outcomes(db_session)

        assert [(outcome.status, outcome.escalated) for outcome in series] == [
            (QuoteStatus.ACCEPTED.value, True)
        ]

    def test_the_series_is_in_intake_order_on_the_virtual_clock(
        self, db_session: Session, clock: VirtualClock, supplier: Supplier
    ) -> None:
        settle_series(db_session, clock, supplier.id, [True, False, True])
        series = escalation_outcomes(db_session)
        assert [outcome.received_at_virtual for outcome in series] == sorted(
            outcome.received_at_virtual for outcome in series
        )


# =============================================================================
# Alert 2 — confidently wrong
# =============================================================================


@pytest.mark.usefixtures("alert_table")
class TestConfidentlyWrong:
    """The differentiating alert. Spec §10.3."""

    def test_a_high_confidence_correction_fires_immediately(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        sink: RecordingSink,
        supplier: Supplier,
    ) -> None:
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=Decimal("0.940"))

        alert = service.check_correction(db_session, event)

        assert alert is not None
        assert alert.alert_type is AlertType.CONFIDENTLY_WRONG
        assert alert.severity is AlertSeverity.CRITICAL
        assert sink.alerts == [alert]
        rows = db_session.execute(select(AlertRow)).scalars().all()
        assert len(rows) == 1
        assert rows[0].alert_type == AlertType.CONFIDENTLY_WRONG.value

    def test_a_low_confidence_correction_fires_nothing(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        sink: RecordingSink,
        supplier: Supplier,
    ) -> None:
        """The case that makes the alert mean something.

        A reviewer correcting a value the agent already flagged as uncertain is
        the system working exactly as designed. An alert that fired here would
        fire on every correction, and an alert that fires on everything is an
        alert nobody reads — which is the failure mode spec §10.3 is written
        against.
        """
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=Decimal("0.400"))

        assert service.check_correction(db_session, event) is None
        assert sink.alerts == []
        assert db_session.execute(select(func.count(AlertRow.id))).scalar_one() == 0

    def test_the_threshold_is_inclusive(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        # Spec §10.3: "any field scored >= 0.85". A value scored at exactly the
        # threshold was auto-accepted, so it is exactly the case that went
        # unreviewed.
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=AUTO_ACCEPT_MIN)

        assert service.check_correction(db_session, event) is not None

    def test_the_payload_answers_the_investigation_without_another_query(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        """Asserted on keys, not on existence. Spec §10.3's own requirement."""
        quote, line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=Decimal("0.940"))

        alert = service.check_correction(db_session, event)

        assert alert is not None
        missing = REQUIRED_CONFIDENTLY_WRONG_KEYS - set(alert.payload)
        assert missing == set(), f"the payload forces a follow-up query for: {missing}"
        # And every one of them says something. A key present and null is a
        # follow-up query wearing a key's clothes.
        blank = {key for key in REQUIRED_CONFIDENTLY_WRONG_KEYS if alert.payload[key] is None}
        assert blank == set()

        assert alert.payload["quote_id"] == str(quote.id)
        assert alert.payload["line_id"] == str(line.id)
        assert alert.payload["line_no"] == 1
        assert alert.payload["field"] == "unit_price"
        assert alert.payload["agent_value"] == "0.0410"
        assert alert.payload["corrected_value"] == "0.4100"
        assert Decimal(str(alert.payload["confidence"])) == Decimal("0.940")
        assert Decimal(str(alert.payload["auto_accept_min"])) == AUTO_ACCEPT_MIN
        assert alert.payload["match_tier"] == "exact"
        assert alert.payload["supplier"] == "Cipla Ltd"
        assert alert.payload["quote_ref"] == "q-0184.pdf"
        assert alert.payload["product_text"] == "amoxicillin 500 mg capsule"
        assert alert.payload["confidence_source"] == "event"
        assert alert.payload["reviewer"] == "ops@axmed.example"

    def test_the_confidence_falls_back_to_the_line_when_the_event_omits_it(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        """A weaker source, used — and labelled as the weaker source."""
        quote, _line = quote_with_line(
            db_session, clock, supplier.id, field_confidence={"unit_price": "0.910"}
        )
        event = write_correction(db_session, clock, quote.id, confidence=None)

        alert = service.check_correction(db_session, event)

        assert alert is not None
        assert alert.payload["confidence_source"] == "quote_line"
        assert Decimal(str(alert.payload["confidence"])) == Decimal("0.910")

    def test_a_correction_with_no_recorded_confidence_anywhere_fires_nothing(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        # Neither an alert nor a silent pass: the log line is the record that a
        # correction could not be counted in either direction.
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=None)

        with structlog.testing.capture_logs() as logs:
            assert service.check_correction(db_session, event) is None

        assert [entry["event"] for entry in logs] == ["correction_confidence_unknown"]

    def test_one_correction_raises_one_alert_however_often_it_is_checked(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        event = write_correction(db_session, clock, quote.id, confidence=Decimal("0.940"))

        assert service.check_correction(db_session, event) is not None
        assert service.check_correction(db_session, event) is None
        assert db_session.execute(select(func.count(AlertRow.id))).scalar_one() == 1

    def test_the_detector_refuses_an_event_that_is_not_a_correction(
        self, db_session: Session, clock: VirtualClock, service: AlertService, supplier: Supplier
    ) -> None:
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        QuoteRepository(clock).transition(
            db_session, quote.id, QuoteStatus.EXTRACTED, reason="extracted"
        )
        event = (
            db_session.execute(select(QuoteEvent).where(QuoteEvent.quote_id == quote.id))
            .scalars()
            .first()
        )
        assert event is not None and event.event_type == "STATE_CHANGE"

        with pytest.raises(ValueError, match="CORRECTION"):
            service.check_correction(db_session, event)

    def test_a_backlog_scan_raises_each_incident_once(
        self,
        db_session: Session,
        clock: VirtualClock,
        service: AlertService,
        supplier: Supplier,
    ) -> None:
        quote, _line = quote_with_line(db_session, clock, supplier.id)
        write_correction(db_session, clock, quote.id, confidence=Decimal("0.940"))
        write_correction(db_session, clock, quote.id, confidence=Decimal("0.300"), field="currency")
        write_correction(
            db_session, clock, quote.id, confidence=Decimal("0.880"), field="pack_size"
        )

        first = service.scan_corrections(db_session)
        second = service.scan_corrections(db_session)

        assert [alert.payload["field"] for alert in first] == ["unit_price", "pack_size"]
        assert second == ()
        assert db_session.execute(select(func.count(AlertRow.id))).scalar_one() == 2


# =============================================================================
# writing, sinks and configuration
# =============================================================================


@pytest.mark.usefixtures("alert_table")
class TestRaisingAndAcknowledging:
    def test_the_row_is_durable_before_any_sink_is_called(
        self, db_session: Session, clock: VirtualClock
    ) -> None:
        """Table first, sinks second — the ordering :meth:`raise_alert` promises.

        A sink that ran first and then failed would leave a notification with no
        record behind it; this way a failing sink loses a notification and never
        a fact.
        """
        watcher = RecordingSink(db_session)
        service = AlertService(clock, auto_accept_min=AUTO_ACCEPT_MIN, sinks=[watcher])
        alert = Alert(
            alert_type=AlertType.CONFIDENTLY_WRONG,
            severity=AlertSeverity.CRITICAL,
            payload={"field": "unit_price"},
            created_at_virtual=clock.now(),
        )

        row = service.raise_alert(db_session, alert)

        assert watcher.rows_at_emit == [1]
        assert row.created_at_virtual == VIRTUAL_EPOCH
        assert row.created_at_real is not None
        assert row.acknowledged_at is None

    def test_acknowledging_twice_keeps_the_first_time(
        self, db_session: Session, clock: VirtualClock, service: AlertService
    ) -> None:
        row = service.raise_alert(
            db_session,
            Alert(
                alert_type=AlertType.ESCALATION_RATE_FALLING,
                severity=AlertSeverity.CRITICAL,
                payload={"direction": "falling"},
                created_at_virtual=clock.now(),
            ),
        )

        service.acknowledge(db_session, row.id)
        first = row.acknowledged_at
        clock.advance(timedelta(hours=4))
        service.acknowledge(db_session, row.id)

        assert first == VIRTUAL_EPOCH
        assert row.acknowledged_at == first

    def test_acknowledging_an_unknown_alert_is_none_not_an_exception(
        self, db_session: Session, service: AlertService
    ) -> None:
        assert service.acknowledge(db_session, uuid4()) is None


class TestSinks:
    def test_only_structlog_is_wired_by_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("ALERTS__WEBHOOK_URL", raising=False)
        sinks = build_sinks()
        assert [type(sink).__name__ for sink in sinks] == ["StructlogSink"]
        assert resolve_alert_settings().webhook_url is None

    def test_the_structlog_sink_flattens_the_payload_at_the_right_level(self) -> None:
        alert = Alert(
            alert_type=AlertType.CONFIDENTLY_WRONG,
            severity=AlertSeverity.CRITICAL,
            payload={"field": "unit_price", "confidence": "0.940"},
            created_at_virtual=VIRTUAL_EPOCH,
        )

        with structlog.testing.capture_logs() as logs:
            StructlogSink().emit(alert)

        assert len(logs) == 1
        entry = logs[0]
        assert entry["event"] == "alert"
        assert entry["log_level"] == "critical"
        assert entry["alert_type"] == AlertType.CONFIDENTLY_WRONG.value
        # Flattened, not nested: a field nobody can filter on is the reason to
        # use structured logging at all.
        assert entry["field"] == "unit_price"
        assert entry["confidence"] == "0.940"

    def test_a_configured_webhook_receives_the_alert(self, monkeypatch: pytest.MonkeyPatch) -> None:
        received: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            received.append(json.loads(request.content))
            return httpx.Response(200)

        monkeypatch.setenv("ALERTS__WEBHOOK_URL", "https://hooks.example/titrate")
        client = httpx.Client(transport=httpx.MockTransport(handler))
        sinks = build_sinks(webhook_client=client)

        assert [type(sink).__name__ for sink in sinks] == ["StructlogSink", "WebhookSink"]
        for sink in sinks:
            sink.emit(
                Alert(
                    alert_type=AlertType.ESCALATION_RATE_FALLING,
                    severity=AlertSeverity.CRITICAL,
                    payload={"direction": "falling"},
                    created_at_virtual=VIRTUAL_EPOCH,
                )
            )

        assert received == [
            {
                "alert_type": "ESCALATION_RATE_FALLING",
                "severity": "CRITICAL",
                "created_at_virtual": VIRTUAL_EPOCH.isoformat(),
                "payload": {"direction": "falling"},
            }
        ]

    def test_a_failing_webhook_never_reaches_the_caller(self) -> None:
        """The sink swallows, and says so in the log.

        This sink runs inside the transaction that noticed the problem. A
        webhook raising would mean a reviewer's correction fails to save because
        somebody else's endpoint is down.
        """

        def handler(_request: httpx.Request) -> httpx.Response:
            return httpx.Response(503)

        sink = WebhookSink(
            "https://hooks.example/titrate",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

        with structlog.testing.capture_logs() as logs:
            sink.emit(
                Alert(
                    alert_type=AlertType.CONFIDENTLY_WRONG,
                    severity=AlertSeverity.CRITICAL,
                    payload={},
                    created_at_virtual=VIRTUAL_EPOCH,
                )
            )

        assert [entry["event"] for entry in logs] == ["alert_webhook_failed"]

    def test_a_webhook_that_cannot_be_reached_at_all_is_also_swallowed(self) -> None:
        def handler(_request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("no route to host")

        sink = WebhookSink(
            "https://hooks.example/titrate",
            client=httpx.Client(transport=httpx.MockTransport(handler)),
        )

        with structlog.testing.capture_logs() as logs:
            sink.emit(
                Alert(
                    alert_type=AlertType.CONFIDENTLY_WRONG,
                    severity=AlertSeverity.CRITICAL,
                    payload={},
                    created_at_virtual=VIRTUAL_EPOCH,
                )
            )

        assert [entry["event"] for entry in logs] == ["alert_webhook_failed"]

    def test_the_service_reads_its_threshold_from_configuration(
        self, settings: Settings, clock: VirtualClock, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Never a constant of its own: auto_accept_min decides whether a value
        # is reviewed at all, and a second definition of it here would let the
        # two drift apart silently.
        monkeypatch.delenv("ALERTS__WEBHOOK_URL", raising=False)
        service = build_alert_service(settings, clock)
        assert service.auto_accept_min == settings.confidence.auto_accept_min
        assert [type(sink).__name__ for sink in service.sinks] == ["StructlogSink"]


# =============================================================================
# GET /alerts
# =============================================================================


@pytest.fixture
def app(db_session: Session, settings: Settings, clock: VirtualClock) -> Iterator[FastAPI]:
    application = create_app(settings=settings)
    application.include_router(alerts_view.router)
    application.dependency_overrides[get_session] = lambda: db_session
    application.dependency_overrides[get_clock] = lambda: clock
    application.dependency_overrides[get_settings] = lambda: settings
    yield application
    application.dependency_overrides.clear()


@pytest.fixture
def client(app: FastAPI) -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


def raise_two(session: Session, service: AlertService, clock: VirtualClock) -> list[AlertRow]:
    return [
        service.raise_alert(
            session,
            Alert(
                alert_type=AlertType.CONFIDENTLY_WRONG,
                severity=AlertSeverity.CRITICAL,
                payload={
                    "quote_ref": "q-0184.pdf",
                    "line_no": 1,
                    "field": "unit_price",
                    "agent_value": "0.0410",
                    "corrected_value": "0.4100",
                    "confidence": "0.940",
                    "match_tier": "exact",
                },
                created_at_virtual=clock.now(),
            ),
        ),
        service.raise_alert(
            session,
            Alert(
                alert_type=AlertType.ESCALATION_RATE_FALLING,
                severity=AlertSeverity.CRITICAL,
                payload={
                    "direction": "falling",
                    "window_rate": "0.05",
                    "established_mean": "0.8",
                    "sigma_used": "0.05",
                    "deviations": "-15",
                    "quotes_observed": 60,
                },
                created_at_virtual=clock.now() + timedelta(hours=1),
            ),
        ),
    ]


@pytest.mark.usefixtures("alert_table")
class TestTheAlertsPage:
    def test_the_queue_lists_both_alerts_with_their_payloads(
        self,
        client: TestClient,
        db_session: Session,
        service: AlertService,
        clock: VirtualClock,
    ) -> None:
        raise_two(db_session, service, clock)

        response = client.get("/alerts")

        assert response.status_code == 200
        body = response.text
        assert "CONFIDENTLY_WRONG" in body
        assert "ESCALATION_RATE_FALLING" in body
        # The summary, so the queue is readable without opening anything...
        assert "unit_price" in body
        # ...and the whole payload, so the investigation needs no other page.
        assert "0.4100" in body
        assert "acknowledge" in body

    def test_the_default_view_is_the_unacknowledged_ones(
        self,
        client: TestClient,
        db_session: Session,
        service: AlertService,
        clock: VirtualClock,
    ) -> None:
        first, _second = raise_two(db_session, service, clock)
        service.acknowledge(db_session, first.id)

        default = client.get("/alerts").text
        everything = client.get("/alerts?state=all").text

        assert "CONFIDENTLY_WRONG" not in default
        assert "ESCALATION_RATE_FALLING" in default
        assert "CONFIDENTLY_WRONG" in everything

    def test_acknowledging_stamps_the_row_and_returns_to_the_queue(
        self,
        client: TestClient,
        db_session: Session,
        service: AlertService,
        clock: VirtualClock,
    ) -> None:
        first, _second = raise_two(db_session, service, clock)

        response = client.post(f"/alerts/{first.id}/acknowledge?state=all")

        assert response.status_code == 200
        assert response.url.path == "/alerts"
        db_session.expire_all()
        stored = db_session.get(AlertRow, first.id)
        assert stored is not None
        assert stored.acknowledged_at == VIRTUAL_EPOCH

    def test_acknowledging_an_unknown_alert_is_a_404_not_a_500(self, client: TestClient) -> None:
        assert client.post(f"/alerts/{uuid4()}/acknowledge").status_code == 404

    def test_the_type_filter_never_hides_its_own_way_back(
        self,
        client: TestClient,
        db_session: Session,
        service: AlertService,
        clock: VirtualClock,
    ) -> None:
        raise_two(db_session, service, clock)

        filtered = client.get("/alerts?alert_type=CONFIDENTLY_WRONG").text

        # One row, but both type links: a filter that dropped the links for the
        # types it excludes would be a one-way door.
        assert filtered.count("<tbody>") == 1
        assert "alert_type=ESCALATION_RATE_FALLING" in filtered
        assert "0.4100" in filtered

    def test_an_empty_queue_says_so(self, client: TestClient) -> None:
        response = client.get("/alerts")
        assert response.status_code == 200
        assert "No unacknowledged alerts" in response.text

    def test_the_page_explains_what_the_falling_direction_means(self, client: TestClient) -> None:
        """Spec §10.3's reasoning, on the page the operator opens at 2am."""
        body = client.get("/alerts").text
        assert "inappropriately confident" in body
        assert "auto_accept_min" in body


def test_the_alert_table_carries_exactly_the_columns_the_spec_names(
    db_session: Session, alert_table: None
) -> None:
    """Spec §10.3 enumerates the schema. This is that sentence, executable."""
    columns = {column.name for column in AlertRow.__table__.columns}
    assert columns == {
        "id",
        "alert_type",
        "severity",
        "payload",
        "created_at_real",
        "created_at_virtual",
        "acknowledged_at",
    }


def test_the_alert_type_check_constraint_rejects_an_invented_type(
    db_session: Session, alert_table: None, clock: VirtualClock
) -> None:
    from sqlalchemy.exc import IntegrityError

    db_session.add(
        AlertRow(
            alert_type="NOT_AN_ALERT",
            severity=AlertSeverity.INFO.value,
            payload={},
            created_at_virtual=clock.now(),
        )
    )
    with pytest.raises(IntegrityError):
        db_session.flush()


def test_a_quote_outcome_is_a_plain_value() -> None:
    """The series is decoupled from the ORM, which is what makes the maths testable."""
    outcome = QuoteOutcome(
        quote_id=uuid4(),
        status=QuoteStatus.IN_REVIEW.value,
        escalated=True,
        received_at_virtual=VIRTUAL_EPOCH,
    )
    assert outcome.escalated is True

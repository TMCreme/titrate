"""The two alerts — spec §10.3, plan.md Prompt 37.

**Alert 2 is the differentiating idea in this project, and the reason is worth
stating before any code.** Crashes are easy. They are loud, they are obvious,
and somebody fixes them within the hour. The failure that costs money in a
marketplace is a system that is *confidently wrong* — a price extracted with a
confidence of 0.94 that is off by a factor of ten, auto-accepted because it
cleared ``auto_accept_min``, and therefore never reviewed by anybody. Nothing
crashes. No queue backs up. Uptime is 100%. Instrumenting for silent wrongness
rather than for uptime is the design position this whole module exists to
express, and :class:`~titrate.domain.alert_model.AlertType.CONFIDENTLY_WRONG` is
that position made mechanical: every time a reviewer overrides a value the agent
was confident about, an alert fires, per occurrence, immediately.

Alert 1 says the same thing one level up. An escalation rate that *climbs* is
ordinary degradation and it announces itself — the review queue grows and a
person notices. An escalation rate that *falls* is the same silent failure as
Alert 2 in aggregate: the agent may have become inappropriately confident, and
the quotations it has stopped escalating are the ones nobody is looking at. A
naive implementation of "alert on escalation rate drift" fires on the rising
edge only and misses the dangerous half entirely, which is why both directions
are separate :class:`AlertType` members with different severities rather than a
sign in a payload.

Three structural decisions.

**The drift maths is a pure function over a sequence of booleans.**
:func:`escalation_rate_drift` takes ``Sequence[bool]`` and returns a
:class:`DriftReading`; nothing in it knows what a quote is. That is what lets an
injected drift be tested against a hand-computed sigma with no database at all,
and it keeps the one piece of statistics in this project somewhere it can be
read in full.

**The band is established from windows that do not overlap the window under
test.** Windows step by one quotation, so consecutive windows share 19 of their
20 members; a baseline that included the window it is judging would be partly
comparing the drift against itself, and by the time a genuine drift had filled
the trailing baseline it would have raised the band with it and stopped firing.
Excluding them costs data — the first alert is possible only at ``2 × window +
1`` settled quotations — and buys an answer to "departs *what* band" that does
not move as the thing it is measuring moves.

**A sink that fails never fails the caller.** Alerts are raised inside the
transaction that noticed the problem — a correction, a settled quotation — and a
webhook timing out must not roll that work back. The table write happens first
and is flushed; the sinks fan out afterwards and swallow their own failures into
the log.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from enum import StrEnum
from typing import Any, Protocol
from uuid import UUID

import httpx
import structlog
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import or_, select
from sqlalchemy.orm import Session

from titrate.domain.alert_model import AlertRow, AlertSeverity, AlertType
from titrate.domain.enums import QuoteStatus
from titrate.domain.events_model import QuoteEvent, QuoteEventType
from titrate.domain.models import Quote, QuoteLine, Supplier
from titrate.domain.task_models import ReviewTask
from titrate.infra.clock import Clock
from titrate.infra.config import Settings
from titrate.telemetry.events import CorrectionPayload

__all__ = [
    "BAND_NOT_ESTABLISHED",
    "CONFIDENTLY_WRONG_INTERPRETATION",
    "FALLING_INTERPRETATION",
    "MIN_BASELINE_WINDOWS",
    "NOT_ENOUGH_QUOTES",
    "RISING_INTERPRETATION",
    "SETTLED_STATUSES",
    "SIGMA_THRESHOLD",
    "WINDOW_SIZE",
    "WITHIN_BAND",
    "Alert",
    "AlertService",
    "AlertSettings",
    "AlertSink",
    "ConfidentlyWrongPayload",
    "Direction",
    "DriftReading",
    "EscalationDriftPayload",
    "QuoteOutcome",
    "StructlogSink",
    "WebhookSink",
    "alert_types_of",
    "build_alert_service",
    "build_sinks",
    "escalation_outcomes",
    "escalation_rate_drift",
    "resolve_alert_settings",
    "summarise",
]

_LOGGER = structlog.get_logger("titrate.alerts")

#: Spec §10.3's trailing window: twenty quotations.
WINDOW_SIZE = 20

#: Spec §10.3's band: more than two standard deviations from the mean.
SIGMA_THRESHOLD = Decimal("2")

#: How many baseline windows the band needs before it is a band at all. Two is
#: the minimum at which a sample standard deviation is defined; the floor below
#: is what stops two windows that happen to agree from making every subsequent
#: quotation a 2σ event.
MIN_BASELINE_WINDOWS = 2

#: The statuses at which a quotation has been *decided* — accepted, rejected,
#: abandoned, or handed to a human. Quotations still in flight are excluded from
#: the series entirely, and that exclusion is load-bearing rather than tidy: an
#: in-flight quotation counted as "not escalated" would pull the trailing rate
#: down every time intake sped up, and Alert 1 would fire ``FALLING`` — the
#: dangerous label — on a burst of new business.
SETTLED_STATUSES: frozenset[QuoteStatus] = frozenset(
    {
        QuoteStatus.IN_REVIEW,
        QuoteStatus.ACCEPTED,
        QuoteStatus.REJECTED,
        QuoteStatus.ABANDONED,
    }
)

NOT_ENOUGH_QUOTES = "fewer settled quotations than the window needs"
BAND_NOT_ESTABLISHED = "not enough history to establish a band the window does not overlap"
WITHIN_BAND = "the window lies inside the established band"

RISING_INTERPRETATION = (
    "the escalation rate is climbing: the agent is handing more quotations to people than "
    "its established band accounts for. Ordinary degradation — extraction, matching or the "
    "risk rules may have moved under it."
)
FALLING_INTERPRETATION = (
    "the escalation rate is falling: the agent has stopped handing quotations to people at "
    "the rate it established. This is the more dangerous direction — an agent that has "
    "become inappropriately confident escalates LESS, and the quotations it is now settling "
    "on its own are the ones nobody is looking at."
)
CONFIDENTLY_WRONG_INTERPRETATION = (
    "the agent was confident and wrong: this field scored at or above auto_accept_min and a "
    "reviewer still had to correct it. A wrong value nobody was prompted to check is the "
    "failure this project instruments for."
)

_DEFAULT_WEBHOOK_TIMEOUT_SECONDS = 5.0


class Direction(StrEnum):
    """Which way the escalation rate moved. Labelled differently on purpose."""

    RISING = "rising"
    FALLING = "falling"


_TYPE_FOR_DIRECTION: Mapping[Direction, AlertType] = {
    Direction.RISING: AlertType.ESCALATION_RATE_RISING,
    Direction.FALLING: AlertType.ESCALATION_RATE_FALLING,
}

# Severity ranks by how likely the failure is to go unnoticed, not by how loud it
# is. See AlertSeverity's docstring.
_SEVERITY_FOR_DIRECTION: Mapping[Direction, AlertSeverity] = {
    Direction.RISING: AlertSeverity.WARNING,
    Direction.FALLING: AlertSeverity.CRITICAL,
}

_INTERPRETATION_FOR_DIRECTION: Mapping[Direction, str] = {
    Direction.RISING: RISING_INTERPRETATION,
    Direction.FALLING: FALLING_INTERPRETATION,
}


# ---------------------------------------------------------------------------
# Alert 1 — the maths, pure
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class DriftReading:
    """What the trailing window says, whether or not it fires.

    A reading is produced on every check, including the checks that fire
    nothing, and :attr:`withheld` names the reason. Returning ``None`` for "no
    alert" would collapse three different situations — too few quotations, no
    established band, and a window comfortably inside the band — into one, and
    the first two are states the operator should be able to see on the way to
    the third.
    """

    quotes_observed: int
    window_size: int
    #: ``None`` until ``window_size`` settled quotations exist.
    window_rate: Decimal | None
    window_escalated: int | None
    #: The established band. ``None`` until there are baseline windows to build it from.
    mean: Decimal | None
    sigma: Decimal | None
    #: :attr:`sigma` after the floor below is applied — the divisor actually used.
    sigma_used: Decimal | None
    sigma_floor: Decimal
    baseline_windows: int
    #: ``(window_rate - mean) / sigma_used``. Signed: negative is a falling rate.
    deviations: Decimal | None
    #: ``None`` when nothing fired.
    direction: Direction | None
    withheld: str | None

    @property
    def fires(self) -> bool:
        return self.direction is not None


def _rate(outcomes: Sequence[bool]) -> Decimal:
    return Decimal(sum(1 for outcome in outcomes if outcome)) / Decimal(len(outcomes))


def escalation_rate_drift(
    outcomes: Sequence[bool],
    *,
    window_size: int = WINDOW_SIZE,
    sigma_threshold: Decimal = SIGMA_THRESHOLD,
    min_baseline_windows: int = MIN_BASELINE_WINDOWS,
) -> DriftReading:
    """Spec §10.3's Alert 1, as a pure function over settled outcomes.

    ``outcomes`` is one boolean per settled quotation, oldest first: ``True``
    where the quotation was escalated to a human. The trailing ``window_size``
    entries are the window under test; every earlier window that shares no
    quotation with it is the band.

    **Sigma is floored at one quotation's worth of rate** (``1 / window_size``).
    Without the floor, a band whose windows all happen to agree has ``sigma ==
    0``, every subsequent departure is infinitely many sigmas, and a single
    quotation flipping raises a critical alert. The floor makes the smallest
    movement the window can even express — one quotation in twenty — exactly one
    sigma, so the 2σ test cannot be tripped by fewer than two.

    The sample standard deviation (``n - 1``) is used rather than the population
    one: the baseline windows are a *sample* of the rate's behaviour, not the
    whole of it, and the larger divisor is the conservative choice in the
    direction that matters — it makes the alert quieter, not louder.
    """
    if window_size < 1:
        raise ValueError(f"window_size must be at least 1; got {window_size}")

    observed = len(outcomes)
    floor = Decimal(1) / Decimal(window_size)
    if observed < window_size:
        return DriftReading(
            quotes_observed=observed,
            window_size=window_size,
            window_rate=None,
            window_escalated=None,
            mean=None,
            sigma=None,
            sigma_used=None,
            sigma_floor=floor,
            baseline_windows=0,
            deviations=None,
            direction=None,
            withheld=NOT_ENOUGH_QUOTES,
        )

    window = outcomes[-window_size:]
    window_rate = _rate(window)
    window_escalated = sum(1 for outcome in window if outcome)

    # Every window whose last member sits strictly before the window under test.
    # ``observed - 2 * window_size + 1`` of them, so the first band needs 41
    # settled quotations at the default window of 20.
    baseline = [
        _rate(outcomes[start : start + window_size])
        for start in range(0, observed - 2 * window_size + 1)
    ]
    if len(baseline) < min_baseline_windows:
        return DriftReading(
            quotes_observed=observed,
            window_size=window_size,
            window_rate=window_rate,
            window_escalated=window_escalated,
            mean=None,
            sigma=None,
            sigma_used=None,
            sigma_floor=floor,
            baseline_windows=len(baseline),
            deviations=None,
            direction=None,
            withheld=BAND_NOT_ESTABLISHED,
        )

    mean = sum(baseline, Decimal(0)) / Decimal(len(baseline))
    variance = sum(((rate - mean) ** 2 for rate in baseline), Decimal(0)) / Decimal(
        len(baseline) - 1
    )
    sigma = variance.sqrt()
    sigma_used = max(sigma, floor)
    deviations = (window_rate - mean) / sigma_used

    direction: Direction | None = None
    if deviations > sigma_threshold:
        direction = Direction.RISING
    elif deviations < -sigma_threshold:
        direction = Direction.FALLING

    return DriftReading(
        quotes_observed=observed,
        window_size=window_size,
        window_rate=window_rate,
        window_escalated=window_escalated,
        mean=mean,
        sigma=sigma,
        sigma_used=sigma_used,
        sigma_floor=floor,
        baseline_windows=len(baseline),
        deviations=deviations,
        direction=direction,
        withheld=None if direction is not None else WITHIN_BAND,
    )


# ---------------------------------------------------------------------------
# Alert 1 — the series, read from the database
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class QuoteOutcome:
    """One settled quotation, as the drift series sees it."""

    quote_id: UUID
    status: str
    escalated: bool
    received_at_virtual: datetime


def escalation_outcomes(session: Session) -> tuple[QuoteOutcome, ...]:
    """Every settled quotation in intake order, with whether it was escalated.

    **Escalated means a human was asked**, and it is read from the two rows that
    record that — an open or resolved ``review_task``, or an ``ESCALATION``
    event — rather than from the quotation's current status. A quotation that
    was escalated and then accepted by the reviewer sits at ``ACCEPTED``, and
    counting it as un-escalated would understate exactly the metric this alert
    watches. Either writer alone is enough, so the series survives one of them
    being absent from an older run.

    Ordered by ``received_at``, the **virtual** clock: spec §6 makes the
    simulated timeline the business one, and a five-day chase replayed in eight
    seconds of wall clock would otherwise order by when the demo happened to run.
    """
    escalated = or_(
        select(ReviewTask.id).where(ReviewTask.quote_id == Quote.id).exists(),
        select(QuoteEvent.id)
        .where(
            QuoteEvent.quote_id == Quote.id,
            QuoteEvent.event_type == QuoteEventType.ESCALATION.value,
        )
        .exists(),
    )
    stmt = (
        select(
            Quote.id,
            Quote._status.label("status"),
            Quote.received_at,
            escalated.label("escalated"),
        )
        .where(Quote._status.in_(sorted(status.value for status in SETTLED_STATUSES)))
        # created_at and id break ties: several quotations of one corpus share a
        # received_at to the microsecond, and a series whose order changed
        # between two reads would move the band under the window.
        .order_by(Quote.received_at, Quote.created_at, Quote.id)
    )
    return tuple(
        QuoteOutcome(
            quote_id=row.id,
            status=row.status,
            escalated=bool(row.escalated),
            received_at_virtual=row.received_at,
        )
        for row in session.execute(stmt)
    )


# ---------------------------------------------------------------------------
# payloads
# ---------------------------------------------------------------------------


class AlertPayload(BaseModel):
    """Base for every ``alert.payload``.

    ``extra="forbid"`` for the reason :class:`titrate.telemetry.events.EventPayload`
    has it: a drifted key lands in JSONB, looks like data, and is invisible to
    every reader. ``frozen`` because an alert is a record of what was true when
    it fired.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    def as_json(self) -> dict[str, Any]:
        """The JSONB form. ``Decimal`` and ``UUID`` become strings, not floats."""
        return self.model_dump(mode="json")


class EscalationDriftPayload(AlertPayload):
    """Alert 1's payload — spec §10.3: the window rate, the mean, sigma, direction.

    It also carries the twenty quotation ids the window is made of. The rate on
    its own says a number moved; the ids say *which quotations moved it*, which
    is the first thing anybody asks and the query nobody should have to write at
    2am.
    """

    direction: str
    window_rate: Decimal
    established_mean: Decimal
    sigma: Decimal
    #: Sigma after the one-quotation floor. Equal to :attr:`sigma` unless the
    #: baseline windows agreed too closely for a band to mean anything.
    sigma_used: Decimal
    sigma_floor: Decimal
    sigma_threshold: Decimal
    deviations: Decimal
    window_size: int
    window_escalated: int
    quotes_observed: int
    baseline_windows: int
    window_from_virtual: datetime | None = None
    window_to_virtual: datetime | None = None
    window_quote_ids: list[UUID] = Field(default_factory=list)
    interpretation: str


class ConfidentlyWrongPayload(AlertPayload):
    """Alert 2's payload — spec §10.3, and the whole investigation in one row.

    Spec §10.3 asks for quote id, line, field, agent value, corrected value, the
    confidence and the match tier. Everything beyond that list is here for one
    reason: *a payload that forces a follow-up query is a payload nobody reads
    at 2am*. The supplier's name, the product text and the threshold the score
    cleared are what turn "line 3 unit_price was wrong" into "Cipla's amoxicillin
    line came in at 0.041 against a corrected 0.41, matched EXACT, scored 0.94
    against a threshold of 0.85" — a sentence somebody can act on without
    opening the database.

    ``confidence`` is the score recorded **at extraction**, never a recomputed
    one: the correction has already overwritten the value, and a confidence read
    afterwards would describe the corrected world rather than the mistake.
    """

    quote_id: UUID
    quote_ref: str
    quote_status: str
    supplier: str | None = None
    supplier_id: UUID | None = None
    line_id: UUID | None = None
    line_no: int | None = None
    product_text: str | None = None
    field: str
    agent_value: str | None = None
    corrected_value: str | None = None
    confidence: Decimal
    #: ``event`` — carried by the ``CORRECTION`` payload, which is the only place
    #: it is guaranteed to be the pre-correction score. ``quote_line`` — read
    #: from ``field_confidence`` because the event did not carry one, which is
    #: weaker evidence and says so rather than passing itself off as the same.
    confidence_source: str
    auto_accept_min: Decimal
    match_tier: str | None = None
    line_confidence: Decimal | None = None
    matched_product_id: UUID | None = None
    reviewer: str | None = None
    review_task_id: UUID | None = None
    correction_event_id: UUID | None = None
    round_no: int | None = None
    corrected_at_virtual: datetime
    interpretation: str


# ---------------------------------------------------------------------------
# the alert value object and its sinks
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Alert:
    """One fired alert, before it is anybody's row.

    The detectors produce these, :meth:`AlertService.raise_alert` persists them
    and the sinks consume them. Keeping the value object separate from
    :class:`~titrate.domain.alert_model.AlertRow` is what lets a sink be tested
    with no database and a detector be tested with no sink.
    """

    alert_type: AlertType
    severity: AlertSeverity
    payload: Mapping[str, Any]
    created_at_virtual: datetime


class AlertSink(Protocol):
    """Somewhere an alert goes besides the table.

    Synchronous and fire-and-forget. An implementation **must not raise**: it is
    called from inside the transaction that noticed the problem, and a webhook
    with a bad certificate must not roll back a reviewer's correction.
    """

    def emit(self, alert: Alert) -> None: ...


_LOG_METHOD: Mapping[AlertSeverity, str] = {
    AlertSeverity.INFO: "info",
    AlertSeverity.WARNING: "warning",
    AlertSeverity.CRITICAL: "critical",
}


class StructlogSink:
    """Spec §10.3's "fire to stdout", through structlog.

    The payload is flattened into the log event rather than nested under one
    key, because the whole point of a structured log line is that a field is
    filterable. It is safe to flatten precisely because the payload models above
    are closed (``extra="forbid"``): no alert can introduce a key that shadows
    ``event`` or ``level`` without a code change that fails its own test first.
    """

    __slots__ = ("_logger",)

    def __init__(self, logger: Any = None) -> None:  # noqa: ANN401 - structlog's type is a proxy
        self._logger = logger if logger is not None else _LOGGER

    def emit(self, alert: Alert) -> None:
        method = getattr(self._logger, _LOG_METHOD[alert.severity])
        method(
            "alert",
            alert_type=alert.alert_type.value,
            severity=alert.severity.value,
            created_at_virtual=alert.created_at_virtual.isoformat(),
            **dict(alert.payload),
        )


class WebhookSink:
    """POST the alert as JSON. Unconfigured by default — see :class:`AlertSettings`.

    Failures are logged and swallowed. That is not laxity: this sink runs inside
    the caller's transaction, and the alternative — letting a 500 from somebody
    else's endpoint propagate — would mean a reviewer's correction fails to save
    because a chat integration is down. The alert is already durable in the
    table by the time a sink is called, so a dropped webhook loses a
    notification, never a record.
    """

    __slots__ = ("_client", "_logger", "_owns_client", "_timeout", "_url")

    def __init__(
        self,
        url: str,
        *,
        timeout_seconds: float = _DEFAULT_WEBHOOK_TIMEOUT_SECONDS,
        client: httpx.Client | None = None,
        logger: Any = None,  # noqa: ANN401 - structlog's type is a proxy
    ) -> None:
        self._url = url
        self._timeout = timeout_seconds
        self._owns_client = client is None
        self._client = client if client is not None else httpx.Client(timeout=timeout_seconds)
        self._logger = logger if logger is not None else _LOGGER

    @property
    def url(self) -> str:
        return self._url

    def emit(self, alert: Alert) -> None:
        body = {
            "alert_type": alert.alert_type.value,
            "severity": alert.severity.value,
            "created_at_virtual": alert.created_at_virtual.isoformat(),
            "payload": dict(alert.payload),
        }
        try:
            response = self._client.post(self._url, json=body, timeout=self._timeout)
            response.raise_for_status()
        except Exception as exc:  # noqa: BLE001 - a sink may never fail its caller
            self._logger.error(
                "alert_webhook_failed",
                alert_type=alert.alert_type.value,
                url=self._url,
                error=f"{type(exc).__name__}: {exc}",
            )

    def close(self) -> None:
        if self._owns_client:
            self._client.close()


class AlertSettings(BaseSettings):
    """Webhook configuration, read from the environment. **Unconfigured by default.**

    ``ALERTS__WEBHOOK_URL`` is the variable, and the doubled delimiter is not a
    typo: it is the nesting delimiter
    :class:`~titrate.infra.config.Settings` already uses, so the day the
    integrator adds an ``alerts`` section to that model (this wave's HANDOFF
    asks for exactly that) the same variable keeps working and this class
    becomes the fallback rather than the source. ``infra/config.py`` is layer 1
    and cannot import this module, which is why the canonical section has to be
    declared there rather than here.
    """

    model_config = SettingsConfigDict(
        env_prefix="ALERTS__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    #: ``None`` means no webhook, which is the default and the CI behaviour.
    webhook_url: str | None = None
    webhook_timeout_seconds: float = _DEFAULT_WEBHOOK_TIMEOUT_SECONDS


def resolve_alert_settings(settings: Settings | None = None) -> AlertSettings:
    """The alert configuration in force: the app's ``alerts`` section, or the environment.

    Read by ``getattr`` rather than by attribute, so this works both before and
    after the ``alerts`` section lands in :class:`~titrate.infra.config.Settings`.
    """
    section = getattr(settings, "alerts", None) if settings is not None else None
    if section is None:
        return AlertSettings()
    return AlertSettings(
        webhook_url=getattr(section, "webhook_url", None),
        webhook_timeout_seconds=float(
            getattr(section, "webhook_timeout_seconds", _DEFAULT_WEBHOOK_TIMEOUT_SECONDS)
        ),
    )


def build_sinks(
    settings: Settings | None = None,
    *,
    webhook_client: httpx.Client | None = None,
) -> tuple[AlertSink, ...]:
    """The sinks configuration asks for. structlog always; the webhook only if named."""
    resolved = resolve_alert_settings(settings)
    sinks: list[AlertSink] = [StructlogSink()]
    if resolved.webhook_url:
        sinks.append(
            WebhookSink(
                resolved.webhook_url,
                timeout_seconds=resolved.webhook_timeout_seconds,
                client=webhook_client,
            )
        )
    return tuple(sinks)


# ---------------------------------------------------------------------------
# the service
# ---------------------------------------------------------------------------


class AlertService:
    """Both detectors, the table write and the fan-out.

    Constructed with a clock and the confidence threshold, never with a session:
    the service is long-lived (one per composition root) and a session is not.
    ``auto_accept_min`` is a required argument rather than a defaulted constant
    on purpose — it is ``confidence.auto_accept_min`` in configuration, and a
    default here would be a second definition of the number that decides whether
    a value gets reviewed at all.
    """

    __slots__ = (
        "_auto_accept_min",
        "_clock",
        "_min_baseline_windows",
        "_sigma_threshold",
        "_sinks",
        "_window_size",
    )

    def __init__(
        self,
        clock: Clock,
        *,
        auto_accept_min: Decimal,
        sinks: Sequence[AlertSink] | None = None,
        window_size: int = WINDOW_SIZE,
        sigma_threshold: Decimal = SIGMA_THRESHOLD,
        min_baseline_windows: int = MIN_BASELINE_WINDOWS,
    ) -> None:
        self._clock = clock
        self._auto_accept_min = auto_accept_min
        self._sinks: tuple[AlertSink, ...] = (
            tuple(sinks) if sinks is not None else (StructlogSink(),)
        )
        self._window_size = window_size
        self._sigma_threshold = sigma_threshold
        self._min_baseline_windows = min_baseline_windows

    @property
    def auto_accept_min(self) -> Decimal:
        return self._auto_accept_min

    @property
    def sinks(self) -> tuple[AlertSink, ...]:
        return self._sinks

    # -- Alert 1 ----------------------------------------------------------

    def read_drift(
        self, session: Session, *, outcomes: Sequence[QuoteOutcome] | None = None
    ) -> tuple[DriftReading, tuple[QuoteOutcome, ...]]:
        """The current reading and the series it came from. Fires nothing."""
        series = tuple(outcomes) if outcomes is not None else escalation_outcomes(session)
        reading = escalation_rate_drift(
            [outcome.escalated for outcome in series],
            window_size=self._window_size,
            sigma_threshold=self._sigma_threshold,
            min_baseline_windows=self._min_baseline_windows,
        )
        return reading, series

    def check_escalation_rate(
        self, session: Session, *, outcomes: Sequence[QuoteOutcome] | None = None
    ) -> Alert | None:
        """Spec §10.3's Alert 1. Raises an alert if the window has left the band.

        Meant to be called once per settled quotation. It deliberately does not
        suppress a repeat: while a drift persists, the windows carrying it march
        into the baseline and raise the band with them, so the alert quiets down
        on its own as the new rate becomes the established one — which is the
        behaviour an operator wants, because a rate that stays changed *is* the
        new normal after a while and a rate that keeps moving keeps firing.
        """
        reading, series = self.read_drift(session, outcomes=outcomes)
        if reading.direction is None:
            return None
        window = series[-reading.window_size :]
        payload = EscalationDriftPayload(
            direction=reading.direction.value,
            # mypy: a firing reading has every optional field populated — the
            # three below are None only on the withheld paths, which returned above.
            window_rate=_expect(reading.window_rate),
            established_mean=_expect(reading.mean),
            sigma=_expect(reading.sigma),
            sigma_used=_expect(reading.sigma_used),
            sigma_floor=reading.sigma_floor,
            sigma_threshold=self._sigma_threshold,
            deviations=_expect(reading.deviations),
            window_size=reading.window_size,
            window_escalated=int(_expect_int(reading.window_escalated)),
            quotes_observed=reading.quotes_observed,
            baseline_windows=reading.baseline_windows,
            window_from_virtual=window[0].received_at_virtual if window else None,
            window_to_virtual=window[-1].received_at_virtual if window else None,
            window_quote_ids=[outcome.quote_id for outcome in window],
            interpretation=_INTERPRETATION_FOR_DIRECTION[reading.direction],
        )
        alert = Alert(
            alert_type=_TYPE_FOR_DIRECTION[reading.direction],
            severity=_SEVERITY_FOR_DIRECTION[reading.direction],
            payload=payload.as_json(),
            created_at_virtual=self._clock.now(),
        )
        self.raise_alert(session, alert)
        return alert

    # -- Alert 2 ----------------------------------------------------------

    def check_correction(self, session: Session, event: QuoteEvent) -> Alert | None:
        """Spec §10.3's Alert 2. Fires per occurrence, immediately.

        Call it with the ``CORRECTION`` event the review UI has just emitted, in
        the same transaction. It returns ``None`` — quietly and correctly — when
        the corrected field was scored below ``auto_accept_min``: a low-confidence
        value that a reviewer fixed is the system *working*, which is the whole
        distinction this alert exists to draw.

        Idempotent by ``correction_event_id``, so replaying a scan over an event
        stream cannot restate one incident as several.
        """
        if event.event_type != QuoteEventType.CORRECTION.value:
            raise ValueError(
                f"the confidently-wrong detector takes a CORRECTION event; got {event.event_type}"
            )
        try:
            correction = CorrectionPayload.model_validate(event.payload or {})
        except ValidationError as exc:
            # A correction this module cannot read is a hole in the metric, not a
            # reason to abort a scan of the ones it can.
            _LOGGER.warning(
                "correction_payload_unreadable",
                event_id=str(event.id),
                quote_id=str(event.quote_id),
                error=str(exc),
            )
            return None

        if event.id is not None and self._already_alerted(session, event.id):
            return None

        line = self._line_for(session, event.quote_id, correction.line_no)
        confidence, source = self._confidence_for(correction, line)
        if confidence is None:
            # Not an alert and not silence either: a correction whose confidence
            # nobody recorded can never be counted in spec §10.2's
            # confidently-wrong rate, in either direction.
            _LOGGER.warning(
                "correction_confidence_unknown",
                event_id=str(event.id),
                quote_id=str(event.quote_id),
                field=correction.field,
            )
            return None
        if confidence < self._auto_accept_min:
            return None

        quote = session.get(Quote, event.quote_id)
        supplier = session.get(Supplier, quote.supplier_id) if quote is not None else None
        payload = ConfidentlyWrongPayload(
            quote_id=event.quote_id,
            quote_ref=_quote_ref(quote),
            quote_status=quote.status.value if quote is not None else "unknown",
            supplier=supplier.name if supplier is not None else None,
            supplier_id=supplier.id if supplier is not None else None,
            line_id=line.id if line is not None else None,
            line_no=correction.line_no,
            product_text=line.product_text if line is not None else None,
            field=correction.field,
            agent_value=correction.from_value,
            corrected_value=correction.to_value,
            confidence=confidence,
            confidence_source=source,
            auto_accept_min=self._auto_accept_min,
            match_tier=line.match_tier if line is not None else None,
            line_confidence=(
                Decimal(str(line.confidence))
                if line is not None and line.confidence is not None
                else None
            ),
            matched_product_id=line.matched_product_id if line is not None else None,
            reviewer=correction.reviewer,
            review_task_id=correction.review_task_id,
            correction_event_id=event.id,
            round_no=event.round_no,
            corrected_at_virtual=event.created_at_virtual,
            interpretation=CONFIDENTLY_WRONG_INTERPRETATION,
        )
        alert = Alert(
            alert_type=AlertType.CONFIDENTLY_WRONG,
            severity=AlertSeverity.CRITICAL,
            payload=payload.as_json(),
            created_at_virtual=self._clock.now(),
        )
        self.raise_alert(session, alert)
        return alert

    def scan_corrections(
        self, session: Session, *, since_virtual: datetime | None = None
    ) -> tuple[Alert, ...]:
        """Run Alert 2 over ``CORRECTION`` events already in the trace.

        The live path is :meth:`check_correction` at the moment of correction;
        this exists for the backlog — a review UI that predates the alert, or an
        evaluation run replaying a recorded stream. Because
        :meth:`check_correction` deduplicates on the event id, running it over
        the whole history twice raises each incident once.
        """
        stmt = select(QuoteEvent).where(QuoteEvent.event_type == QuoteEventType.CORRECTION.value)
        if since_virtual is not None:
            stmt = stmt.where(QuoteEvent.created_at_virtual >= since_virtual)
        stmt = stmt.order_by(QuoteEvent.created_at_real, QuoteEvent.id)
        raised = []
        for event in session.execute(stmt).scalars():
            alert = self.check_correction(session, event)
            if alert is not None:
                raised.append(alert)
        return tuple(raised)

    # -- writing and reading ----------------------------------------------

    def raise_alert(self, session: Session, alert: Alert) -> AlertRow:
        """Persist the alert, then fan it out. **In that order.**

        The row is written and flushed into the caller's transaction first, so
        an alert lives or dies with the work that produced it — the same
        guarantee ``quote_event`` gives. Only then do the sinks run, and a sink
        that fails has already lost the race to destroy the record.
        """
        row = AlertRow(
            alert_type=alert.alert_type.value,
            severity=alert.severity.value,
            payload=dict(alert.payload),
            created_at_virtual=alert.created_at_virtual,
        )
        session.add(row)
        session.flush()
        for sink in self._sinks:
            sink.emit(alert)
        return row

    def recent(
        self, session: Session, *, limit: int = 50, unacknowledged_only: bool = False
    ) -> tuple[AlertRow, ...]:
        """The newest alerts on the virtual clock, newest first."""
        stmt = select(AlertRow).order_by(
            AlertRow.created_at_virtual.desc(), AlertRow.created_at_real.desc()
        )
        if unacknowledged_only:
            stmt = stmt.where(AlertRow.acknowledged_at.is_(None))
        return tuple(session.execute(stmt.limit(limit)).scalars())

    def acknowledge(
        self, session: Session, alert_id: UUID, *, at: datetime | None = None
    ) -> AlertRow | None:
        """Record that a human has seen it. ``None`` if there is no such alert.

        Acknowledging twice keeps the first time. The column answers "when did
        somebody first look at this", and overwriting it with a later click
        would quietly erase how long the alert sat unseen — which is the only
        thing the column is any use for.
        """
        row = session.get(AlertRow, alert_id)
        if row is None:
            return None
        if row.acknowledged_at is None:
            row.acknowledged_at = at if at is not None else self._clock.now()
            session.flush()
        return row

    # -- internals ---------------------------------------------------------

    def _already_alerted(self, session: Session, event_id: UUID) -> bool:
        stmt = select(AlertRow.id).where(
            AlertRow.alert_type == AlertType.CONFIDENTLY_WRONG.value,
            AlertRow.payload["correction_event_id"].astext == str(event_id),
        )
        return session.execute(stmt.limit(1)).first() is not None

    def _line_for(self, session: Session, quote_id: UUID, line_no: int | None) -> QuoteLine | None:
        if line_no is None:
            return None
        stmt = select(QuoteLine).where(QuoteLine.quote_id == quote_id, QuoteLine.line_no == line_no)
        return session.execute(stmt).scalars().first()

    def _confidence_for(
        self, correction: CorrectionPayload, line: QuoteLine | None
    ) -> tuple[Decimal | None, str]:
        """The score the value carried **when it was extracted**, and where it came from.

        The event is the trustworthy source: ``CorrectionPayload`` carries the
        pre-correction score precisely because the correction overwrites the
        value it described. ``quote_line.field_confidence`` is the fallback for a
        writer that did not populate it — weaker, because nothing guarantees a
        correction has not already touched it — and the payload says which of the
        two it used rather than presenting both as the same fact.
        """
        if correction.confidence_at_extraction is not None:
            return correction.confidence_at_extraction, "event"
        if line is None:
            return None, "unknown"
        scores = line.field_confidence or {}
        recorded = scores.get(correction.field)
        if recorded is None:
            return None, "unknown"
        try:
            return Decimal(str(recorded)), "quote_line"
        except ArithmeticError:
            return None, "unknown"


def build_alert_service(
    settings: Settings,
    clock: Clock,
    *,
    sinks: Sequence[AlertSink] | None = None,
) -> AlertService:
    """The composition-root constructor: threshold and sinks from configuration."""
    return AlertService(
        clock,
        auto_accept_min=settings.confidence.auto_accept_min,
        sinks=sinks if sinks is not None else build_sinks(settings),
    )


def _quote_ref(quote: Quote | None) -> str:
    """The best handle this schema has on a quotation.

    ``quote`` has no reference column — seam I3's ``QuoteDocument.quote_ref`` is
    not persisted — so the source document's own name is what an investigator
    can actually match against a filesystem or an inbox. The review UI resolves
    it the same way for the same reason.
    """
    if quote is None:
        return "unknown"
    name = quote.source_uri.rstrip("/").rsplit("/", 1)[-1]
    return name or str(quote.id)[:8]


def _expect(value: Decimal | None) -> Decimal:
    if value is None:  # pragma: no cover - unreachable once direction is set
        raise AssertionError("a firing drift reading always has its statistics populated")
    return value


def _expect_int(value: int | None) -> int:
    if value is None:  # pragma: no cover - unreachable once direction is set
        raise AssertionError("a firing drift reading always has a window")
    return value


def summarise(alert: AlertRow) -> str:
    """A one-line summary of a persisted alert, for the queue view.

    Reads the payload defensively — it is JSONB written by an older deploy as
    easily as by this one — and never raises: a summary that could 500 the
    alerts page would take out the view of every *other* alert too.
    """
    payload: Mapping[str, Any] = alert.payload or {}
    if alert.alert_type == AlertType.CONFIDENTLY_WRONG.value:
        line = payload.get("line_no")
        where = f"line {line}" if line is not None else "quote level"
        return (
            f"{payload.get('field', '?')} on {where} of {payload.get('quote_ref', '?')}: "
            f"agent said {payload.get('agent_value')!r}, reviewer said "
            f"{payload.get('corrected_value')!r} (confidence {payload.get('confidence')}, "
            f"tier {payload.get('match_tier')})"
        )
    return (
        f"escalation rate {payload.get('direction', '?')}: window "
        f"{payload.get('window_rate')} against a band of {payload.get('established_mean')} "
        f"± {payload.get('sigma_used')} ({payload.get('deviations')}σ over "
        f"{payload.get('quotes_observed')} settled quotations)"
    )


def alert_types_of(alerts: Iterable[AlertRow]) -> tuple[str, ...]:
    """The distinct types present, in a stable order. Used by the queue filter."""
    return tuple(sorted({alert.alert_type for alert in alerts}))

"""``GET /alerts`` — the alert queue, with an acknowledge action. Spec §10.3.

Same house style as the review UI: server-rendered Jinja2, no JavaScript, one
stylesheet, and every class it uses is one ``titrate.css`` already defines, so
this view adds no styling of its own.

Two routes and one idea between them. **The default view is the unacknowledged
alerts**, because an alerting page that opens on everything ever raised is a
page whose useful rows are below the fold within a week — and an alert nobody
sees is the exact failure spec §10.3 is about, restated as a UI bug. The full
history is one link away and the filter says which of the two you are looking
at.

Acknowledging is a ``POST``, and it redirects. A ``GET`` that mutated would let
a browser prefetch acknowledge somebody's alert; the redirect afterwards is what
stops a refresh from re-submitting it. The row is never deleted and its
``acknowledged_at`` is never overwritten — the queue is a record of what fired,
not a to-do list that empties.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Annotated, Any
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy.orm import Session

from titrate.domain.alert_model import AlertRow, AlertSeverity
from titrate.infra.clock import Clock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.telemetry.alerts import AlertService, alert_types_of, summarise

__all__ = ["AlertsRow", "acknowledge_alert", "alerts_list", "router", "severity_class"]

_HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = _HERE.parent / "templates"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["alerts"])

SessionDep = Annotated[Session, Depends(get_session)]
ClockDep = Annotated[Clock, Depends(get_clock)]
SettingsDep = Annotated[Settings, Depends(get_settings)]

#: How many rows the queue shows before it asks you to filter. The alert table
#: is small by construction — an alerting system that fires often enough to need
#: pagination is one nobody reads.
DEFAULT_LIMIT = 100

# Reuses the two row classes the risk pane already defines, so no stylesheet
# change is needed (that file belongs to the review UI). The mapping is
# deliberate rather than incidental: a CRITICAL alert should look exactly as
# alarming as a blocking risk finding, because it is the same kind of claim.
_SEVERITY_CLASS = {
    AlertSeverity.CRITICAL.value: "severity-blocking",
    AlertSeverity.WARNING.value: "severity-advisory",
    AlertSeverity.INFO.value: "",
}


def severity_class(severity: str) -> str:
    return _SEVERITY_CLASS.get(severity, "")


@dataclass(frozen=True, slots=True)
class AlertsRow:
    """One row of ``GET /alerts``, free of the ORM."""

    alert_id: UUID
    alert_type: str
    severity: str
    severity_class: str
    summary: str
    created_at_virtual: datetime
    created_at_real: datetime
    acknowledged_at: datetime | None
    payload_json: str

    @property
    def acknowledged(self) -> bool:
        return self.acknowledged_at is not None


def _service(clock: Clock, settings: Settings) -> AlertService:
    """The service, with **no sinks**.

    A view raises nothing. It reads rows and acknowledges them, and giving it
    the structlog or webhook sink would mean rendering a page could notify
    somebody. Sinks belong to the detectors' composition root, not here.
    """
    return AlertService(
        clock,
        auto_accept_min=settings.confidence.auto_accept_min,
        sinks=(),
    )


def _row(alert: AlertRow) -> AlertsRow:
    return AlertsRow(
        alert_id=alert.id,
        alert_type=alert.alert_type,
        severity=alert.severity,
        severity_class=severity_class(alert.severity),
        summary=summarise(alert),
        created_at_virtual=alert.created_at_virtual,
        created_at_real=alert.created_at_real,
        acknowledged_at=alert.acknowledged_at,
        payload_json=json.dumps(alert.payload or {}, indent=2, sort_keys=True, default=str),
    )


@router.get("/alerts", response_class=HTMLResponse)
async def alerts_list(
    request: Request,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
    state: Annotated[str, Query()] = "open",
    alert_type: Annotated[str | None, Query()] = None,
) -> HTMLResponse:
    """Recent alerts, newest first on the virtual clock.

    ``state=open`` (the default) shows the unacknowledged ones; ``state=all``
    shows everything. Filtering by ``alert_type`` is applied in Python rather
    than in the query on purpose: the type list beside the filter has to show
    every type present, including the ones the current filter excludes, or the
    filter would hide its own way back.
    """
    service = _service(clock, settings)
    unacknowledged_only = state != "all"
    alerts = service.recent(session, limit=DEFAULT_LIMIT, unacknowledged_only=unacknowledged_only)
    rows = [_row(alert) for alert in alerts if alert_type in (None, alert.alert_type)]
    now = clock.now()
    context: dict[str, Any] = {
        "rows": rows,
        "types": alert_types_of(alerts),
        "alert_type": alert_type,
        "state": "all" if state == "all" else "open",
        "unacknowledged": sum(1 for alert in alerts if alert.acknowledged_at is None),
        "now_virtual": now,
    }
    return templates.TemplateResponse(request, "alerts.html", context)


@router.post("/alerts/{alert_id}/acknowledge")
async def acknowledge_alert(
    alert_id: UUID,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
    state: Annotated[str, Query()] = "open",
    alert_type: Annotated[str | None, Query()] = None,
) -> RedirectResponse:
    """Stamp ``acknowledged_at`` and go back to the queue the reviewer came from.

    Commits explicitly: ``get_session`` never commits, so a route that writes
    has to say so at the call site (``infra/db.py``). 303 rather than 302 so the
    redirected request is a ``GET`` — a 302 after a form post is re-submitted by
    some clients on refresh.

    The two filter parameters ride in the query string rather than in the form
    body, and that is a dependency decision rather than a style one: a ``Form``
    parameter makes FastAPI require ``python-multipart``, which this project does
    not depend on, and adding a dependency so that a button can remember which
    tab you were on is a bad trade.
    """
    service = _service(clock, settings)
    row = service.acknowledge(session, alert_id)
    if row is None:
        raise HTTPException(status_code=404, detail=f"no alert {alert_id}")
    session.commit()
    query = f"?state={'all' if state == 'all' else 'open'}"
    if alert_type:
        query += f"&alert_type={alert_type}"
    return RedirectResponse(url=f"/alerts{query}", status_code=303)

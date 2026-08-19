"""``GET /metrics`` — spec §9.2's last view and spec §10.2's dashboard.

**Plain server-side HTML tables, no charting library, no JavaScript.** Spec
§10.2 says so outright and spec §9.2's ugly-UI rule applies here too: the
numbers are the product. A chart of ten metrics over one corpus would be
decoration that hides the denominators, and the denominators are what say
whether a number means anything.

This module holds no arithmetic at all. Every figure comes from
:func:`titrate.telemetry.metrics.compute_dashboard`, which is a pure function
over ``quote_event`` rows — so the dashboard cannot disagree with the trace, and
every number on the page is reproducible by anyone holding the same events. The
view's whole job is to fetch the rows, choose the window, and render.

**The window selector is measured on the virtual clock** (spec §6). "Last 24
hours" means twenty-four hours of the business timeline, which for a corpus that
replays in eight seconds is the only reading of the phrase that is not absurd.
An unrecognised window is a 400 rather than a silent fall back to all-time: a
dashboard that quietly widened its window would answer a question nobody asked
and look exactly like one that did not.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.events_model import QuoteEvent
from titrate.infra.clock import Clock, get_clock
from titrate.infra.config import Settings, get_settings
from titrate.infra.db import get_session
from titrate.telemetry.metrics import Dashboard, Window, compute_dashboard
from titrate.telemetry.trace import TracedEvent

__all__ = ["build_dashboard", "load_events", "router"]

_HERE = Path(__file__).resolve().parent
TEMPLATES_DIR = _HERE.parent / "templates"

templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

router = APIRouter(tags=["metrics"])

# The same three seams the review UI depends on, overridden in tests through
# ``dependency_overrides`` rather than patched.
SessionDep = Annotated[Session, Depends(get_session)]
ClockDep = Annotated[Clock, Depends(get_clock)]
SettingsDep = Annotated[Settings, Depends(get_settings)]


def load_events(session: Session, *, window: Window, clock: Clock) -> tuple[TracedEvent, ...]:
    """Every ``quote_event`` in the window, in the trace's own total order.

    The cutoff is applied in SQL as well as in
    :func:`~titrate.telemetry.metrics.in_window` — the partial index on
    ``(purpose, created_at_virtual)`` exists for exactly this read, and a
    dashboard that fetched the whole table to filter it in Python would get
    slower every day the system runs. The second filter is then a no-op, and
    keeping it means the pure function still owns the definition of the window.

    Ordered by ``created_at_real`` then primary key, matching
    :meth:`~titrate.telemetry.trace.TraceReader.events`: several events of one
    round share a transaction, and the tiebreak is what makes their order total.
    """
    stmt = select(QuoteEvent).order_by(QuoteEvent.created_at_real, QuoteEvent.id)
    delta = window.delta
    if delta is not None:
        stmt = stmt.where(QuoteEvent.created_at_virtual >= clock.now() - delta)
    return tuple(TracedEvent.of(row) for row in session.execute(stmt).scalars())


def build_dashboard(
    session: Session, *, window: Window, clock: Clock, settings: Settings
) -> Dashboard:
    """Fetch and compute. Separated from the route so it is callable from a shell."""
    return compute_dashboard(
        load_events(session, window=window, clock=clock),
        now=clock.now(),
        window=window,
        auto_accept_min=settings.confidence.auto_accept_min,
    )


def render_duration(milliseconds: int | None) -> str:
    """Milliseconds in the units a reviewer thinks in — ``2d 4h``, ``350ms``, ``—``.

    Latency here is *virtual* time, so the numbers span days rather than
    seconds; a raw millisecond count of 172800000 is a number nobody reads
    correctly at a glance. The raw value stays in the table beside this, because
    a rounded figure is not something to compare two runs on.
    """
    if milliseconds is None:
        return "—"
    if milliseconds < 1000:
        return f"{milliseconds}ms"
    seconds, milli = divmod(milliseconds, 1000)
    minutes, second = divmod(seconds, 60)
    hours, minute = divmod(minutes, 60)
    days, hour = divmod(hours, 24)
    if days:
        return f"{days}d {hour}h"
    if hour:
        return f"{hour}h {minute}m"
    if minute:
        return f"{minute}m {second}s"
    return f"{second}.{milli:03d}s"


templates.env.filters["duration"] = render_duration


def _parse_window(value: str) -> Window:
    try:
        return Window(value)
    except ValueError:
        allowed = ", ".join(member.value for member in Window)
        raise HTTPException(
            status_code=400, detail=f"unknown window {value!r}; expected one of {allowed}"
        ) from None


@router.get("/metrics", response_class=HTMLResponse)
async def metrics_dashboard(
    request: Request,
    session: SessionDep,
    clock: ClockDep,
    settings: SettingsDep,
    window: Annotated[str, Query()] = Window.ALL.value,
) -> HTMLResponse:
    """The spec §10.2 dashboard over one window of virtual time."""
    selected = _parse_window(window)
    dashboard = build_dashboard(session, window=selected, clock=clock, settings=settings)
    return templates.TemplateResponse(
        request,
        "metrics.html",
        {
            "dashboard": dashboard,
            "windows": _window_links(selected),
            "auto_accept_min": f"{settings.confidence.auto_accept_min:.3f}",
        },
    )


def _window_links(selected: Window) -> Sequence[dict[str, object]]:
    return [
        {
            "value": member.value,
            "label": member.label,
            "active": member is selected,
        }
        for member in Window
    ]

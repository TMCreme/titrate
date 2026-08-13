"""The injected clock — seam I1.

This is the ONLY module in ``src/`` permitted to read real time.
``scripts/check_time_usage.py`` fails CI on any other file that calls
``datetime.now``, ``datetime.utcnow``, ``time.time`` or ``date.today``.

Clocks are passed as arguments or constructor parameters. There is no module-level
mutable clock: a global that tests monkeypatch reintroduces exactly the hidden
coupling the seam exists to remove.
"""

from __future__ import annotations

import threading
from datetime import UTC, datetime, timedelta
from typing import Protocol, runtime_checkable

__all__ = ["Clock", "SystemClock", "VirtualClock", "build_clock", "get_clock"]


@runtime_checkable
class Clock(Protocol):
    """A source of the current instant. Always timezone-aware UTC."""

    def now(self) -> datetime: ...


def _require_aware(when: datetime, *, label: str) -> datetime:
    if when.tzinfo is None or when.tzinfo.utcoffset(when) is None:
        raise ValueError(f"{label} must be timezone-aware; got naive {when!r}")
    return when.astimezone(UTC)


class SystemClock(Clock):
    """Wall time. Used in production."""

    __slots__ = ()

    def now(self) -> datetime:
        return datetime.now(UTC)

    def __repr__(self) -> str:
        return "SystemClock()"


class VirtualClock(Clock):
    """Simulated time for the demo, tests and evaluation.

    Time moves only when advanced, and only forwards. Thread-safe because the
    Celery scheduler tick and the demo driver may both touch one instance.
    """

    __slots__ = ("_lock", "_now")

    def __init__(self, start: datetime) -> None:
        self._now = _require_aware(start, label="VirtualClock start")
        self._lock = threading.Lock()

    def now(self) -> datetime:
        with self._lock:
            return self._now

    def advance(self, delta: timedelta) -> None:
        """Move forward by ``delta``. A negative delta is a programming error."""
        if delta < timedelta(0):
            raise ValueError(f"cannot advance a VirtualClock backwards: {delta!r}")
        with self._lock:
            self._now = self._now + delta

    def advance_to(self, when: datetime) -> None:
        """Move forward to an absolute instant. ValueError if that is in the past."""
        target = _require_aware(when, label="VirtualClock advance_to target")
        with self._lock:
            if target < self._now:
                raise ValueError(
                    f"cannot advance a VirtualClock backwards: "
                    f"target {target.isoformat()} precedes current {self._now.isoformat()}"
                )
            self._now = target

    def __repr__(self) -> str:
        return f"VirtualClock({self.now().isoformat()})"


def build_clock(*, virtual_start: datetime | None = None) -> Clock:
    """Construct the clock a runtime should use.

    Passing ``virtual_start`` selects a :class:`VirtualClock` seeded at that
    instant; omitting it selects the :class:`SystemClock`.
    """
    if virtual_start is None:
        return SystemClock()
    return VirtualClock(virtual_start)


def get_clock() -> Clock:
    """FastAPI dependency returning the request's clock.

    Deliberately returns a fresh :class:`SystemClock` rather than reading a
    module global. Tests and the demo driver substitute a :class:`VirtualClock`
    through ``app.dependency_overrides[get_clock]``, which is dependency
    injection rather than monkeypatching.
    """
    return SystemClock()

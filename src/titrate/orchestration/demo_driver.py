"""Five days of agent loop in a few milliseconds — plan.md Prompt 30 item 3.

Celery beat sweeps on wall time; ``agent_run.next_wake_virtual`` is on virtual
time (spec §6). :class:`DemoDriver` is what joins the two for a demo, an
evaluation or a test: instead of waiting for real hours to pass, it **advances
the clock to the next scheduled wake** and calls
:meth:`~titrate.orchestration.scheduler.Scheduler.tick` there, over and over,
until no active run has a wake left.

That is the whole trick, and it is only sound because of a property enforced
elsewhere: every business timestamp in this system is virtual and injected
(seam I1, ``scripts/check_time_usage.py``), so moving the clock moves the world
rather than moving only the parts that remembered to look.

**The iteration cap is not defensive clutter.** A loop that cannot terminate is
worse than one that stops early: a demo that hangs takes the whole run with it,
and in CI it takes the build. So the cap is hard, and — because a cap that is
hit and not mentioned is exactly the bug it was meant to surface — hitting it is
reported twice over: :attr:`DemoResult.cap_hit` for a caller that checks, and a
``WARNING`` naming the runs still active for a human reading a log. The driver
never raises on the cap; a demo that has completed nine of ten quotes should
report nine, not nothing.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TypeVar
from uuid import UUID

from sqlalchemy import Select, func, select
from sqlalchemy.orm import Session

from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.infra.clock import VirtualClock
from titrate.orchestration.scheduler import Scheduler, TickResult, WakeOutcome

__all__ = ["DEFAULT_MAX_ITERATIONS", "DemoDriver", "DemoResult"]

logger = logging.getLogger(__name__)

_Row = TypeVar("_Row", bound=tuple[object, ...])

#: Enough for the whole training corpus at ``rounds_budget`` rounds each with
#: room to spare, and small enough that a runaway loop is noticed in under a
#: second. Not derived from ``rounds_budget``: the cap exists for the case where
#: the round accounting is *wrong*, and deriving it from the number it is meant
#: to be a backstop for would make it agree with the bug.
DEFAULT_MAX_ITERATIONS: int = 500


@dataclass(frozen=True, slots=True)
class DemoResult:
    """What driving the loop did, including the parts that did not finish."""

    iterations: int
    max_iterations: int
    cap_hit: bool
    ticks: tuple[TickResult, ...]
    started_virtual: datetime
    ended_virtual: datetime
    wall_seconds: float
    still_active: tuple[UUID, ...]

    @property
    def rounds(self) -> int:
        """Rounds actually run, across every tick."""
        return sum(len(tick.outcomes) for tick in self.ticks)

    @property
    def outcomes(self) -> tuple[WakeOutcome, ...]:
        return tuple(outcome for tick in self.ticks for outcome in tick.outcomes)

    def summary(self) -> str:
        """One line, for a demo script or a log."""
        virtual = self.ended_virtual - self.started_virtual
        state = "CAP HIT" if self.cap_hit else "settled"
        return (
            f"{state}: {self.iterations} tick(s), {self.rounds} round(s), "
            f"{virtual} of virtual time in {self.wall_seconds:.3f}s of real time, "
            f"{len(self.still_active)} run(s) still ACTIVE"
        )


class DemoDriver:
    """Runs :class:`Scheduler` against a :class:`VirtualClock` until things settle.

    The clock must be a :class:`~titrate.infra.clock.VirtualClock` and not merely
    a :class:`~titrate.infra.clock.Clock`: the driver's whole job is to move it,
    and a ``SystemClock`` here would silently degrade into a busy loop that never
    reaches the next wake.

    ``quote_ids`` scopes the driver to a named set of quotations. A demo of
    twenty quotes should not be steered by a run some other test left behind, and
    an unscoped driver in a shared database is a driver whose stopping condition
    belongs to somebody else.
    """

    __slots__ = ("_clock", "_max_iterations", "_quote_ids", "_scheduler")

    def __init__(
        self,
        scheduler: Scheduler,
        *,
        clock: VirtualClock,
        max_iterations: int = DEFAULT_MAX_ITERATIONS,
        quote_ids: Collection[UUID] | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError(f"max_iterations must be >= 1; got {max_iterations}")
        self._scheduler = scheduler
        self._clock = clock
        self._max_iterations = max_iterations
        self._quote_ids = None if quote_ids is None else frozenset(quote_ids)

    def run(self, session: Session, *, start: Iterable[UUID] = ()) -> DemoResult:
        """Drive until every run is terminal, nothing is scheduled, or the cap is hit.

        ``start`` runs one round for each named quotation before the loop begins.
        A fresh run has ``next_wake_virtual`` NULL — nothing is scheduled until a
        round decides to chase — so without a first round there is nothing for
        the sweep to find, and an empty ``DemoResult`` would look like a scenario
        that resolved instantly.
        """
        started_virtual = self._clock.now()
        wall_start = time.perf_counter()
        ticks: list[TickResult] = []

        for quote_id in start:
            ticks.append(
                TickResult(
                    at_virtual=self._clock.now(),
                    claimed=(quote_id,),
                    outcomes=(self._scheduler.wake(session, quote_id),),
                )
            )

        iterations = 0
        cap_hit = False
        while True:
            horizon = self._next_wake(session)
            if horizon is None:
                break
            if iterations >= self._max_iterations:
                cap_hit = True
                break
            if horizon > self._clock.now():
                # advance_to, not advance: the demo skips the empty interval
                # rather than simulating it, which is what makes five days of
                # chase intervals cost nothing.
                self._clock.advance_to(horizon)
            ticks.append(self._scheduler.tick(session))
            iterations += 1

        still_active = self._active(session)
        result = DemoResult(
            iterations=iterations,
            max_iterations=self._max_iterations,
            cap_hit=cap_hit,
            ticks=tuple(ticks),
            started_virtual=started_virtual,
            ended_virtual=self._clock.now(),
            wall_seconds=time.perf_counter() - wall_start,
            still_active=still_active,
        )
        if cap_hit:
            logger.warning(
                "demo driver stopped at its iteration cap of %d with %d run(s) still ACTIVE "
                "at virtual %s: %s. The scenario did NOT settle — raise max_iterations only "
                "after checking that a round is actually moving next_wake_virtual forward.",
                self._max_iterations,
                len(still_active),
                result.ended_virtual.isoformat(),
                ", ".join(str(quote_id) for quote_id in still_active) or "none",
            )
        return result

    # -- the two reads ----------------------------------------------------

    def _next_wake(self, session: Session) -> datetime | None:
        """The earliest instant at which anything is owed a round.

        Not a second copy of
        :meth:`~titrate.orchestration.agent_run_repository.AgentRunRepository.due`
        — that answers "what is due *now*", which is the sweep's question. This
        answers "when does the world next do anything", which is the question a
        driver of virtual time has to ask and a production scheduler never does.
        """
        stmt = select(func.min(AgentRun.next_wake_virtual)).where(
            AgentRun.state == AgentRunState.ACTIVE.value,
            AgentRun.next_wake_virtual.is_not(None),
        )
        return session.execute(self._scoped(stmt)).scalar_one_or_none()

    def _active(self, session: Session) -> tuple[UUID, ...]:
        stmt = (
            select(AgentRun.quote_id)
            .where(AgentRun.state == AgentRunState.ACTIVE.value)
            .order_by(AgentRun.quote_id)
        )
        return tuple(session.execute(self._scoped(stmt)).scalars())

    def _scoped(self, stmt: Select[_Row]) -> Select[_Row]:
        if self._quote_ids is None:
            return stmt
        return stmt.where(AgentRun.quote_id.in_(list(self._quote_ids)))

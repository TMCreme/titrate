"""Persistence for ``agent_run`` — the loop's own state, spec §4.1.

Two conventions, both inherited from
:mod:`titrate.domain.repositories` and both load-bearing here:

**Every method takes an explicit session and none of them commits.** A round's
work — the decision event, the status change, the round increment — is one
atomic fact, and the caller is the only one who knows where its boundary is. The
methods ``flush()`` so a server-generated id or ``updated_at`` is readable, and
never further.

**The clock is injected, never read.** :meth:`AgentRunRepository.start_run` takes
a :class:`~titrate.infra.clock.Clock` and derives ``deadline_virtual`` from
``clock.now()``; :meth:`AgentRunRepository.set_next_wake` takes the instant
itself. Nothing in this module calls ``datetime.now`` —
``scripts/check_time_usage.py`` enforces that, and the reason is that the whole
time-budget mechanism is only demonstrable if virtual time can be
fast-forwarded (spec §6).

The repository is deliberately stateless: unlike
:class:`~titrate.domain.repositories.QuoteRepository`, which holds a clock
because almost every write it makes is timestamped, only one method here needs
one, and holding a clock the other six ignore would suggest they were on the
virtual timeline too.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.agent_run_model import AgentRun, AgentRunState
from titrate.domain.errors import DomainError, EntityNotFound, QuoteNotFound
from titrate.domain.models import Quote
from titrate.infra.clock import Clock
from titrate.infra.config import Settings

__all__ = ["AgentRunAlreadyStarted", "AgentRunNotFound", "AgentRunRepository"]


class AgentRunNotFound(EntityNotFound):
    entity = "agent_run"


class AgentRunAlreadyStarted(DomainError):  # noqa: N818 - it is a DomainError
    """A second run for a quotation that already has one.

    Raised before the insert rather than left to ``uq_agent_run_quote_id``: an
    ``IntegrityError`` poisons the surrounding transaction, so a caller that
    wanted to catch this and resume the existing run would have nothing left to
    write into. The existing run's id is carried on the exception for exactly
    that caller.
    """

    def __init__(self, quote_id: UUID, existing_run_id: UUID) -> None:
        self.quote_id = quote_id
        self.existing_run_id = existing_run_id
        super().__init__(
            f"quote {quote_id} already has agent_run {existing_run_id}; "
            "a quotation has one run, and its history lives in quote_event"
        )


def _require_aware(when: datetime, *, label: str) -> datetime:
    if when.tzinfo is None or when.tzinfo.utcoffset(when) is None:
        raise ValueError(f"{label} must be timezone-aware; got naive {when!r}")
    return when


class AgentRunRepository:
    """Reads and writes for ``agent_run``. One row per quote (spec §4.1)."""

    __slots__ = ()

    # -- reads ------------------------------------------------------------

    def get(self, session: Session, quote_id: UUID) -> AgentRun | None:
        """The quotation's run, or ``None`` if the loop never started on it."""
        stmt = select(AgentRun).where(AgentRun.quote_id == quote_id).limit(1)
        return session.execute(stmt).scalar_one_or_none()

    def require(self, session: Session, quote_id: UUID) -> AgentRun:
        """:meth:`get`, but a miss is an error rather than a ``None`` to check."""
        run = self.get(session, quote_id)
        if run is None:
            raise AgentRunNotFound(quote_id)
        return run

    def due(self, session: Session, *, now: datetime, limit: int | None = None) -> list[AgentRun]:
        """Active runs whose ``next_wake_virtual`` has arrived (spec §4.7).

        ``now`` is virtual time and is passed in rather than read, so the demo
        driver can fast-forward the world and have the sweep return the runs that
        would have woken during the skipped interval. A run with no
        ``next_wake_virtual`` is not due: ``NULL`` means nothing is scheduled.
        """
        _require_aware(now, label="now")
        stmt = (
            select(AgentRun)
            .where(
                AgentRun.state == AgentRunState.ACTIVE.value,
                AgentRun.next_wake_virtual.is_not(None),
                AgentRun.next_wake_virtual <= now,
            )
            .order_by(AgentRun.next_wake_virtual, AgentRun.id)
        )
        if limit is not None:
            if limit <= 0:
                raise ValueError(f"limit must be positive, got {limit}")
            stmt = stmt.limit(limit)
        return list(session.execute(stmt).scalars())

    # -- the one creation path --------------------------------------------

    def start_run(
        self,
        session: Session,
        quote_id: UUID,
        *,
        clock: Clock,
        settings: Settings,
    ) -> AgentRun:
        """Open the follow-up loop on a quotation.

        ``started_at_virtual`` is ``clock.now()`` and ``deadline_virtual`` is
        ``started + agent.time_budget_hours`` — both on the virtual clock, both
        from the injected one. The budget is read from settings rather than
        defaulted here so that a demo can shorten it without a code change, and
        it is *copied onto the row* rather than looked up per round: a run must
        keep the budget it was started under, or reconfiguring the service would
        silently move the deadline of every quotation already in flight.

        Raises :class:`~titrate.domain.errors.QuoteNotFound` for an unknown
        quotation and :class:`AgentRunAlreadyStarted` for one that already has a
        run.
        """
        if session.get(Quote, quote_id) is None:
            raise QuoteNotFound(quote_id)
        existing = self.get(session, quote_id)
        if existing is not None:
            raise AgentRunAlreadyStarted(quote_id, existing.id)

        started = _require_aware(clock.now(), label="clock.now()")
        run = AgentRun(
            quote_id=quote_id,
            round_no=0,
            rounds_budget=settings.agent.rounds_budget,
            started_at_virtual=started,
            deadline_virtual=started + timedelta(hours=settings.agent.time_budget_hours),
            # Nothing is scheduled until a round decides to chase. The executor
            # sets it to now + chase_interval when it does.
            next_wake_virtual=None,
            state=AgentRunState.ACTIVE.value,
            outstanding_fields={},
            last_action=None,
            consecutive_no_progress=0,
        )
        session.add(run)
        session.flush()
        return run

    # -- mutations, one fact each -----------------------------------------

    def increment_round(self, session: Session, quote_id: UUID) -> AgentRun:
        """One more chase has gone out. Spec §4.3 rule 4 compares this to the budget."""
        run = self.require(session, quote_id)
        run.round_no += 1
        session.flush()
        return run

    def set_state(self, session: Session, quote_id: UUID, state: AgentRunState | str) -> AgentRun:
        """Move the run to one of the four spec §4.1 states.

        No terminal-state guard, deliberately: spec §3.4 draws ``IN_REVIEW →
        ASSESSED``, so a reviewer's correction legitimately hands an escalated
        quotation back to the loop and its run returns to ``ACTIVE``. The
        vocabulary is guarded — an unknown state raises ``ValueError`` from the
        enum before anything is written — but the direction is not.
        """
        run = self.require(session, quote_id)
        run.state = AgentRunState(state).value
        session.flush()
        return run

    def set_next_wake(self, session: Session, quote_id: UUID, when: datetime | None) -> AgentRun:
        """Schedule (or clear) the scheduler's next entry into this run.

        ``when`` is virtual time and is computed by the caller from its own clock
        — typically ``clock.now() + agent.chase_interval_hours``. ``None`` clears
        the schedule, which is what a terminal action does.
        """
        run = self.require(session, quote_id)
        run.next_wake_virtual = None if when is None else _require_aware(when, label="next wake")
        session.flush()
        return run

    def record_no_progress(self, session: Session, quote_id: UUID) -> AgentRun:
        """A reply arrived and answered nothing new (spec §4.3 rule 6).

        Counts *consecutive* failures, so it is only ever paired with
        :meth:`reset_no_progress` — a supplier who answers one field after two
        empty replies has broken the streak, and the run is not out of patience.
        """
        run = self.require(session, quote_id)
        run.consecutive_no_progress += 1
        session.flush()
        return run

    def reset_no_progress(self, session: Session, quote_id: UUID) -> AgentRun:
        """Progress was made. The streak starts again from zero."""
        run = self.require(session, quote_id)
        run.consecutive_no_progress = 0
        session.flush()
        return run

    def set_outstanding_fields(
        self, session: Session, quote_id: UUID, outstanding: Mapping[int, Iterable[str]]
    ) -> AgentRun:
        """Record what the last decision was chasing, for the review UI.

        A *record*, not the source of truth: the state builder recomputes the set
        from the line rows on every wake, because a supplier's reply changes what
        is outstanding without anything writing here first. Keys become strings
        and values sorted lists, because that is what JSONB round-trips — an int
        key would come back as ``"1"`` anyway, and doing it here means one shape
        goes in and one shape comes out.
        """
        run = self.require(session, quote_id)
        run.outstanding_fields = {
            str(line_no): sorted(fields) for line_no, fields in outstanding.items()
        }
        session.flush()
        return run

    def set_last_action(self, session: Session, quote_id: UUID, action: str | None) -> AgentRun:
        """The verb of the last decision, for the operator's list view.

        The authoritative record of *why* is the ``quote_event`` row written
        before the action executed (spec §4.4 step 3); this column exists so a
        list of a hundred runs does not need a hundred trace queries to render.
        """
        run = self.require(session, quote_id)
        run.last_action = action
        session.flush()
        return run

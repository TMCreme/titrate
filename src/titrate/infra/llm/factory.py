"""Assemble the client stack from configuration.

``llm.mode`` is the only switch:

===========  ==============================================
``live``     talks to the provider
``record``   talks to the provider and writes fixtures
``replay``   reads fixtures, never opens a socket
===========  ==============================================

The provider SDK is imported lazily so that ``replay`` — the mode CI and the
evaluation harness run in — needs neither the package nor a key.

Both modes that can spend money are wrapped in the AGENT_CONTRACT §3.1 budget
guard; ``replay`` is not, because replay is free and touching the ledger from it
would make it look otherwise.

**``record`` mode replays before it records, and that is a money fix, not an
optimisation.** :class:`~titrate.infra.llm.recording.RecordingLLMClient` refuses
to overwrite an existing fixture ("first recording wins"), but it only learns the
fixture exists *after* the call has been dispatched and billed — so a re-run of a
recording script over a corpus that is already recorded used to pay full price
for every call and then throw every response away. That cost this project
**$0.212480** in Wave 6 before it was found: three ``extraction`` calls that
appear in the ledger against ninety fixture files none of which changed. A naive
``LLM__MODE=record`` pass over the training split would have re-bought all ninety
extractions at roughly $5.67 and taken Wave 8's holdout reserve with it.

:class:`ReplayThenRecordLLMClient` closes it by checking the fixture path before
dispatch, which makes ``record`` mean "record what is missing" — the thing every
recording script in ``scripts/`` had to reimplement by hand. Re-recording a
fixture that already exists is therefore not something this stack can do at all;
that is deliberate, and deleting the fixture is the way to ask for it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import BaseModel

from titrate.infra.config import Settings
from titrate.infra.llm.base import Effort, LLMClient, Purpose, StructuredResult, TextResult
from titrate.infra.llm.budget import budgeted
from titrate.infra.llm.errors import LLMError, ReplayMissError
from titrate.infra.llm.recording import RecordingLLMClient
from titrate.infra.llm.replay import ReplayLLMClient

__all__ = ["ReplayThenRecordLLMClient", "build_llm_client"]


class ReplayThenRecordLLMClient:
    """Serve a recorded fixture when there is one; dispatch and record when there is not.

    The whole class is the cache check that
    :class:`~titrate.infra.llm.recording.RecordingLLMClient` cannot do for
    itself: it wraps a *provider* client and so cannot see a fixture until it has
    already paid for the answer.

    A miss is detected by :class:`~titrate.infra.llm.errors.ReplayMissError` from
    the replay client rather than by an ``os.path.exists`` of our own, so "is this
    request already recorded" is answered by exactly the same hash-and-path
    computation replay itself uses. A second implementation of that lookup could
    disagree with the first, and the failure mode of disagreeing is spending
    money.
    """

    def __init__(self, *, replay: ReplayLLMClient, recorder: RecordingLLMClient) -> None:
        self._replay = replay
        self._recorder = recorder

    @property
    def fixtures_dir(self) -> Path:
        return self._recorder.fixtures_dir

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        try:
            return await self._replay.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )
        except ReplayMissError:
            return await self._recorder.structured(
                system=system, user=user, schema=schema, effort=effort, purpose=purpose
            )

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        try:
            return await self._replay.text(system=system, user=user, effort=effort, purpose=purpose)
        except ReplayMissError:
            return await self._recorder.text(
                system=system, user=user, effort=effort, purpose=purpose
            )


def build_llm_client(settings: Settings, *, fixtures_dir: Path | None = None) -> LLMClient:
    """Return the client stack ``settings.llm.mode`` asks for."""
    llm = settings.llm
    mode = llm.mode

    if mode == "replay":
        return ReplayLLMClient(settings=llm, fixtures_dir=fixtures_dir)

    if mode == "live":
        # Guarded too: a live call bills exactly the same real money a recorded
        # one does, and a ceiling with a hole in it is not a ceiling.
        return budgeted(_build_live(settings), settings=settings)

    if mode == "record":
        # Replay first: an already-recorded request must not be dispatched, or
        # re-running a recording script re-buys a corpus it already owns. See the
        # module docstring — this cost $0.212480 before it was found.
        #
        # Behind the cache, the guard goes INSIDE the recorder, so the order for
        # one *missing* call is check -> dispatch -> book -> write fixture. A
        # refused call therefore leaves no fixture behind to be mistaken for a
        # recorded one.
        return ReplayThenRecordLLMClient(
            replay=ReplayLLMClient(settings=llm, fixtures_dir=fixtures_dir),
            recorder=RecordingLLMClient(
                budgeted(_build_live(settings), settings=settings),
                settings=llm,
                fixtures_dir=fixtures_dir,
            ),
        )

    raise LLMError(f"unknown llm.mode: {mode!r} (expected live, record or replay)")


def _build_live(settings: Settings) -> LLMClient:
    if settings.llm.provider != "anthropic":
        raise LLMError(
            f"no adapter for llm.provider {settings.llm.provider!r}; only 'anthropic' exists"
        )
    # Imported here, not at module scope: importing the adapter pulls in the
    # anthropic SDK, and replay-mode consumers must not need it.
    from titrate.infra.llm.anthropic_adapter import AnthropicLLMClient

    return AnthropicLLMClient(settings=settings.llm)

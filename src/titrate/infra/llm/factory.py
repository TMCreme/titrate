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
"""

from __future__ import annotations

from pathlib import Path

from titrate.infra.config import Settings
from titrate.infra.llm.base import LLMClient
from titrate.infra.llm.budget import budgeted
from titrate.infra.llm.errors import LLMError
from titrate.infra.llm.recording import RecordingLLMClient
from titrate.infra.llm.replay import ReplayLLMClient

__all__ = ["build_llm_client"]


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
        # The guard goes INSIDE the recorder, so the order for one call is
        # check -> dispatch -> book -> write fixture. A refused call therefore
        # leaves no fixture behind to be mistaken for a recorded one.
        return RecordingLLMClient(
            budgeted(_build_live(settings), settings=settings),
            settings=llm,
            fixtures_dir=fixtures_dir,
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

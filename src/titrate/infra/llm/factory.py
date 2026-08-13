"""Assemble the client stack from configuration.

``llm.mode`` is the only switch:

===========  ==============================================
``live``     talks to the provider
``record``   talks to the provider and writes fixtures
``replay``   reads fixtures, never opens a socket
===========  ==============================================

The provider SDK is imported lazily so that ``replay`` — the mode CI and the
evaluation harness run in — needs neither the package nor a key.
"""

from __future__ import annotations

from pathlib import Path

from titrate.infra.config import Settings
from titrate.infra.llm.base import LLMClient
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
        return _build_live(settings)

    if mode == "record":
        return RecordingLLMClient(_build_live(settings), settings=llm, fixtures_dir=fixtures_dir)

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

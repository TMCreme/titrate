"""Replay client — zero network, so CI and the eval harness are free and exact.

Looks a request up by hash and reconstructs the result. A miss is an error, never
a live call: the whole point is that a test suite cannot reach the provider.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ValidationError

from titrate.infra.config import LLMSettings
from titrate.infra.llm.base import (
    Effort,
    Purpose,
    StructuredResult,
    TextResult,
    model_call_from_dict,
    resolve_model_and_effort,
)
from titrate.infra.llm.errors import ReplayMissError, SchemaValidationError
from titrate.infra.llm.hashing import request_hash
from titrate.infra.llm.recording import fixture_path

__all__ = ["ReplayLLMClient"]


class ReplayLLMClient:
    """Serves recorded fixtures. Makes no network call under any circumstance."""

    def __init__(
        self,
        *,
        settings: LLMSettings,
        fixtures_dir: Path | None = None,
    ) -> None:
        self._settings = settings
        self._fixtures_dir = Path(fixtures_dir) if fixtures_dir else Path(settings.fixtures_dir)

    @property
    def fixtures_dir(self) -> Path:
        return self._fixtures_dir

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        model_id, resolved_effort = resolve_model_and_effort(self._settings, purpose, effort)
        digest = request_hash(
            "structured", system, user, schema.__name__, resolved_effort, model_id
        )
        document = self._load(digest=digest, purpose=purpose, user=user)
        payload = document["response"]["value"]
        try:
            value = schema.model_validate(payload)
        except ValidationError as exc:
            raise SchemaValidationError(
                f"recorded fixture {digest} does not satisfy {schema.__name__}: {exc}"
            ) from exc
        call = model_call_from_dict(document["response"]["call"])
        return StructuredResult(value=value, call=call)

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        model_id, resolved_effort = resolve_model_and_effort(self._settings, purpose, effort)
        digest = request_hash("text", system, user, None, resolved_effort, model_id)
        document = self._load(digest=digest, purpose=purpose, user=user)
        return TextResult(
            value=str(document["response"]["value"]),
            call=model_call_from_dict(document["response"]["call"]),
        )

    def _load(self, *, digest: str, purpose: Purpose, user: str) -> dict[str, Any]:
        path = fixture_path(self._fixtures_dir, purpose, digest)
        if not path.is_file():
            raise ReplayMissError(
                request_hash=digest,
                purpose=purpose,
                user=user,
                fixture_path=str(path),
            )
        loaded: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
        return loaded

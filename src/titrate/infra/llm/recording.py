"""Recording decorator — development runs pay for CI's fixtures once.

Wraps any :class:`LLMClient`, delegates, and writes the request, the raw
response, the parsed value and the :class:`ModelCall` to
``{fixtures_dir}/{purpose}/{hash}.json``.

**First recording wins.** An existing fixture is never overwritten, so a
committed fixture set is stable: re-running the recorder after a model update
does not silently move every number in the evaluation baseline.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from titrate.infra.config import LLMSettings
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    RawCapturingLLMClient,
    StructuredResult,
    TextResult,
    model_call_to_dict,
    resolve_model_and_effort,
)
from titrate.infra.llm.hashing import request_hash

__all__ = ["RecordingLLMClient", "fixture_path"]


def fixture_path(fixtures_dir: Path, purpose: str, digest: str) -> Path:
    return Path(fixtures_dir) / purpose / f"{digest}.json"


class RecordingLLMClient:
    """Pass-through :class:`LLMClient` that persists what it saw."""

    def __init__(
        self,
        inner: LLMClient,
        *,
        settings: LLMSettings,
        fixtures_dir: Path | None = None,
    ) -> None:
        self._inner = inner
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
        raw: dict[str, Any] | None = None
        if isinstance(self._inner, RawCapturingLLMClient):
            result, raw = await self._inner.structured_with_raw(
                system=system, user=user, schema=schema, effort=resolved_effort, purpose=purpose
            )
        else:
            result = await self._inner.structured(
                system=system, user=user, schema=schema, effort=resolved_effort, purpose=purpose
            )
        digest = request_hash(
            "structured", system, user, schema.__name__, resolved_effort, model_id
        )
        self._write(
            digest=digest,
            method="structured",
            purpose=purpose,
            system=system,
            user=user,
            schema_name=schema.__name__,
            effort=resolved_effort,
            model_id=model_id,
            value=result.value.model_dump(mode="json"),
            raw=raw,
            call=result.call,
        )
        return result

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        model_id, resolved_effort = resolve_model_and_effort(self._settings, purpose, effort)
        raw: dict[str, Any] | None = None
        if isinstance(self._inner, RawCapturingLLMClient):
            result, raw = await self._inner.text_with_raw(
                system=system, user=user, effort=resolved_effort, purpose=purpose
            )
        else:
            result = await self._inner.text(
                system=system, user=user, effort=resolved_effort, purpose=purpose
            )
        digest = request_hash("text", system, user, None, resolved_effort, model_id)
        self._write(
            digest=digest,
            method="text",
            purpose=purpose,
            system=system,
            user=user,
            schema_name=None,
            effort=resolved_effort,
            model_id=model_id,
            value=result.value,
            raw=raw,
            call=result.call,
        )
        return result

    def _write(
        self,
        *,
        digest: str,
        method: str,
        purpose: Purpose,
        system: str,
        user: str,
        schema_name: str | None,
        effort: Effort,
        model_id: str,
        value: Any,
        raw: dict[str, Any] | None,
        call: ModelCall,
    ) -> None:
        path = fixture_path(self._fixtures_dir, purpose, digest)
        if path.exists():
            return
        document = {
            "hash": digest,
            "request": {
                "method": method,
                "purpose": purpose,
                "system": system,
                "user": user,
                "schema_name": schema_name,
                "effort": effort,
                "model_id": model_id,
            },
            "response": {"value": value, "raw": raw, "call": model_call_to_dict(call)},
        }
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            # "x" rather than "w": two recorders racing on the same request both
            # produce a valid fixture, and whichever lost simply keeps its result.
            with path.open("x", encoding="utf-8") as handle:
                json.dump(document, handle, indent=2, ensure_ascii=False, sort_keys=True)
                handle.write("\n")
        except FileExistsError:
            return

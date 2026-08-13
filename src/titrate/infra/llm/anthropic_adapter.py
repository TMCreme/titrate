"""The live Anthropic adapter.

**This is the only module in the project permitted to import the ``anthropic``
SDK.** Everything else depends on :class:`~titrate.infra.llm.base.LLMClient`.

Request shape follows AGENT_CONTRACT §3. Four parameters are never sent because
all four are HTTP 400 on ``claude-opus-5``: ``temperature``, ``top_p``, ``top_k``
and ``budget_tokens``. Neither is a trailing assistant-turn prefill.
"""

from __future__ import annotations

import time
from typing import Any

from anthropic import AsyncAnthropic
from pydantic import BaseModel

from titrate.infra.config import LLMSettings
from titrate.infra.llm.base import (
    Effort,
    ModelCall,
    Purpose,
    StructuredResult,
    TextResult,
    resolve_model_and_effort,
)
from titrate.infra.llm.errors import LLMError, LLMRefusal, SchemaValidationError
from titrate.infra.llm.pricing import compute_cost

__all__ = ["EFFORT_UNSUPPORTED_MODELS", "AnthropicLLMClient", "output_config_for"]

#: Models that reject ``output_config={"effort": ...}`` outright. Effort arrived
#: with the Opus 4.5 generation and is supported from there onward; sending it to
#: Haiku 4.5 or Sonnet 4.5 is an HTTP 400, not a no-op.
#:
#: This matters because ``config/default.yaml`` routes ``generation`` and
#: ``simulation`` to ``claude-haiku-4-5`` as a deliberate budget decision
#: (AGENT_CONTRACT §3), and both of those purposes carry a configured effort. An
#: unconditional ``output_config`` would 400 on *every* call of a recording pass
#: — 120 quotes' worth — for a parameter that model has no way to honour. The
#: effort still resolves and is still hashed into the fixture key; it is only
#: withheld from the wire, which is the honest reading of "this model does not
#: have this control".
EFFORT_UNSUPPORTED_MODELS: frozenset[str] = frozenset(
    {
        "claude-haiku-4-5",
        "claude-sonnet-4-5",
    }
)


def output_config_for(model_id: str, effort: Effort) -> dict[str, Any] | None:
    """``output_config`` for this model, or ``None`` when it accepts no effort."""
    if model_id in EFFORT_UNSUPPORTED_MODELS:
        return None
    return {"effort": effort}


class AnthropicLLMClient:
    """Live :class:`LLMClient` against the Anthropic Messages API."""

    def __init__(
        self,
        *,
        settings: LLMSettings,
        client: AsyncAnthropic | None = None,
    ) -> None:
        self._settings = settings
        self._client = client if client is not None else _build_client(settings)

    # -- LLMClient -----------------------------------------------------------

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        result, _ = await self.structured_with_raw(
            system=system, user=user, schema=schema, effort=effort, purpose=purpose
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
        result, _ = await self.text_with_raw(
            system=system, user=user, effort=effort, purpose=purpose
        )
        return result

    # -- RawCapturingLLMClient ----------------------------------------------

    async def structured_with_raw(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[StructuredResult[Any], dict[str, Any]]:
        model_id, resolved_effort = resolve_model_and_effort(self._settings, purpose, effort)
        output_config = output_config_for(model_id, resolved_effort)
        extra: dict[str, Any] = {} if output_config is None else {"output_config": output_config}

        started = time.perf_counter()
        response = await self._client.messages.parse(
            model=model_id,
            max_tokens=self._settings.max_tokens,
            output_format=schema,
            system=system,
            messages=[{"role": "user", "content": user}],
            **extra,
        )
        latency_ms = _elapsed_ms(started)

        _raise_on_refusal(response, purpose=purpose, model_id=model_id)

        value = getattr(response, "parsed_output", None)
        if value is None:
            raise SchemaValidationError(
                f"{model_id} returned no parseable {schema.__name__} for purpose "
                f"{purpose!r} (stop_reason={getattr(response, 'stop_reason', None)!r})"
            )

        call = _model_call(response, model_id=model_id, purpose=purpose, latency_ms=latency_ms)
        return StructuredResult(value=value, call=call), _raw_payload(response)

    async def text_with_raw(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[TextResult, dict[str, Any]]:
        model_id, resolved_effort = resolve_model_and_effort(self._settings, purpose, effort)
        output_config = output_config_for(model_id, resolved_effort)
        extra: dict[str, Any] = {} if output_config is None else {"output_config": output_config}

        started = time.perf_counter()
        response = await self._client.messages.create(
            model=model_id,
            max_tokens=self._settings.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            **extra,
        )
        latency_ms = _elapsed_ms(started)

        _raise_on_refusal(response, purpose=purpose, model_id=model_id)

        call = _model_call(response, model_id=model_id, purpose=purpose, latency_ms=latency_ms)
        return TextResult(value=_join_text(response), call=call), _raw_payload(response)


def _build_client(settings: LLMSettings) -> AsyncAnthropic:
    if settings.api_key is None:
        raise LLMError(
            "cannot build a live Anthropic client without llm.api_key "
            "(set ANTHROPIC_API_KEY); use llm.mode=replay to run offline"
        )
    return AsyncAnthropic(api_key=settings.api_key.get_secret_value())


def _elapsed_ms(started: float) -> int:
    # perf_counter, not the wall clock: this measures a duration, so the injected
    # Clock (seam I1) has nothing to say about it and CI's time-usage lint agrees.
    return int((time.perf_counter() - started) * 1000)


def _raise_on_refusal(response: object, *, purpose: Purpose, model_id: str) -> None:
    """Check ``stop_reason`` before anything touches ``content``."""
    if getattr(response, "stop_reason", None) != "refusal":
        return
    details = getattr(response, "stop_details", None)
    raise LLMRefusal(
        purpose=purpose,
        model_id=model_id,
        category=getattr(details, "category", None),
        explanation=getattr(details, "explanation", None),
    )


def _usage_int(usage: object, name: str) -> int:
    value = getattr(usage, name, None)
    return int(value) if value else 0


def _model_call(response: object, *, model_id: str, purpose: Purpose, latency_ms: int) -> ModelCall:
    usage = getattr(response, "usage", None)
    prompt_tokens = _usage_int(usage, "input_tokens")
    completion_tokens = _usage_int(usage, "output_tokens")
    cache_read_tokens = _usage_int(usage, "cache_read_input_tokens")
    cache_creation_tokens = _usage_int(usage, "cache_creation_input_tokens")
    return ModelCall(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read_tokens=cache_read_tokens,
        cache_creation_tokens=cache_creation_tokens,
        cost_usd=compute_cost(
            model_id,
            prompt_tokens,
            completion_tokens,
            cache_read_tokens,
            cache_creation_tokens,
        ),
        latency_ms=latency_ms,
        model_id=model_id,
        purpose=purpose,
    )


def _join_text(response: object) -> str:
    blocks = getattr(response, "content", None) or []
    return "".join(
        str(getattr(block, "text", ""))
        for block in blocks
        if getattr(block, "type", None) == "text"
    )


def _raw_payload(response: object) -> dict[str, Any]:
    """Best-effort JSON view of the provider response, for the fixture store."""
    dump = getattr(response, "model_dump", None)
    if callable(dump):
        try:
            payload = dump(mode="json")
        except Exception:  # noqa: BLE001 - a fixture must never fail a live call
            payload = None
        if isinstance(payload, dict):
            return payload
    return {"repr": repr(response)}

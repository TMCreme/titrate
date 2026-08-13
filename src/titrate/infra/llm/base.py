"""Integration seam I2 — the model interface every call in the project goes through.

There is no ``temperature`` parameter anywhere in this codebase. ``temperature``,
``top_p`` and ``top_k`` are HTTP 400 on ``claude-opus-5``; the determinism the
spec wanted from a zero temperature comes from ``effort`` plus the record/replay
layer (AGENT_CONTRACT §2 I2).

Every result carries a fully populated :class:`ModelCall`, because per-stage cost
attribution (spec §10.2) is only possible if the cost is captured at the point of
the call rather than reconstructed later.
"""

from __future__ import annotations

from dataclasses import dataclass
from decimal import Decimal
from typing import Any, Generic, Literal, Protocol, TypeVar, runtime_checkable

from pydantic import BaseModel

from titrate.infra.config import LLMSettings

__all__ = [
    "Effort",
    "LLMClient",
    "ModelCall",
    "Purpose",
    "RawCapturingLLMClient",
    "StructuredResult",
    "TextResult",
    "model_call_from_dict",
    "model_call_to_dict",
    "resolve_model_and_effort",
]

Purpose = Literal[
    "extraction",
    "extraction_repair",
    "adjudication",
    "consensus",
    "drafting",
    "simulation",
    "generation",
]

Effort = Literal["low", "medium", "high", "xhigh", "max"]

T = TypeVar("T", bound=BaseModel)


@dataclass(frozen=True)
class ModelCall:
    """Everything the trace store needs about one provider round trip."""

    prompt_tokens: int
    completion_tokens: int
    cache_read_tokens: int
    cache_creation_tokens: int
    cost_usd: Decimal
    latency_ms: int
    model_id: str
    purpose: Purpose


@dataclass(frozen=True)
class StructuredResult(Generic[T]):
    value: T
    call: ModelCall


@dataclass(frozen=True)
class TextResult:
    value: str
    call: ModelCall


@runtime_checkable
class LLMClient(Protocol):
    """The one interface. No provider SDK is imported outside its adapter."""

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]: ...

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort = "low",
        purpose: Purpose,
    ) -> TextResult: ...


@runtime_checkable
class RawCapturingLLMClient(Protocol):
    """Optional capability: hand back the provider payload alongside the result.

    :class:`~titrate.infra.llm.recording.RecordingLLMClient` uses this to store a
    genuine response body in the fixture rather than a reconstruction. Clients
    that cannot produce one (a fake, a replay client) simply do not implement it.
    """

    async def structured_with_raw(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[StructuredResult[Any], dict[str, Any]]: ...

    async def text_with_raw(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[TextResult, dict[str, Any]]: ...


def resolve_model_and_effort(
    settings: LLMSettings, purpose: Purpose, effort: Effort | None
) -> tuple[str, Effort]:
    """Resolve the model id and effort actually used for ``purpose``.

    ``effort=None`` means "whatever ``llm.effort.<purpose>`` says", which is what
    makes swapping a purpose's effort a one-line YAML edit (AGENT_CONTRACT §3).
    An explicit value always wins, so a caller can override per call site.

    Every layer that computes a request hash resolves through here, so a record
    and its replay agree on the two fields the hash depends on.
    """
    model_id = settings.model_for(purpose)
    resolved: Effort = effort if effort is not None else _as_effort(settings.effort_for(purpose))
    return model_id, resolved


def _as_effort(value: str) -> Effort:
    # LLMSettings already rejects anything outside this set; the narrowing exists
    # so the literal type survives the trip through the config's ``dict[str, str]``.
    if value not in ("low", "medium", "high", "xhigh", "max"):  # pragma: no cover - validated
        raise ValueError(f"invalid effort level: {value!r}")
    return value  # type: ignore[return-value]


def model_call_to_dict(call: ModelCall) -> dict[str, Any]:
    """Serialise a :class:`ModelCall` for a fixture. Cost stays a string."""
    return {
        "prompt_tokens": call.prompt_tokens,
        "completion_tokens": call.completion_tokens,
        "cache_read_tokens": call.cache_read_tokens,
        "cache_creation_tokens": call.cache_creation_tokens,
        # str(), not float(): a JSON number would silently re-enter as binary
        # floating point and stop comparing equal to the recorded Decimal.
        "cost_usd": str(call.cost_usd),
        "latency_ms": call.latency_ms,
        "model_id": call.model_id,
        "purpose": call.purpose,
    }


def model_call_from_dict(payload: dict[str, Any]) -> ModelCall:
    return ModelCall(
        prompt_tokens=int(payload["prompt_tokens"]),
        completion_tokens=int(payload["completion_tokens"]),
        cache_read_tokens=int(payload["cache_read_tokens"]),
        cache_creation_tokens=int(payload["cache_creation_tokens"]),
        cost_usd=Decimal(str(payload["cost_usd"])),
        latency_ms=int(payload["latency_ms"]),
        model_id=str(payload["model_id"]),
        purpose=payload["purpose"],
    )

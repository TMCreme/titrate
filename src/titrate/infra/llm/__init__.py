"""Model access — integration seam I2.

``from titrate.infra.llm import LLMClient, build_llm_client`` is the whole public
surface for callers. The Anthropic SDK lives behind ``anthropic_adapter`` and is
imported nowhere else.
"""

from __future__ import annotations

from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    RawCapturingLLMClient,
    StructuredResult,
    TextResult,
    model_call_from_dict,
    model_call_to_dict,
    resolve_model_and_effort,
)
from titrate.infra.llm.errors import (
    LLMError,
    LLMRefusal,
    ReplayMissError,
    SchemaValidationError,
    UnknownModelError,
)
from titrate.infra.llm.factory import build_llm_client
from titrate.infra.llm.hashing import normalise_text, request_hash
from titrate.infra.llm.pricing import PRICING, ModelPricing, compute_cost, known_models
from titrate.infra.llm.recording import RecordingLLMClient, fixture_path
from titrate.infra.llm.replay import ReplayLLMClient

__all__ = [
    "PRICING",
    "Effort",
    "LLMClient",
    "LLMError",
    "LLMRefusal",
    "ModelCall",
    "ModelPricing",
    "Purpose",
    "RawCapturingLLMClient",
    "RecordingLLMClient",
    "ReplayLLMClient",
    "ReplayMissError",
    "SchemaValidationError",
    "StructuredResult",
    "TextResult",
    "UnknownModelError",
    "build_llm_client",
    "compute_cost",
    "fixture_path",
    "known_models",
    "model_call_from_dict",
    "model_call_to_dict",
    "normalise_text",
    "request_hash",
    "resolve_model_and_effort",
]

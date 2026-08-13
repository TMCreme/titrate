"""Typed failures for the model seam.

Every one of these is something a caller can reasonably branch on. A provider
transport error is deliberately *not* wrapped: an ``httpx`` timeout means the
network is broken and the traceback should say so.
"""

from __future__ import annotations

__all__ = [
    "LLMError",
    "LLMRefusal",
    "ReplayMissError",
    "SchemaValidationError",
    "UnknownModelError",
]


class LLMError(RuntimeError):
    """Base class for every failure raised by ``infra.llm``."""


class SchemaValidationError(LLMError):
    """The provider returned content that does not satisfy the requested schema.

    Raised when structured output comes back absent or unparseable. The
    extraction layer's single repair retry (spec §2.1) keys off this type.
    """


class ReplayMissError(LLMError):
    """No recorded fixture exists for a request made in replay mode.

    Carries the hash, the purpose and a prefix of the user prompt so a developer
    can see exactly which call was never recorded without re-running live.
    """

    #: How much of the user prompt the message quotes back.
    PROMPT_PREVIEW_CHARS = 200

    def __init__(
        self,
        *,
        request_hash: str,
        purpose: str,
        user: str,
        fixture_path: str | None = None,
    ) -> None:
        self.request_hash = request_hash
        self.purpose = purpose
        self.user = user
        self.fixture_path = fixture_path
        preview = user[: self.PROMPT_PREVIEW_CHARS]
        if len(user) > self.PROMPT_PREVIEW_CHARS:
            preview += "..."
        location = f" (expected at {fixture_path})" if fixture_path else ""
        super().__init__(
            f"replay miss: no fixture for hash {request_hash} "
            f"with purpose {purpose!r}{location}; user prompt began: {preview!r}"
        )


class LLMRefusal(LLMError):  # noqa: N818 - named by AGENT_CONTRACT §3; it is an LLMError
    """The provider declined the request (``stop_reason == "refusal"``).

    A pharmaceutical corpus can trip a safety classifier, and reading
    ``content[0]`` on a refusal produces an IndexError that explains nothing.
    """

    def __init__(
        self,
        *,
        purpose: str,
        model_id: str,
        category: str | None = None,
        explanation: str | None = None,
    ) -> None:
        self.purpose = purpose
        self.model_id = model_id
        self.category = category
        self.explanation = explanation
        detail = f" category={category!r}" if category else ""
        because = f": {explanation}" if explanation else ""
        super().__init__(f"{model_id} refused the {purpose!r} request{detail}{because}")


class UnknownModelError(LLMError):
    """A cost was requested for a model that is not in the pricing table.

    Deliberately loud: a silent zero would understate cost-per-quote (spec
    §10.2), which is one of the numbers the project exists to report.
    """

    def __init__(self, model_id: str, known: tuple[str, ...]) -> None:
        self.model_id = model_id
        self.known = known
        super().__init__(f"no pricing for model {model_id!r}; known models: {', '.join(known)}")

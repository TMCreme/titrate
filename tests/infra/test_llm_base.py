"""Seam I2: the protocol, the result types, and the guard against live calls."""

from __future__ import annotations

import dataclasses
from decimal import Decimal
from pathlib import Path
from typing import Any, cast

import pytest
from pydantic import BaseModel

from titrate.infra.config import ConfigurationError, Settings, load_settings
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    StructuredResult,
    TextResult,
    model_call_from_dict,
    model_call_to_dict,
    resolve_model_and_effort,
)
from titrate.infra.llm.factory import build_llm_client
from titrate.infra.llm.hashing import request_hash
from titrate.infra.llm.replay import ReplayLLMClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"


class Extracted(BaseModel):
    inn: str
    quantity: int


class FakeLLMClient:
    """A hand-written client. Nothing here inherits from anything in infra.llm."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, Purpose, Effort]] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        self.calls.append(("structured", purpose, effort))
        return StructuredResult(
            value=schema.model_validate({"inn": "amoxicillin", "quantity": 500}),
            call=_call(purpose),
        )

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort = "low",
        purpose: Purpose,
    ) -> TextResult:
        self.calls.append(("text", purpose, effort))
        return TextResult(value="Dear supplier,", call=_call(purpose))


def _call(purpose: Purpose) -> ModelCall:
    return ModelCall(
        prompt_tokens=120,
        completion_tokens=40,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal("0.001600"),
        latency_ms=42,
        model_id="claude-opus-5",
        purpose=purpose,
    )


def _settings(**overrides: Any) -> Settings:
    base: dict[str, Any] = {
        "database": {"url": "postgresql+psycopg://u:p@localhost:5432/t"},
        "llm": {"mode": "replay"},
    }
    base.update(overrides)
    return load_settings(config_file=None, **base)


def test_hand_written_fake_satisfies_the_protocol_structurally() -> None:
    fake = FakeLLMClient()
    assert isinstance(fake, LLMClient)

    def accepts(client: LLMClient) -> LLMClient:  # static structural check
        return client

    assert accepts(fake) is fake


async def test_fake_round_trips_both_methods() -> None:
    fake = FakeLLMClient()
    structured = await fake.structured(system="s", user="u", schema=Extracted, purpose="extraction")
    assert structured.value.inn == "amoxicillin"
    assert structured.call.model_id == "claude-opus-5"

    text = await fake.text(system="s", user="u", purpose="drafting")
    assert text.value.startswith("Dear supplier")
    assert fake.calls == [
        ("structured", "extraction", "low"),
        ("text", "drafting", "low"),
    ]


def test_model_call_is_frozen() -> None:
    call = _call("extraction")
    with pytest.raises(dataclasses.FrozenInstanceError):
        call.cost_usd = Decimal("9")  # type: ignore[misc]


def test_results_are_frozen() -> None:
    result = TextResult(value="x", call=_call("drafting"))
    with pytest.raises(dataclasses.FrozenInstanceError):
        result.value = "y"  # type: ignore[misc]


def test_model_call_carries_both_cache_counters() -> None:
    fields = {f.name for f in dataclasses.fields(ModelCall)}
    assert {"cache_read_tokens", "cache_creation_tokens"} <= fields


def test_model_call_serialisation_round_trips_exactly() -> None:
    call = ModelCall(
        prompt_tokens=1,
        completion_tokens=2,
        cache_read_tokens=3,
        cache_creation_tokens=4,
        cost_usd=Decimal("0.123456"),
        latency_ms=5,
        model_id="claude-sonnet-5",
        purpose="consensus",
    )
    restored = model_call_from_dict(model_call_to_dict(call))
    assert restored == call
    assert isinstance(restored.cost_usd, Decimal)


def test_effort_resolves_from_config_when_the_caller_does_not_care() -> None:
    settings = _settings()
    assert resolve_model_and_effort(settings.llm, "extraction", None) == ("claude-opus-5", "low")
    # Consensus is the independent second look: medium against extraction's low.
    assert resolve_model_and_effort(settings.llm, "consensus", None) == ("claude-opus-5", "medium")


def test_explicit_effort_overrides_the_configured_default() -> None:
    settings = _settings()
    _, effort = resolve_model_and_effort(settings.llm, "extraction", "max")
    assert effort == "max"


def test_model_is_a_one_line_yaml_edit_per_purpose() -> None:
    settings = _settings(llm={"mode": "replay", "models": {"drafting": "claude-haiku-4-5"}})
    assert resolve_model_and_effort(settings.llm, "drafting", None)[0] == "claude-haiku-4-5"
    assert resolve_model_and_effort(settings.llm, "extraction", None)[0] == "claude-opus-5"


# -- guards: a live call must be impossible from the suite ---------------------


def test_factory_in_replay_mode_yields_the_replay_client() -> None:
    client = build_llm_client(_settings())
    assert isinstance(client, ReplayLLMClient)
    assert isinstance(client, LLMClient)


def test_the_suite_is_pinned_to_replay(settings: Settings) -> None:
    # The conftest fixture forces it; asserting it here means a future change to
    # config precedence fails this test rather than silently billing a CI run.
    assert settings.llm.mode == "replay"
    assert isinstance(build_llm_client(settings), ReplayLLMClient)


def test_live_mode_without_a_key_fails_at_configuration_time() -> None:
    with pytest.raises(ConfigurationError, match="llm.api_key"):
        _settings(llm={"mode": "live", "api_key": None}, anthropic_api_key=None)


# -- the live adapter, driven against a stubbed SDK ---------------------------


class _StubUsage:
    def __init__(
        self,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cache_read_input_tokens: int = 0,
        cache_creation_input_tokens: int = 0,
    ) -> None:
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.cache_read_input_tokens = cache_read_input_tokens
        self.cache_creation_input_tokens = cache_creation_input_tokens


class _StubDetails:
    def __init__(self, category: str, explanation: str) -> None:
        self.category = category
        self.explanation = explanation


class _StubTextBlock:
    def __init__(self, text: str, block_type: str = "text") -> None:
        self.type = block_type
        self.text = text


class _StubResponse:
    """Explodes if anything reads ``content`` on a refusal."""

    def __init__(
        self,
        *,
        stop_reason: str = "end_turn",
        stop_details: _StubDetails | None = None,
        usage: _StubUsage | None = None,
        parsed_output: Any = None,
        content: list[_StubTextBlock] | None = None,
    ) -> None:
        self.stop_reason = stop_reason
        self.stop_details = stop_details
        self.usage = usage or _StubUsage()
        self.parsed_output = parsed_output
        self._content = content or []

    @property
    def content(self) -> list[_StubTextBlock]:
        if self.stop_reason == "refusal":
            raise AssertionError("content was read on a refusal")
        return self._content

    def model_dump(self, mode: str = "python") -> dict[str, Any]:
        return {"stop_reason": self.stop_reason, "mode": mode}


class _StubMessages:
    def __init__(self, response: _StubResponse) -> None:
        self.response = response
        self.parse_kwargs: list[dict[str, Any]] = []
        self.create_kwargs: list[dict[str, Any]] = []

    async def parse(self, **kwargs: Any) -> _StubResponse:
        self.parse_kwargs.append(kwargs)
        return self.response

    async def create(self, **kwargs: Any) -> _StubResponse:
        self.create_kwargs.append(kwargs)
        return self.response


class _StubAnthropic:
    def __init__(self, response: _StubResponse) -> None:
        self.messages = _StubMessages(response)


def _adapter(response: _StubResponse) -> tuple[Any, _StubMessages]:
    from titrate.infra.llm.anthropic_adapter import AnthropicLLMClient

    sdk = _StubAnthropic(response)
    client = AnthropicLLMClient(settings=_settings().llm, client=cast("Any", sdk))
    return client, sdk.messages


async def test_adapter_populates_every_model_call_field() -> None:
    response = _StubResponse(
        usage=_StubUsage(
            input_tokens=10_000,
            output_tokens=2_000,
            cache_read_input_tokens=40_000,
            cache_creation_input_tokens=8_000,
        ),
        parsed_output=Extracted(inn="amoxicillin", quantity=500),
    )
    client, _ = _adapter(response)
    result = await client.structured(system="s", user="u", schema=Extracted, purpose="extraction")

    call = result.call
    assert call.prompt_tokens == 10_000
    assert call.completion_tokens == 2_000
    assert call.cache_read_tokens == 40_000
    assert call.cache_creation_tokens == 8_000
    assert call.cost_usd == Decimal("0.170000")
    assert call.model_id == "claude-opus-5"
    assert call.purpose == "extraction"
    assert call.latency_ms >= 0


async def test_adapter_sends_the_documented_request_shape() -> None:
    response = _StubResponse(parsed_output=Extracted(inn="x", quantity=1))
    client, messages = _adapter(response)
    await client.structured(system="sys", user="usr", schema=Extracted, purpose="consensus")

    (kwargs,) = messages.parse_kwargs
    assert kwargs["model"] == "claude-opus-5"
    assert kwargs["max_tokens"] == 16000
    assert kwargs["output_format"] is Extracted
    # Effort, not temperature — and consensus resolves to medium from config.
    assert kwargs["output_config"] == {"effort": "medium"}
    assert kwargs["system"] == "sys"
    assert kwargs["messages"] == [{"role": "user", "content": "usr"}]
    # No trailing assistant prefill, and none of the four 400-inducing parameters.
    assert kwargs["messages"][-1]["role"] == "user"
    assert not {"temperature", "top_p", "top_k", "budget_tokens"} & set(kwargs)


async def test_adapter_omits_effort_for_a_model_that_rejects_it() -> None:
    """``output_config.effort`` is an HTTP 400 on Haiku 4.5, not a no-op.

    ``generation`` and ``simulation`` are routed to ``claude-haiku-4-5`` as a
    budget decision (AGENT_CONTRACT §3), so an unconditional ``output_config``
    would fail every call of a recording pass rather than one of them. The
    effort still resolves — it is part of the fixture key — and is only withheld
    from the wire.
    """
    from titrate.infra.llm.anthropic_adapter import EFFORT_UNSUPPORTED_MODELS

    response = _StubResponse(content=[_StubTextBlock("prose")])
    client, messages = _adapter(response)
    await client.text(system="sys", user="usr", purpose="generation")

    (kwargs,) = messages.create_kwargs
    assert kwargs["model"] == "claude-haiku-4-5"
    assert kwargs["model"] in EFFORT_UNSUPPORTED_MODELS
    assert "output_config" not in kwargs

    # ...and the same call to an effort-capable model still carries it, so the
    # test above is about the model rather than about the parameter being dropped.
    capable, capable_messages = _adapter(_StubResponse(content=[_StubTextBlock("draft")]))
    await capable.text(system="sys", user="usr", purpose="drafting")
    (capable_kwargs,) = capable_messages.create_kwargs
    # Assert the property, not the name: which model serves `drafting` is a
    # budget decision that has already moved once (Opus -> Sonnet). What must
    # hold is that an effort-capable model still receives the parameter.
    assert capable_kwargs["model"] not in EFFORT_UNSUPPORTED_MODELS
    assert capable_kwargs["output_config"] == {"effort": "low"}


async def test_adapter_checks_stop_reason_before_reading_content() -> None:
    from titrate.infra.llm.errors import LLMRefusal

    response = _StubResponse(
        stop_reason="refusal",
        stop_details=_StubDetails(category="bio", explanation="declined"),
        content=[_StubTextBlock("should never be read")],
    )
    client, _ = _adapter(response)

    with pytest.raises(LLMRefusal) as excinfo:
        await client.text(system="s", user="u", purpose="drafting")

    assert excinfo.value.category == "bio"
    assert "drafting" in str(excinfo.value)


async def test_adapter_raises_when_structured_output_is_absent() -> None:
    from titrate.infra.llm.errors import SchemaValidationError

    client, _ = _adapter(_StubResponse(parsed_output=None))
    with pytest.raises(SchemaValidationError, match="Extracted"):
        await client.structured(system="s", user="u", schema=Extracted, purpose="extraction")


async def test_adapter_joins_only_text_blocks() -> None:
    response = _StubResponse(
        content=[
            _StubTextBlock("Dear supplier, ", "text"),
            _StubTextBlock("ignored", "thinking"),
            _StubTextBlock("could you confirm?", "text"),
        ],
        usage=_StubUsage(input_tokens=100, output_tokens=20),
    )
    client, _ = _adapter(response)
    result = await client.text(system="s", user="u", purpose="drafting")
    assert result.value == "Dear supplier, could you confirm?"


async def test_recorder_stores_the_raw_provider_payload() -> None:
    import json
    import tempfile

    from titrate.infra.llm.recording import RecordingLLMClient, fixture_path

    response = _StubResponse(parsed_output=Extracted(inn="x", quantity=1))
    client, _ = _adapter(response)
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        recorder = RecordingLLMClient(client, settings=_settings().llm, fixtures_dir=directory)
        await recorder.structured(system="s", user="u", schema=Extracted, purpose="extraction")

        digest = request_hash("structured", "s", "u", "Extracted", "low", "claude-opus-5")
        document = json.loads(
            fixture_path(directory, "extraction", digest).read_text(encoding="utf-8")
        )
    assert document["response"]["raw"] == {"stop_reason": "end_turn", "mode": "json"}


async def test_record_mode_never_pays_twice_for_the_same_request() -> None:
    """The Wave 6 money leak, held closed by a test.

    ``RecordingLLMClient`` wraps a *provider* client, so it cannot see that a
    fixture already exists until the call has been dispatched and billed; its
    ``_write`` then returns early and throws the paid-for answer away. Money
    spent, no artefact, and a ledger entry against a fixture file that never
    changed. It cost $0.212480 on this project before it was found, and a naive
    ``LLM__MODE=record`` pass over the training split would have re-bought all
    ninety extractions for roughly $5.67 — more than Wave 8's holdout reserve.

    The assertion that matters is ``dispatches == 1`` after two identical calls.
    Asserting only that the second call returns the right value would pass just
    as happily on the leaking version, because the leaking version returns the
    right value too — it simply buys it again first.
    """
    import tempfile

    from titrate.infra.llm.factory import ReplayThenRecordLLMClient
    from titrate.infra.llm.recording import RecordingLLMClient

    dispatches = 0

    class _CountingClient:
        async def structured(
            self, *, system: str, user: str, schema: Any, effort: Any = None, purpose: Any
        ) -> StructuredResult[Any]:
            nonlocal dispatches
            dispatches += 1
            return StructuredResult(value=schema(inn="x", quantity=1), call=_call("extraction"))

        async def text(
            self, *, system: str, user: str, effort: Any = None, purpose: Any
        ) -> TextResult:
            nonlocal dispatches
            dispatches += 1
            return TextResult(value="drafted", call=_call("drafting"))

    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp)
        llm = _settings().llm
        client = ReplayThenRecordLLMClient(
            replay=ReplayLLMClient(settings=llm, fixtures_dir=directory),
            recorder=RecordingLLMClient(_CountingClient(), settings=llm, fixtures_dir=directory),
        )

        first = await client.structured(
            system="s", user="u", schema=Extracted, purpose="extraction"
        )
        assert dispatches == 1, "the first call must reach the provider — nothing is recorded yet"

        second = await client.structured(
            system="s", user="u", schema=Extracted, purpose="extraction"
        )
        assert dispatches == 1, "the second identical call was dispatched and billed again"
        assert second.value == first.value

        # A *different* request is still a miss, or the cache would be a wall and
        # a recording script could never record anything new.
        await client.structured(
            system="s", user="different", schema=Extracted, purpose="extraction"
        )
        assert dispatches == 2

        # text() takes the same path; both methods leaked, so both are held.
        await client.text(system="s", user="u", purpose="drafting")
        await client.text(system="s", user="u", purpose="drafting")
        assert dispatches == 3


def test_only_the_adapter_may_import_the_provider_sdk() -> None:
    offenders = [
        path.relative_to(SRC_ROOT).as_posix()
        for path in SRC_ROOT.rglob("*.py")
        if path.name != "anthropic_adapter.py" and "anthropic" in _imports(path)
    ]
    assert offenders == [], f"provider SDK imported outside its adapter: {offenders}"


def test_no_banned_sampling_parameter_is_ever_sent() -> None:
    # temperature / top_p / top_k / budget_tokens are HTTP 400 on claude-opus-5.
    # Prose mentioning them is fine and wanted; a keyword argument or a dict key
    # is not, so the pattern matches only the forms that reach the wire.
    import re

    banned = re.compile(
        r"""(?:\b(temperature|top_p|top_k|budget_tokens)\s*=)"""
        r"""|(?:["'](temperature|top_p|top_k|budget_tokens)["']\s*:)"""
    )
    offenders = [
        f"{path.relative_to(SRC_ROOT).as_posix()}:{match.group(0)}"
        for path in SRC_ROOT.rglob("*.py")
        for match in banned.finditer(path.read_text(encoding="utf-8"))
    ]
    assert offenders == [], offenders


def _imports(path: Path) -> set[str]:
    """Top-level names imported by a module, without executing it."""
    import ast

    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            names.add(node.module.split(".")[0])
    return names

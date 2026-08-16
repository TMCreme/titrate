"""Hashing, recording and replay — the machinery that makes evaluation deterministic."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from pydantic import BaseModel

from titrate.infra.config import Settings, load_settings
from titrate.infra.llm.base import (
    Effort,
    LLMClient,
    ModelCall,
    Purpose,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.errors import ReplayMissError
from titrate.infra.llm.hashing import normalise_text, request_hash
from titrate.infra.llm.recording import RecordingLLMClient, fixture_path
from titrate.infra.llm.replay import ReplayLLMClient

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

BASELINE = (
    "structured",
    "you are precise",
    "extract this quote",
    "QuoteDocument",
    "low",
    "claude-opus-5",
)


class Extracted(BaseModel):
    inn: str
    unit_price: Decimal


class StubLLMClient:
    """Stands in for the provider. Counts calls so replay can be shown to be free."""

    def __init__(self) -> None:
        self.structured_calls = 0
        self.text_calls = 0

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        self.structured_calls += 1
        return StructuredResult(
            value=schema.model_validate({"inn": "amoxicillin", "unit_price": "0.0325"}),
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
        self.text_calls += 1
        return TextResult(value="Could you confirm the shelf life?", call=_call(purpose))


def _call(purpose: Purpose) -> ModelCall:
    return ModelCall(
        prompt_tokens=1_234,
        completion_tokens=56,
        cache_read_tokens=7,
        cache_creation_tokens=8,
        cost_usd=Decimal("0.007705"),
        latency_ms=913,
        model_id="claude-opus-5",
        purpose=purpose,
    )


@pytest.fixture
def fixtures_dir(tmp_path: Path) -> Path:
    return tmp_path / "llm"


@pytest.fixture
def llm_settings() -> Settings:
    return load_settings(
        config_file=None,
        database={"url": "postgresql+psycopg://u:p@localhost:5432/t"},
        llm={"mode": "replay"},
    )


# -- hashing ------------------------------------------------------------------


def test_hash_is_stable_across_two_subprocesses() -> None:
    """Determinism must survive a fresh interpreter, not just a fresh call.

    Different PYTHONHASHSEED values in the two runs would break any digest that
    leaked ``hash()`` or unordered iteration into its input.
    """
    script = (
        "from titrate.infra.llm.hashing import request_hash;"
        "print(request_hash('structured', ' you  are\\n precise ',"
        " 'extract this quote', 'QuoteDocument', 'low', 'claude-opus-5'))"
    )
    digests = []
    for seed in ("0", "12345"):
        env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(SRC_ROOT)}
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            check=True,
            env=env,
            cwd=REPO_ROOT,
        )
        digests.append(result.stdout.strip())

    assert digests[0] == digests[1]
    assert digests[0] == request_hash(*BASELINE)
    assert len(digests[0]) == 64


@pytest.mark.parametrize("index", range(len(BASELINE)))
def test_hash_changes_when_any_field_changes(index: int) -> None:
    changed = list(BASELINE)
    changed[index] = changed[index] + "-different"
    assert request_hash(*changed) != request_hash(*BASELINE)


def test_hash_ignores_whitespace_shape_only() -> None:
    assert request_hash("text", "a  b", "c\n\td", None, "low", "m") == request_hash(
        "text", " a b ", "c d", None, "low", "m"
    )
    assert request_hash("text", "ab", "cd", None, "low", "m") != request_hash(
        "text", "a b", "cd", None, "low", "m"
    )


def test_normalise_text_collapses_and_strips() -> None:
    assert normalise_text("  a \n\n b\tc  ") == "a b c"


def test_absent_schema_name_is_not_the_string_none() -> None:
    assert request_hash("text", "s", "u", None, "low", "m") == request_hash(
        "text", "s", "u", "", "low", "m"
    )


# -- recording ----------------------------------------------------------------


async def test_recording_writes_a_fixture_under_purpose_and_hash(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    recorder = RecordingLLMClient(
        StubLLMClient(), settings=llm_settings.llm, fixtures_dir=fixtures_dir
    )
    await recorder.structured(
        system="you are precise", user="extract this", schema=Extracted, purpose="extraction"
    )

    digest = request_hash(
        "structured", "you are precise", "extract this", "Extracted", "low", "claude-opus-5"
    )
    path = fixture_path(fixtures_dir, "extraction", digest)
    assert path.is_file()

    document = json.loads(path.read_text(encoding="utf-8"))
    assert document["hash"] == digest
    assert document["request"]["purpose"] == "extraction"
    assert document["request"]["schema_name"] == "Extracted"
    assert document["request"]["effort"] == "low"
    assert document["request"]["model_id"] == "claude-opus-5"
    assert document["response"]["value"] == {"inn": "amoxicillin", "unit_price": "0.0325"}
    assert document["response"]["call"]["cost_usd"] == "0.007705"


async def test_recording_never_overwrites_an_existing_fixture(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    stub = StubLLMClient()
    recorder = RecordingLLMClient(stub, settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    await recorder.text(system="s", user="u", purpose="drafting")

    # Resolve the model from settings rather than naming it: the model is part
    # of the request hash, so a literal here breaks the moment a purpose is
    # re-pointed at a different model for budget reasons.
    digest = request_hash("text", "s", "u", None, "low", llm_settings.llm.model_for("drafting"))
    path = fixture_path(fixtures_dir, "drafting", digest)
    first = path.read_text(encoding="utf-8")

    # Same request again: the delegate still runs, but the fixture is untouched.
    await recorder.text(system="s", user="u", purpose="drafting")
    assert path.read_text(encoding="utf-8") == first
    assert stub.text_calls == 2


async def test_recording_uses_the_configured_effort_for_the_purpose(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    recorder = RecordingLLMClient(
        StubLLMClient(), settings=llm_settings.llm, fixtures_dir=fixtures_dir
    )
    # consensus is medium, extraction is low — different hash, separate fixture,
    # which is what stops replay collapsing the two into one recorded call.
    await recorder.structured(system="s", user="u", schema=Extracted, purpose="consensus")
    digest = request_hash("structured", "s", "u", "Extracted", "medium", "claude-opus-5")
    assert fixture_path(fixtures_dir, "consensus", digest).is_file()


# -- replay -------------------------------------------------------------------


async def test_record_then_replay_round_trips_value_and_model_call(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    stub = StubLLMClient()
    recorder = RecordingLLMClient(stub, settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    recorded = await recorder.structured(
        system="you are precise", user="extract this", schema=Extracted, purpose="extraction"
    )

    replayer = ReplayLLMClient(settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    replayed = await replayer.structured(
        system="you are precise", user="extract this", schema=Extracted, purpose="extraction"
    )

    assert replayed.value == recorded.value
    assert replayed.call == recorded.call
    assert isinstance(replayed.call.cost_usd, Decimal)
    assert stub.structured_calls == 1, "replay must not reach the delegate"


async def test_record_then_replay_round_trips_text(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    recorder = RecordingLLMClient(
        StubLLMClient(), settings=llm_settings.llm, fixtures_dir=fixtures_dir
    )
    recorded = await recorder.text(system="s", user="draft a chase", purpose="drafting")

    replayer = ReplayLLMClient(settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    replayed = await replayer.text(system="s", user="draft a chase", purpose="drafting")

    assert replayed.value == recorded.value
    assert replayed.call == recorded.call


async def test_replay_survives_whitespace_reformatting_of_the_prompt(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    recorder = RecordingLLMClient(
        StubLLMClient(), settings=llm_settings.llm, fixtures_dir=fixtures_dir
    )
    await recorder.text(system="s", user="draft a chase", purpose="drafting")

    replayer = ReplayLLMClient(settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    replayed = await replayer.text(system=" s ", user="draft   a\nchase", purpose="drafting")
    assert replayed.value == "Could you confirm the shelf life?"


async def test_replay_miss_names_the_hash_purpose_and_prompt(
    fixtures_dir: Path, llm_settings: Settings
) -> None:
    replayer = ReplayLLMClient(settings=llm_settings.llm, fixtures_dir=fixtures_dir)
    user = "A" * 500

    with pytest.raises(ReplayMissError) as excinfo:
        await replayer.structured(system="s", user=user, schema=Extracted, purpose="adjudication")

    error = excinfo.value
    expected = request_hash("structured", "s", user, "Extracted", "low", "claude-opus-5")
    assert error.request_hash == expected
    message = str(error)
    assert expected in message
    assert "adjudication" in message
    assert "A" * 200 in message
    assert "A" * 201 not in message


async def test_replay_client_satisfies_the_protocol(llm_settings: Settings) -> None:
    assert isinstance(ReplayLLMClient(settings=llm_settings.llm), LLMClient)


async def test_recording_client_satisfies_the_protocol(llm_settings: Settings) -> None:
    assert isinstance(RecordingLLMClient(StubLLMClient(), settings=llm_settings.llm), LLMClient)

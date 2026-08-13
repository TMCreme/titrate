"""The recording budget guard — AGENT_CONTRACT §3.1.

These tests are about money that has already been spent by the time a weaker
assertion would notice. So: the ceiling is checked at the exact boundary, the
concurrency claim is made with real processes rather than a mocked lock, and the
Decimal claim is made against the bytes on disk rather than against a value that
never left memory.
"""

from __future__ import annotations

import json
import multiprocessing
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
    RawCapturingLLMClient,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.budget import (
    DEFAULT_CEILING_USD,
    DEFAULT_LEDGER_PATH,
    ESTIMATED_COST_USD,
    ESTIMATED_TOKENS,
    BudgetedLLMClient,
    BudgetExceeded,
    BudgetLedger,
    LedgerCorruptError,
    budgeted,
    default_ledger_path,
    estimate_cost,
    resolve_budget,
)
from titrate.infra.llm.factory import build_llm_client
from titrate.infra.llm.hashing import request_hash
from titrate.infra.llm.recording import RecordingLLMClient, fixture_path
from titrate.infra.llm.replay import ReplayLLMClient

PURPOSES: tuple[Purpose, ...] = (
    "extraction",
    "extraction_repair",
    "adjudication",
    "consensus",
    "drafting",
    "simulation",
    "generation",
)


class Extracted(BaseModel):
    inn: str
    unit_price: Decimal


def make_call(
    *,
    purpose: Purpose = "extraction",
    cost: str = "0.010000",
    model_id: str = "claude-opus-5",
    prompt_tokens: int = 1_000,
    completion_tokens: int = 200,
) -> ModelCall:
    return ModelCall(
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        cache_read_tokens=3,
        cache_creation_tokens=4,
        cost_usd=Decimal(cost),
        latency_ms=900,
        model_id=model_id,
        purpose=purpose,
    )


class StubLLMClient:
    """Provider stand-in. Counts dispatches, so "never dispatched" is testable."""

    def __init__(self, *, cost: str = "0.010000") -> None:
        self.structured_calls = 0
        self.text_calls = 0
        self._cost = cost

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        self.structured_calls += 1
        return StructuredResult(
            value=schema.model_validate({"inn": "amoxicillin", "unit_price": "0.0325"}),
            call=make_call(purpose=purpose, cost=self._cost),
        )

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        self.text_calls += 1
        return TextResult(
            value="Could you confirm the shelf life?",
            call=make_call(purpose=purpose, cost=self._cost),
        )


class RawStubLLMClient(StubLLMClient):
    """Stub that also implements the optional raw-capture capability."""

    async def structured_with_raw(
        self,
        *,
        system: str,
        user: str,
        schema: type[BaseModel],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[StructuredResult[Any], dict[str, Any]]:
        result = await self.structured(
            system=system, user=user, schema=schema, effort=effort, purpose=purpose
        )
        return result, {"id": "msg_stub"}

    async def text_with_raw(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> tuple[TextResult, dict[str, Any]]:
        result = await self.text(system=system, user=user, effort=effort, purpose=purpose)
        return result, {"id": "msg_stub"}


@pytest.fixture
def ledger_path(tmp_path: Path) -> Path:
    return tmp_path / "llm" / ".ledger.json"


@pytest.fixture
def ledger(ledger_path: Path) -> BudgetLedger:
    return BudgetLedger(ledger_path)


@pytest.fixture
def budget_settings(tmp_path: Path) -> Settings:
    return load_settings(
        config_file=None,
        database={"url": "postgresql+psycopg://u:p@localhost:5432/t"},
        llm={"mode": "replay", "fixtures_dir": str(tmp_path / "llm")},
    )


# -- estimates ----------------------------------------------------------------


def test_every_purpose_has_a_conservative_estimate() -> None:
    for purpose in PURPOSES:
        assert purpose in ESTIMATED_TOKENS
        assert ESTIMATED_COST_USD[purpose] > Decimal("0")


def test_estimates_are_decimal_never_float() -> None:
    for cost in ESTIMATED_COST_USD.values():
        assert isinstance(cost, Decimal)


def test_estimate_exceeds_the_measured_per_call_average() -> None:
    # AGENT_CONTRACT §3.1: 90 extraction calls for $2.39 on opus-5. The estimate
    # must sit above that average or the last call of a pass could cross the line.
    measured_average = Decimal("2.39") / 90
    assert estimate_cost("extraction", "claude-opus-5") > measured_average


def test_estimate_prices_through_the_real_pricing_table() -> None:
    # 4,000 prompt + 1,000 completion. Haiku bills a fifth of opus on both sides.
    assert estimate_cost("extraction", "claude-haiku-4-5") == Decimal("0.009000")
    assert estimate_cost("extraction", "claude-opus-5") == Decimal("0.045000")


def test_unknown_model_falls_back_to_the_constant_not_to_zero() -> None:
    fallback = estimate_cost("drafting", "claude-opus-4-1")
    assert fallback == ESTIMATED_COST_USD["drafting"]
    assert fallback > Decimal("0")
    assert estimate_cost("drafting", None) == fallback


def test_fallback_constant_is_priced_at_the_most_expensive_model() -> None:
    for purpose in PURPOSES:
        assert ESTIMATED_COST_USD[purpose] == estimate_cost(purpose, "claude-opus-5")


# -- accumulation across instances (i.e. across processes) --------------------


def test_an_absent_ledger_reads_as_zero_spent(ledger: BudgetLedger) -> None:
    assert not ledger.path.exists()
    assert ledger.spent() == Decimal("0")
    assert ledger.remaining(DEFAULT_CEILING_USD) == DEFAULT_CEILING_USD
    assert ledger.entries() == ()


def test_ledger_accumulates_across_separate_instances(ledger_path: Path) -> None:
    """Each instance re-reads the file, which is what makes a second process see the first."""
    BudgetLedger(ledger_path).record(make_call(cost="1.500000"))
    BudgetLedger(ledger_path).record(make_call(cost="2.250000"))
    BudgetLedger(ledger_path).record(make_call(purpose="drafting", cost="0.750000"))

    fresh = BudgetLedger(ledger_path)
    assert fresh.spent() == Decimal("4.500000")
    assert fresh.call_count() == 3
    assert fresh.remaining(Decimal("10.00")) == Decimal("5.500000")
    assert fresh.spent_by_purpose() == {
        "extraction": Decimal("3.750000"),
        "drafting": Decimal("0.750000"),
    }


def test_entries_are_keyed_by_purpose_and_model(ledger: BudgetLedger) -> None:
    ledger.record(make_call(purpose="generation", model_id="claude-haiku-4-5", cost="0.006000"))
    ledger.record(make_call(purpose="generation", model_id="claude-haiku-4-5", cost="0.006000"))
    ledger.record(make_call(purpose="generation", model_id="claude-opus-5", cost="0.032000"))

    rows = {(entry.purpose, entry.model_id): entry for entry in ledger.entries()}
    assert set(rows) == {("generation", "claude-haiku-4-5"), ("generation", "claude-opus-5")}
    haiku = rows[("generation", "claude-haiku-4-5")]
    assert haiku.calls == 2
    assert haiku.cost_usd == Decimal("0.012000")
    assert haiku.prompt_tokens == 2_000
    assert haiku.completion_tokens == 400
    assert haiku.cache_read_tokens == 6
    assert haiku.cache_creation_tokens == 8


def test_a_corrupt_ledger_is_fatal_rather_than_read_as_zero(ledger_path: Path) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text("{ not json", encoding="utf-8")
    with pytest.raises(LedgerCorruptError):
        BudgetLedger(ledger_path).spent()


def test_a_float_cost_on_disk_is_rejected(ledger_path: Path) -> None:
    """A JSON number has already lost cents by the time it is read back."""
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text(
        json.dumps(
            {
                "version": 1,
                "entries": {
                    "extraction": {
                        "claude-opus-5": {
                            "calls": 1,
                            "prompt_tokens": 1,
                            "completion_tokens": 1,
                            "cache_read_tokens": 0,
                            "cache_creation_tokens": 0,
                            "cost_usd": 0.1,
                        }
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(LedgerCorruptError, match="cost_usd"):
        BudgetLedger(ledger_path).spent()


# -- the ceiling, at the boundary ---------------------------------------------


def test_check_before_allows_a_call_that_lands_below_the_ceiling(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="9.980000"))
    assert ledger.check_before("extraction", Decimal("0.009999"), Decimal("10.00")) == Decimal(
        "0.009999"
    )


def test_check_before_allows_a_call_that_lands_exactly_on_the_ceiling(
    ledger: BudgetLedger,
) -> None:
    ledger.record(make_call(cost="9.990000"))
    # 9.99 + 0.01 == 10.00 exactly. The ceiling is a limit, not an exclusive bound.
    ledger.check_before("extraction", Decimal("0.010000"), Decimal("10.00"))


def test_check_before_raises_one_hundredth_of_a_cent_past_the_ceiling(
    ledger: BudgetLedger,
) -> None:
    ledger.record(make_call(cost="9.990000"))
    with pytest.raises(BudgetExceeded) as excinfo:
        ledger.check_before("extraction", Decimal("0.010001"), Decimal("10.00"))

    error = excinfo.value
    assert error.spent == Decimal("9.990000")
    assert error.estimated == Decimal("0.010001")
    assert error.ceiling == Decimal("10.00")
    assert error.purpose == "extraction"
    assert error.ledger_path == ledger.path
    assert "10.00" in str(error)


def test_check_before_defaults_to_the_conservative_estimate(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="9.990000"))
    with pytest.raises(BudgetExceeded) as excinfo:
        ledger.check_before("extraction", ceiling=Decimal("10.00"))
    assert excinfo.value.estimated == ESTIMATED_COST_USD["extraction"]


def test_check_before_uses_the_instance_ceiling_when_none_is_passed(ledger_path: Path) -> None:
    ledger = BudgetLedger(ledger_path, ceiling_usd=Decimal("1.00"))
    ledger.record(make_call(cost="0.990000"))
    with pytest.raises(BudgetExceeded):
        ledger.check_before("extraction", Decimal("0.020000"))


def test_the_default_ceiling_is_ten_dollars() -> None:
    assert Decimal("10.00") == DEFAULT_CEILING_USD
    assert isinstance(DEFAULT_CEILING_USD, Decimal)
    assert BudgetLedger().ceiling_usd == Decimal("10.00")


def test_the_default_ledger_path_is_the_committed_fixture_file() -> None:
    assert Path("fixtures/llm/.ledger.json") == DEFAULT_LEDGER_PATH


def test_ledger_path_follows_the_configured_fixtures_dir(budget_settings: Settings) -> None:
    expected = Path(budget_settings.llm.fixtures_dir) / ".ledger.json"
    assert default_ledger_path(budget_settings.llm) == expected
    resolved_path, resolved_ceiling = resolve_budget(budget_settings)
    assert resolved_path == expected
    # BudgetSettings is a HANDOFF into infra/config.py; until it lands the
    # module default is what guards recording.
    assert resolved_ceiling == DEFAULT_CEILING_USD


# -- Decimal precision through the file ---------------------------------------


def test_decimal_survives_the_serialise_deserialise_round_trip(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="0.007705"))
    entry = ledger.entries()[0]
    assert entry.cost_usd == Decimal("0.007705")
    assert isinstance(entry.cost_usd, Decimal)
    assert (
        json.loads(ledger.path.read_text(encoding="utf-8"))["entries"]["extraction"][
            "claude-opus-5"
        ]["cost_usd"]
        == "0.007705"
    )


def test_cost_is_stored_as_a_string_never_a_json_number(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="1.100000"))
    stored = json.loads(ledger.path.read_text(encoding="utf-8"))
    raw = stored["entries"]["extraction"]["claude-opus-5"]["cost_usd"]
    assert isinstance(raw, str)
    assert not isinstance(raw, float)


def test_repeated_tenths_do_not_drift_the_way_floats_do(ledger: BudgetLedger) -> None:
    for _ in range(3):
        ledger.record(make_call(cost="0.1"))
    assert ledger.spent() == Decimal("0.3")
    # The claim only means something because the float version is wrong:
    assert 0.1 + 0.1 + 0.1 != 0.3


def test_fractions_of_a_cent_accumulate_exactly(ledger: BudgetLedger) -> None:
    for _ in range(7):
        ledger.record(make_call(cost="0.000001"))
    assert ledger.spent() == Decimal("0.000007")
    assert ledger.remaining(Decimal("10.00")) == Decimal("9.999993")


# -- concurrency: real processes, real lock -----------------------------------


def _concurrent_writer(
    ledger_path: str,
    count: int,
    cost: str,
    purpose: str,
    barrier: Any,
) -> None:
    """Child-process body. Module level so ``spawn`` can import it by reference."""
    from titrate.infra.llm.budget import BudgetLedger as ChildLedger

    ledger = ChildLedger(Path(ledger_path))
    barrier.wait(timeout=30)
    for _ in range(count):
        ledger.record(
            ModelCall(
                prompt_tokens=10,
                completion_tokens=2,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal(cost),
                latency_ms=1,
                model_id="claude-opus-5",
                purpose=purpose,  # type: ignore[arg-type]
            )
        )


def test_concurrent_writers_in_separate_processes_lose_no_entries(ledger_path: Path) -> None:
    """Two real recording processes, interleaved on purpose.

    Without the lock this is a read-modify-write race and the totals come out
    short — which is the dangerous direction, because an understated ledger
    silently raises the ceiling.
    """
    ctx = multiprocessing.get_context("spawn")
    writers = 2
    per_writer = 40
    barrier = ctx.Barrier(writers)

    processes = [
        ctx.Process(
            target=_concurrent_writer,
            args=(str(ledger_path), per_writer, "0.002500", "extraction", barrier),
        )
        for _ in range(writers)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)

    assert [p.exitcode for p in processes] == [0] * writers

    ledger = BudgetLedger(ledger_path)
    assert ledger.call_count() == writers * per_writer
    assert ledger.spent() == Decimal("0.002500") * (writers * per_writer)


def test_concurrent_writers_on_different_purposes_keep_both_rows(ledger_path: Path) -> None:
    ctx = multiprocessing.get_context("spawn")
    barrier = ctx.Barrier(2)
    processes = [
        ctx.Process(
            target=_concurrent_writer,
            args=(str(ledger_path), 25, "0.010000", purpose, barrier),
        )
        for purpose in ("extraction", "drafting")
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join(timeout=120)

    assert [p.exitcode for p in processes] == [0, 0]
    ledger = BudgetLedger(ledger_path)
    assert ledger.spent_by_purpose() == {
        "extraction": Decimal("0.250000"),
        "drafting": Decimal("0.250000"),
    }


def test_a_write_leaves_no_temp_file_behind(ledger: BudgetLedger) -> None:
    ledger.record(make_call())
    leftovers = sorted(p.name for p in ledger.path.parent.iterdir())
    assert leftovers == [".ledger.json", ".ledger.json.lock"]


# -- the decorator ------------------------------------------------------------


async def test_budgeted_client_records_what_a_call_cost(
    budget_settings: Settings, ledger: BudgetLedger
) -> None:
    stub = StubLLMClient(cost="0.012345")
    client = budgeted(stub, settings=budget_settings, ledger=ledger)
    await client.structured(system="s", user="u", schema=Extracted, purpose="extraction")

    assert stub.structured_calls == 1
    assert ledger.spent() == Decimal("0.012345")
    assert ledger.call_count() == 1


async def test_budgeted_client_refuses_before_dispatch(budget_settings: Settings) -> None:
    """The delegate must never be reached — the whole point is the money is unspent."""
    ledger = BudgetLedger(Path(budget_settings.llm.fixtures_dir) / ".ledger.json")
    ledger.record(make_call(cost="9.999000"))
    stub = StubLLMClient()
    client = budgeted(stub, settings=budget_settings, ledger=ledger)

    with pytest.raises(BudgetExceeded):
        await client.text(system="s", user="u", purpose="drafting")

    assert stub.text_calls == 0
    assert ledger.spent() == Decimal("9.999000")


async def test_budgeted_client_prices_against_the_model_it_will_actually_call(
    budget_settings: Settings, ledger: BudgetLedger
) -> None:
    ledger.record(make_call(cost="9.990000"))
    client = BudgetedLLMClient(
        StubLLMClient(), settings=budget_settings.llm, ledger=ledger, ceiling_usd=Decimal("10.00")
    )
    # generation resolves to claude-haiku-4-5 in the AGENT_CONTRACT §3 defaults,
    # whose estimate is $0.012 — more than the $0.01 of headroom left, so the
    # call is still refused. The assertion that matters is the second one: the
    # estimate charged is Haiku's, strictly below the pessimistic Opus fallback,
    # which is only possible if the guard priced the model it was about to call.
    with pytest.raises(BudgetExceeded) as excinfo:
        await client.text(system="s", user="u", purpose="generation")
    assert excinfo.value.estimated == estimate_cost("generation", "claude-haiku-4-5")
    assert excinfo.value.estimated < estimate_cost("generation", "claude-opus-5")


async def test_budgeted_client_satisfies_the_protocol(budget_settings: Settings) -> None:
    assert isinstance(budgeted(StubLLMClient(), settings=budget_settings), LLMClient)


async def test_budgeted_client_preserves_the_raw_capture_capability(
    budget_settings: Settings, ledger: BudgetLedger
) -> None:
    """Wrapping must not cost the recorder its genuine provider payload."""
    plain = budgeted(StubLLMClient(), settings=budget_settings, ledger=ledger)
    assert not isinstance(plain, RawCapturingLLMClient)

    raw_capable = budgeted(RawStubLLMClient(), settings=budget_settings, ledger=ledger)
    assert isinstance(raw_capable, RawCapturingLLMClient)


async def test_recorder_over_budgeted_writes_both_the_fixture_and_the_ledger(
    budget_settings: Settings, ledger: BudgetLedger, tmp_path: Path
) -> None:
    """The composition AGENT_CONTRACT §3.1 asks for: budget inside, recorder outside."""
    fixtures_dir = tmp_path / "llm"
    stack = RecordingLLMClient(
        budgeted(RawStubLLMClient(cost="0.005000"), settings=budget_settings, ledger=ledger),
        settings=budget_settings.llm,
        fixtures_dir=fixtures_dir,
    )
    await stack.structured(system="s", user="u", schema=Extracted, purpose="extraction")

    digest = request_hash("structured", "s", "u", "Extracted", "low", "claude-opus-5")
    document = json.loads(
        fixture_path(fixtures_dir, "extraction", digest).read_text(encoding="utf-8")
    )
    assert document["response"]["raw"] == {"id": "msg_stub"}, "raw capture must survive the wrap"
    assert ledger.spent() == Decimal("0.005000")


async def test_a_refused_call_writes_no_fixture_either(
    budget_settings: Settings, ledger: BudgetLedger, tmp_path: Path
) -> None:
    ledger.record(make_call(cost="10.000000"))
    fixtures_dir = tmp_path / "llm"
    stack = RecordingLLMClient(
        budgeted(RawStubLLMClient(), settings=budget_settings, ledger=ledger),
        settings=budget_settings.llm,
        fixtures_dir=fixtures_dir,
    )
    with pytest.raises(BudgetExceeded):
        await stack.text(system="s", user="u", purpose="drafting")
    assert not (fixtures_dir / "drafting").exists()


# -- replay is free, and must stay free ---------------------------------------


async def test_replay_mode_never_touches_the_ledger(
    budget_settings: Settings, tmp_path: Path
) -> None:
    fixtures_dir = Path(budget_settings.llm.fixtures_dir)
    ledger_file = fixtures_dir / ".ledger.json"

    recorder = RecordingLLMClient(
        StubLLMClient(), settings=budget_settings.llm, fixtures_dir=fixtures_dir
    )
    await recorder.structured(system="s", user="u", schema=Extracted, purpose="extraction")
    assert not ledger_file.exists(), "the recorder alone must not book anything"

    assert budget_settings.llm.mode == "replay"
    client = build_llm_client(budget_settings, fixtures_dir=fixtures_dir)
    assert isinstance(client, ReplayLLMClient)
    for _ in range(5):
        await client.structured(system="s", user="u", schema=Extracted, purpose="extraction")

    assert not ledger_file.exists(), "replay is free; it must not create a ledger"
    assert BudgetLedger(ledger_file).spent() == Decimal("0")


def test_the_replay_stack_contains_no_budget_guard(budget_settings: Settings) -> None:
    """Structural, not behavioural: a future factory edit must not wrap replay."""
    client = build_llm_client(budget_settings)
    seen: list[object] = []
    current: object = client
    while current is not None and current not in seen:
        seen.append(current)
        current = getattr(current, "_inner", None)
    assert not any(isinstance(node, BudgetedLLMClient) for node in seen)


# -- scripts/show_cost.py ------------------------------------------------------

SHOW_COST = Path(__file__).resolve().parents[2] / "scripts" / "show_cost.py"


def run_show_cost(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SHOW_COST), *args], capture_output=True, text=True, check=False
    )


def test_show_cost_reports_the_burn_down_by_purpose_and_model(ledger: BudgetLedger) -> None:
    ledger.record(make_call(purpose="extraction", cost="2.390000"))
    ledger.record(make_call(purpose="generation", model_id="claude-haiku-4-5", cost="0.780000"))

    result = run_show_cost("--ledger", str(ledger.path))
    assert result.returncode == 0, result.stderr
    out = result.stdout
    assert "extraction" in out
    assert "claude-haiku-4-5" in out
    assert "$3.170000" in out, "total spent"
    assert "$6.830000" in out, "remaining against the $10.00 ceiling"
    assert "$10.000000" in out, "the ceiling itself"


def test_show_cost_warns_below_twenty_percent_remaining(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="8.500000"))
    result = run_show_cost("--ledger", str(ledger.path))
    assert result.returncode == 0, result.stderr
    assert "WARNING" in result.stdout
    assert "15.0%" in result.stdout


def test_show_cost_does_not_warn_just_above_the_threshold(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="8.000000"))
    result = run_show_cost("--ledger", str(ledger.path))
    assert "WARNING" not in result.stdout


def test_show_cost_says_blocked_once_the_ceiling_is_spent(ledger: BudgetLedger) -> None:
    ledger.record(make_call(cost="10.000000"))
    result = run_show_cost("--ledger", str(ledger.path))
    assert "BLOCKED" in result.stdout


def test_show_cost_handles_an_empty_ledger(tmp_path: Path) -> None:
    result = run_show_cost("--ledger", str(tmp_path / "absent.json"))
    assert result.returncode == 0, result.stderr
    assert "No calls recorded yet." in result.stdout
    assert "$10.000000" in result.stdout


def test_show_cost_refuses_to_report_a_corrupt_ledger_as_zero(ledger_path: Path) -> None:
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    ledger_path.write_text("{ not json", encoding="utf-8")
    result = run_show_cost("--ledger", str(ledger_path))
    assert result.returncode == 2
    assert "show_cost" in result.stderr

"""Conversation recording and replay — plan.md Prompt 25.

Three tests carry the weight of this file.

:func:`test_recording_then_replaying_yields_identical_outcomes` runs all seven
personas twice — once through the recorder, once through the replayer — and
compares **whole outcomes**, not one field. Body, supplied values and virtual
duration all have to survive a JSON round trip, because a scenario whose replay
differs anywhere is a scenario CI is no longer testing.

:func:`test_a_divergent_chase_names_both_texts` is the one that keeps the suite
honest. A replayer that served the next recorded reply regardless of what it was
asked would let the drafter change completely with every conversation test still
green, so the divergence error — carrying the recorded chase *and* the sent one —
is the mechanism, and this asserts on both texts rather than on the exception type.

:func:`test_replaying_makes_zero_model_calls` counts calls on the client rather
than reading a cost, because a cost of zero is also what a broken ledger reads.

**No model is called anywhere in this file.** The recorder is exercised over
``SupplierSimulator()`` with no client, which composes bodies deterministically,
and over :class:`CountingLLMClient`, which counts and never opens a socket
(AGENT_CONTRACT §7). The committed fixtures under ``fixtures/conversations/`` were
recorded once, on ``claude-haiku-4-5``, by ``scripts/record_conversations.py``.
"""

from __future__ import annotations

import inspect
import json
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest

from titrate.domain.enums import PersonaName
from titrate.domain.schemas import ExtractedLine, QuoteDocument
from titrate.infra.clock import VirtualClock
from titrate.infra.config import load_settings
from titrate.infra.llm.base import Effort, LLMClient, ModelCall, Purpose, TextResult
from titrate.simulation.messages import Message, Silence, SupplierReply
from titrate.simulation.recording import (
    DEFAULT_CONVERSATIONS_DIR,
    FIXTURE_VERSION,
    SCRIPTED_CHASES,
    SCRIPTED_SEED,
    SCRIPTED_START,
    Conversation,
    ConversationDivergence,
    ConversationNotRecordedError,
    ConversationRecorder,
    ConversationReplayer,
    ConversationTurn,
    build_conversation_source,
    conversation_path,
    conversations_dir,
    run_scripted_conversation,
    scripted_quote,
    without_model_call,
)
from titrate.simulation.simulator import SupplierSimulator

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"
COMMITTED_DIR = REPO_ROOT / "fixtures" / "conversations"

# config `agent.time_budget_hours: 120`. Named so the assertion that `silent`
# blows the budget says what it is comparing against.
TIME_BUDGET = timedelta(hours=120)
# config `agent.rounds_budget: 3`.
ROUNDS_BUDGET = 3


class CountingLLMClient:
    """A client that counts and never opens a socket.

    Returns a body that does not restate the supplied values on purpose: the
    simulator then falls back to its deterministic composition and still reports
    the call, which is the behaviour the counter is here to observe.
    """

    def __init__(self) -> None:
        self.text_calls = 0
        self.structured_calls = 0

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult:
        self.text_calls += 1
        return TextResult(
            value="Thank you for your message, please see our reply below.",
            call=ModelCall(
                prompt_tokens=120,
                completion_tokens=60,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal("0.000420"),
                latency_ms=11,
                model_id="claude-haiku-4-5",
                purpose=purpose,
            ),
        )

    async def structured(self, **kwargs: Any) -> Any:  # pragma: no cover - never called
        self.structured_calls += 1
        raise AssertionError("the simulator must never call structured()")


def committed(persona: PersonaName) -> Conversation:
    return Conversation.load(conversation_path(persona, SCRIPTED_SEED, directory=COMMITTED_DIR))


def committed_payload(persona: PersonaName) -> dict[str, Any]:
    path = conversation_path(persona, SCRIPTED_SEED, directory=COMMITTED_DIR)
    payload: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return payload


async def record_persona(
    persona: PersonaName, directory: Path, *, llm: LLMClient | None = None
) -> Conversation:
    clock = VirtualClock(SCRIPTED_START)
    recorder = ConversationRecorder(SupplierSimulator(llm), clock=clock, directory=directory)
    await run_scripted_conversation(recorder, persona=persona, clock=clock)
    conversation = recorder.conversation(persona, SCRIPTED_SEED)
    assert conversation is not None
    return conversation


# ------------------------------------------------- record -> replay is the same thing


@pytest.mark.parametrize("persona", list(PersonaName))
async def test_recording_then_replaying_yields_identical_outcomes(
    persona: PersonaName, tmp_path: Path
) -> None:
    """Whole outcomes, through a file, for every persona."""
    clock = VirtualClock(SCRIPTED_START)
    recorder = ConversationRecorder(SupplierSimulator(), clock=clock, directory=tmp_path)
    recorded = await run_scripted_conversation(recorder, persona=persona, clock=clock)

    replayer = ConversationReplayer.from_dir(tmp_path)
    replay_clock = VirtualClock(SCRIPTED_START)
    replayed = await run_scripted_conversation(replayer, persona=persona, clock=replay_clock)

    assert replayed == tuple(without_model_call(outcome) for outcome in recorded)
    assert replay_clock.now() == clock.now()
    assert replayer.served == len(SCRIPTED_CHASES)


async def test_the_replayed_conversation_survives_the_json_round_trip(tmp_path: Path) -> None:
    conversation = await record_persona(PersonaName.CONTRADICTORY, tmp_path)
    payload = json.loads(
        conversation_path(PersonaName.CONTRADICTORY, SCRIPTED_SEED, directory=tmp_path).read_text(
            encoding="utf-8"
        )
    )
    assert Conversation.from_dict(payload) == conversation
    assert Conversation.from_dict(payload).to_dict() == payload


async def test_the_recorder_writes_after_every_turn(tmp_path: Path) -> None:
    """A billed run that dies in round 3 must not throw away rounds 1 and 2."""
    clock = VirtualClock(SCRIPTED_START)
    recorder = ConversationRecorder(SupplierSimulator(), clock=clock, directory=tmp_path)
    path = conversation_path(PersonaName.COOPERATIVE, SCRIPTED_SEED, directory=tmp_path)

    await recorder.reply(
        persona=PersonaName.COOPERATIVE,
        seed=SCRIPTED_SEED,
        original_quote=scripted_quote(),
        chase_message=SCRIPTED_CHASES[0],
        round_no=1,
    )
    assert path.exists()
    assert Conversation.load(path).rounds == 1


async def test_the_recorder_refuses_a_second_quote_in_one_conversation(tmp_path: Path) -> None:
    clock = VirtualClock(SCRIPTED_START)
    recorder = ConversationRecorder(SupplierSimulator(), clock=clock, directory=tmp_path)
    other = QuoteDocument(currency="USD", lines=[ExtractedLine(line_no=1, product_text="Aspirin")])

    await recorder.reply(
        persona=PersonaName.COOPERATIVE,
        seed=SCRIPTED_SEED,
        original_quote=scripted_quote(),
        chase_message=SCRIPTED_CHASES[0],
        round_no=1,
    )
    with pytest.raises(ValueError, match="different one"):
        await recorder.reply(
            persona=PersonaName.COOPERATIVE,
            seed=SCRIPTED_SEED,
            original_quote=other,
            chase_message=SCRIPTED_CHASES[1],
            round_no=2,
        )


# ------------------------------------------------------------------------ divergence


async def test_a_divergent_chase_names_both_texts(tmp_path: Path) -> None:
    await record_persona(PersonaName.COOPERATIVE, tmp_path)
    replayer = ConversationReplayer.from_dir(tmp_path)
    sent = "Any chance of a price on that amoxicillin?"

    with pytest.raises(ConversationDivergence) as raised:
        await replayer.reply(
            persona=PersonaName.COOPERATIVE,
            seed=SCRIPTED_SEED,
            original_quote=scripted_quote(),
            chase_message=sent,
            round_no=1,
        )

    message = str(raised.value)
    assert sent in message
    assert SCRIPTED_CHASES[0] in message
    assert raised.value.expected == SCRIPTED_CHASES[0]
    assert raised.value.actual == sent
    assert raised.value.round_no == 1
    assert raised.value.persona is PersonaName.COOPERATIVE


async def test_a_chase_past_the_end_of_the_recording_diverges(tmp_path: Path) -> None:
    """There is no expected text for a round nobody recorded — say so, don't guess."""
    await record_persona(PersonaName.COOPERATIVE, tmp_path)
    replayer = ConversationReplayer.from_dir(tmp_path)

    with pytest.raises(ConversationDivergence) as raised:
        await replayer.reply(
            persona=PersonaName.COOPERATIVE,
            seed=SCRIPTED_SEED,
            original_quote=scripted_quote(),
            chase_message="A fourth chase.",
            round_no=len(SCRIPTED_CHASES) + 1,
        )

    assert raised.value.expected is None
    assert raised.value.rounds_recorded == len(SCRIPTED_CHASES)
    assert "A fourth chase." in str(raised.value)


async def test_only_whitespace_may_differ(tmp_path: Path) -> None:
    """Rewrapped prose is the same chase; reworded prose is not."""
    await record_persona(PersonaName.COOPERATIVE, tmp_path)
    replayer = ConversationReplayer.from_dir(tmp_path)
    rewrapped = "  ".join(SCRIPTED_CHASES[0].split("\n"))

    outcome = await replayer.reply(
        persona=PersonaName.COOPERATIVE,
        seed=SCRIPTED_SEED,
        original_quote=scripted_quote(),
        chase_message=rewrapped,
        round_no=1,
    )
    assert isinstance(outcome, SupplierReply)

    with pytest.raises(ConversationDivergence):
        await replayer.reply(
            persona=PersonaName.COOPERATIVE,
            seed=SCRIPTED_SEED,
            original_quote=scripted_quote(),
            chase_message=SCRIPTED_CHASES[0].replace("unit price", "best price"),
            round_no=1,
        )


async def test_an_unrecorded_persona_is_a_missing_fixture_not_a_divergence(
    tmp_path: Path,
) -> None:
    """Different failures, different types: one is 'record it', the other is 'you changed'."""
    await record_persona(PersonaName.COOPERATIVE, tmp_path)
    replayer = ConversationReplayer.from_dir(tmp_path)

    with pytest.raises(ConversationNotRecordedError, match="verbose"):
        await replayer.reply(
            persona=PersonaName.VERBOSE,
            seed=SCRIPTED_SEED,
            original_quote=scripted_quote(),
            chase_message=SCRIPTED_CHASES[0],
            round_no=1,
        )


# ------------------------------------------------------------------ replay is free


async def test_replaying_makes_zero_model_calls(tmp_path: Path) -> None:
    """Counted on the client, not read off a cost: zero cost is also what a bug reads."""
    client = CountingLLMClient()
    await record_persona(PersonaName.COOPERATIVE, tmp_path, llm=client)
    calls_to_record = client.text_calls
    assert calls_to_record == len(SCRIPTED_CHASES)

    replayer = ConversationReplayer.from_dir(tmp_path)
    clock = VirtualClock(SCRIPTED_START)
    await run_scripted_conversation(replayer, persona=PersonaName.COOPERATIVE, clock=clock)

    assert client.text_calls == calls_to_record
    assert client.structured_calls == 0


async def test_a_replayed_reply_reports_no_model_call(tmp_path: Path) -> None:
    """Replay dispatched nothing and must not put phantom money in the cost report."""
    client = CountingLLMClient()
    recorded = await record_persona(PersonaName.COOPERATIVE, tmp_path, llm=client)
    assert recorded.model_calls == len(SCRIPTED_CHASES)
    assert recorded.cost_usd > Decimal("0")

    replayer = ConversationReplayer.from_dir(tmp_path)
    outcome = await replayer.reply(
        persona=PersonaName.COOPERATIVE,
        seed=SCRIPTED_SEED,
        original_quote=scripted_quote(),
        chase_message=SCRIPTED_CHASES[0],
        round_no=1,
    )
    assert isinstance(outcome, SupplierReply)
    assert outcome.model_call is None
    # The recording's real cost is still a property of the artefact.
    assert replayer.conversation(PersonaName.COOPERATIVE, SCRIPTED_SEED) == recorded


# ----------------------------------------------------------------- the same interface


def test_the_three_sources_share_one_signature() -> None:
    """A wrapper that widened seam I7 would be a hole in the information boundary."""
    signatures = [
        inspect.signature(SupplierSimulator.reply),
        inspect.signature(ConversationRecorder.reply),
        inspect.signature(ConversationReplayer.reply),
    ]
    reference = signatures[0]
    for signature in signatures[1:]:
        assert list(signature.parameters) == list(reference.parameters)
        assert [p.kind for p in signature.parameters.values()] == [
            p.kind for p in reference.parameters.values()
        ]
    for signature in signatures:
        assert not any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in signature.parameters.values()
        )


@pytest.mark.parametrize(
    "forbidden",
    ["outstanding_fields", "confidence", "risk_findings", "budget", "state", "policy"],
)
async def test_no_wrapper_accepts_agent_internal_state(
    forbidden: str,
    tmp_path: Path,
) -> None:
    recorder = ConversationRecorder(
        SupplierSimulator(), clock=VirtualClock(SCRIPTED_START), directory=tmp_path
    )
    replayer = ConversationReplayer([])
    arguments: dict[str, Any] = {
        "persona": PersonaName.COOPERATIVE,
        "seed": SCRIPTED_SEED,
        "original_quote": scripted_quote(),
        "chase_message": SCRIPTED_CHASES[0],
        "round_no": 1,
        forbidden: object(),
    }
    for source in (recorder, replayer):
        with pytest.raises(TypeError):
            await source.reply(**arguments)


# ------------------------------------------------------------------------- the factory


def test_the_factory_selects_the_replayer_in_replay_mode() -> None:
    settings = load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})
    source = build_conversation_source(settings, directory=COMMITTED_DIR)
    assert isinstance(source, ConversationReplayer)
    assert len(source.conversations) == len(PersonaName)


def test_the_factory_selects_the_recorder_in_record_mode(tmp_path: Path) -> None:
    settings = load_settings(
        config_file=CONFIG_FILE, llm={"mode": "record", "api_key": "test-key-not-used"}
    )
    source = build_conversation_source(
        settings,
        clock=VirtualClock(SCRIPTED_START),
        directory=tmp_path,
        llm=CountingLLMClient(),
    )
    assert isinstance(source, ConversationRecorder)


def test_the_factory_selects_the_live_simulator_in_live_mode() -> None:
    settings = load_settings(
        config_file=CONFIG_FILE, llm={"mode": "live", "api_key": "test-key-not-used"}
    )
    source = build_conversation_source(settings, llm=CountingLLMClient())
    assert isinstance(source, SupplierSimulator)


def test_recording_without_a_clock_is_refused() -> None:
    """The transcript's virtual timestamps come from a clock; inventing them is seam I1's bug."""
    settings = load_settings(
        config_file=CONFIG_FILE, llm={"mode": "record", "api_key": "test-key-not-used"}
    )
    with pytest.raises(ValueError, match="needs a clock"):
        build_conversation_source(settings, llm=CountingLLMClient())


def test_the_conversations_directory_follows_the_fixtures_directory(tmp_path: Path) -> None:
    settings = load_settings(
        config_file=CONFIG_FILE, llm={"mode": "replay", "fixtures_dir": str(tmp_path / "llm")}
    )
    assert conversations_dir(settings) == tmp_path / "conversations"
    assert conversations_dir() == DEFAULT_CONVERSATIONS_DIR


# ----------------------------------------------------------- the committed fixtures


@pytest.mark.parametrize("persona", list(PersonaName))
def test_every_persona_has_a_committed_fixture_that_round_trips(persona: PersonaName) -> None:
    path = conversation_path(persona, SCRIPTED_SEED, directory=COMMITTED_DIR)
    assert path.exists(), f"{path} is missing; record it with scripts/record_conversations.py"
    payload = committed_payload(persona)
    conversation = Conversation.from_dict(payload)
    assert conversation.to_dict() == payload
    assert conversation.persona is persona
    assert conversation.seed == SCRIPTED_SEED
    assert conversation.rounds == ROUNDS_BUDGET
    assert payload["version"] == FIXTURE_VERSION


@pytest.mark.parametrize("persona", list(PersonaName))
def test_the_committed_fixtures_match_the_code_that_produced_them(persona: PersonaName) -> None:
    """A fixture recorded against a different chase or quote is not this scenario.

    AGENT_CONTRACT §3.1: fixtures are committed with the code that produced them,
    so this is the guard that says when they stopped agreeing.
    """
    conversation = committed(persona)
    assert tuple(turn.chase.body for turn in conversation.turns) == SCRIPTED_CHASES
    assert conversation.quote == scripted_quote()
    assert conversation.started_at_virtual == SCRIPTED_START


@pytest.mark.parametrize("persona", list(PersonaName))
def test_every_committed_reply_was_phrased_by_the_model(persona: PersonaName) -> None:
    """The point of paying for these fixtures is the prose. Silence costs nothing.

    ``silent`` never writes back, so it has no calls and no cost — which is what
    makes it the control for this assertion rather than an exception to it.
    """
    conversation = committed(persona)
    replies = [turn for turn in conversation.turns if turn.replied]
    assert conversation.model_calls == len(replies)
    if persona is PersonaName.SILENT:
        assert replies == []
        assert conversation.cost_usd == Decimal("0")
    else:
        assert conversation.cost_usd > Decimal("0")


def test_the_silent_recording_carries_a_duration_the_scheduler_can_use() -> None:
    """`silent` must blow `agent.time_budget_hours` without waiting five real days."""
    conversation = committed(PersonaName.SILENT)
    outcomes = [turn.outcome for turn in conversation.turns]
    assert all(isinstance(outcome, Silence) for outcome in outcomes)
    for turn in conversation.turns:
        sent = turn.chase.sent_at_virtual
        assert sent is not None
        assert turn.duration_virtual > timedelta(0)
        assert turn.outcome_at_virtual == sent + turn.duration_virtual
    assert conversation.elapsed_virtual > TIME_BUDGET
    # The first silence alone already exceeds the budget, so the escalation is
    # reachable in round 1 and does not depend on three rounds being run.
    assert conversation.turns[0].duration_virtual > TIME_BUDGET


def test_the_contradictory_recording_revises_a_price_it_already_gave() -> None:
    """WAVE_4_REPORT §2c: this is the second price `PRICE_REVISED_MID_THREAD` never had."""
    conversation = committed(PersonaName.CONTRADICTORY)
    original = scripted_quote().lines[0].unit_price
    prices: list[Decimal] = []
    for turn in conversation.turns:
        outcome = turn.outcome
        assert isinstance(outcome, SupplierReply)
        value = outcome.value_for(1, "unit_price")
        if value is not None:
            assert isinstance(value, Decimal)
            prices.append(value)

    assert len(prices) >= 2
    assert original is not None
    assert prices[0] != original
    assert len(set(prices)) == len(prices), "a revision equal to the last price is not a revision"


def test_the_evasive_recording_never_states_a_price() -> None:
    """Every scripted chase asks for price; the persona deflects in all three rounds."""
    conversation = committed(PersonaName.EVASIVE_ON_PRICE)
    for turn in conversation.turns:
        outcome = turn.outcome
        assert isinstance(outcome, SupplierReply)
        assert outcome.value_for(1, "unit_price") is None
        assert outcome.value_for(2, "unit_price") is None
        assert outcome.body.strip(), "a deflection is still a reply, not a silence"


def test_the_committed_conversations_are_replayable_as_one_directory() -> None:
    replayer = ConversationReplayer.from_dir(COMMITTED_DIR)
    assert set(replayer.conversations) == {(persona, SCRIPTED_SEED) for persona in PersonaName}


@pytest.mark.parametrize("persona", list(PersonaName))
async def test_the_committed_history_feeds_the_next_round(persona: PersonaName) -> None:
    """`history_before` is what a mid-conversation eval hands the simulator."""
    conversation = committed(persona)
    assert conversation.history_before(1) == ()
    history = conversation.history_before(ROUNDS_BUDGET)
    assert all(isinstance(message, Message) for message in history)
    replies_before_last = sum(1 for turn in conversation.turns[:-1] if turn.replied)
    assert len(history) == (ROUNDS_BUDGET - 1) + replies_before_last


# --------------------------------------------------------------- fixture invariants


def test_a_turn_whose_timestamps_contradict_its_duration_is_refused() -> None:
    """Two halves of a fixture disagreeing about time is a scenario that replays wrong."""
    start = datetime(2026, 2, 2, 9, 0, tzinfo=UTC)
    silence = Silence(
        persona=PersonaName.SILENT,
        seed=1,
        round_no=1,
        duration_virtual=timedelta(hours=48),
    )
    with pytest.raises(ValueError, match="does not equal"):
        ConversationTurn(
            round_no=1,
            chase=Message.chase("chase", round_no=1, sent_at_virtual=start),
            outcome=silence,
            outcome_at_virtual=start + timedelta(hours=1),
        )


def test_a_conversation_with_no_turns_is_refused() -> None:
    with pytest.raises(ValueError, match="not a recording"):
        Conversation(persona=PersonaName.COOPERATIVE, seed=1, quote=scripted_quote(), turns=())


def test_an_unreadable_fixture_version_is_refused() -> None:
    payload = committed_payload(PersonaName.COOPERATIVE)
    payload["version"] = FIXTURE_VERSION + 1
    with pytest.raises(ValueError, match="Re-record"):
        Conversation.from_dict(payload)


def test_rounds_must_be_contiguous_and_in_order(tmp_path: Path) -> None:
    conversation = committed(PersonaName.COOPERATIVE)
    with pytest.raises(ValueError, match="1..N in order"):
        Conversation(
            persona=conversation.persona,
            seed=conversation.seed,
            quote=conversation.quote,
            turns=(conversation.turns[0], conversation.turns[2]),
        )

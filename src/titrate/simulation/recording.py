"""Conversation recording and replay — plan.md Prompt 25.

A multi-round scenario is the only way the agent loop can be regression-tested:
one round tells you nothing about whether ``consecutive_no_progress`` increments,
whether the merge keeps round 1's value when round 2 contradicts it, or whether
the round budget expires into an escalation. But a live multi-round scenario is
seven personas × three rounds of billed prose, and something that costs money
every time CI runs is something CI will eventually stop running.

So a conversation is recorded once and replayed for ever after. What that buys is
in :class:`ConversationReplayer`: free, instant, and — because
:class:`~titrate.simulation.simulator.SupplierSimulator` already decides
*structure* by seeded RNG before any call — byte-identical to what was recorded.

**Divergence is the signal, not the noise.** A replayer that served the next
recorded reply whatever it was handed would make the whole conversation suite
meaningless: the agent's drafter could start asking for entirely different fields
and every test would still pass, because the supplier's answers were canned.
:class:`ConversationDivergence` therefore fires the moment the chase text stops
matching the recording, and it carries **both** texts — the recorded one and the
one just sent — because "the conversation diverged" is useless and "you used to
ask for shelf life and now you ask for lead time" is a bug report.

**The chases here are scripted, and that is a Wave 5 stand-in.** The real chase
drafter is Wave 6 (plan.md Prompt 27); it does not exist yet. Rather than record
against prose nobody can reproduce, :data:`SCRIPTED_CHASES` is a fixed template
per round naming the fields it asks for, chosen so that every persona's documented
behaviour is exercised — price is asked for in all three rounds so
``evasive_on_price`` can refuse three times, shelf life and lead time are asked
for together so ``misunderstands`` has a plausible confusion to make, and line 1
carries a price so ``contradictory`` has something to revise. **Wave 6 may
re-record these conversations against real drafts**; the fixture format does not
change when it does, and the divergence error is what will tell it which
conversations moved.

Three things share one signature — :class:`~titrate.simulation.simulator.SupplierSimulator`,
:class:`ConversationRecorder` and :class:`ConversationReplayer` — so a caller
never learns which one it holds. ``tests/simulation/test_conversations.py``
asserts that on ``inspect.signature`` rather than trusting it, because seam I7's
information boundary has to survive the wrapper: a recorder that accepted one
extra keyword would be a hole in the boundary the simulator's own signature test
is guarding.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Protocol

from titrate.domain.enums import PersonaName
from titrate.domain.schemas import DosageForm, ExtractedLine, QuoteDocument
from titrate.infra.clock import Clock, VirtualClock
from titrate.infra.config import Settings
from titrate.infra.llm.base import LLMClient
from titrate.infra.llm.hashing import normalise_text
from titrate.simulation.messages import (
    Message,
    MessageRole,
    ReplyOutcome,
    Silence,
    SupplierReply,
    outcome_from_dict,
)
from titrate.simulation.personas import Persona, persona_for
from titrate.simulation.simulator import SupplierSimulator

__all__ = [
    "DEFAULT_CONVERSATIONS_DIR",
    "FIXTURE_VERSION",
    "SCRIPTED_CHASES",
    "SCRIPTED_CHASE_INTERVAL",
    "SCRIPTED_SEED",
    "SCRIPTED_START",
    "Conversation",
    "ConversationDivergence",
    "ConversationNotRecordedError",
    "ConversationRecorder",
    "ConversationReplayer",
    "ConversationSource",
    "build_conversation_source",
    "conversation_path",
    "conversations_dir",
    "run_scripted_conversation",
    "scripted_quote",
    "without_model_call",
]

#: Bumped only when an old fixture can no longer be read. Every file carries it,
#: so a format change is a loud load error rather than a wrong replay.
FIXTURE_VERSION: Final = 1

#: Beside ``fixtures/llm/`` rather than inside it: these are conversations, not
#: model-call fixtures, and the LLM replay layer indexes its directory by hash.
DEFAULT_CONVERSATIONS_DIR: Final = Path("fixtures/conversations")


# ------------------------------------------------------------------- the transcript


@dataclass(frozen=True, slots=True)
class ConversationTurn:
    """One chase and what came back — a reply, or a silence with a length.

    ``outcome_at_virtual`` is not decoration. The Wave 6 scheduler wakes on it:
    for a reply it is when the mail landed, for a silence it is when the agent
    gives up waiting and chases again. The invariant below ties it to the
    duration the outcome itself carries, so a hand-edited fixture cannot claim a
    48-hour silence between two timestamps an hour apart — the two halves of a
    fixture that disagree about time would produce a scenario that runs
    differently from the one that was recorded.
    """

    round_no: int
    chase: Message
    outcome: ReplyOutcome
    outcome_at_virtual: datetime

    def __post_init__(self) -> None:
        if self.round_no < 1:
            raise ValueError(f"a conversation round is 1-based; got {self.round_no}")
        if self.chase.role is not MessageRole.AGENT:
            raise ValueError("the chase of a turn must be an agent message")
        if self.chase.round_no != self.round_no or self.outcome.round_no != self.round_no:
            raise ValueError(
                f"turn {self.round_no} holds a chase for round {self.chase.round_no} and an "
                f"outcome for round {self.outcome.round_no}"
            )
        sent = self.chase.sent_at_virtual
        if sent is None:
            raise ValueError("a recorded chase must carry sent_at_virtual")
        if self.outcome_at_virtual.tzinfo is None:
            raise ValueError(
                f"outcome_at_virtual must be tz-aware; got {self.outcome_at_virtual!r}"
            )
        if self.outcome_at_virtual != sent + self.duration_virtual:
            raise ValueError(
                f"round {self.round_no}: outcome_at_virtual {self.outcome_at_virtual.isoformat()} "
                f"does not equal the chase at {sent.isoformat()} plus the outcome's own "
                f"{self.duration_virtual}"
            )

    @property
    def duration_virtual(self) -> timedelta:
        """How long the supplier took — to answer, or to keep not answering."""
        if isinstance(self.outcome, Silence):
            return self.outcome.duration_virtual
        return self.outcome.delay_virtual

    @property
    def replied(self) -> bool:
        return isinstance(self.outcome, SupplierReply)

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_no": self.round_no,
            "chase": self.chase.to_dict(),
            "outcome": self.outcome.to_dict(),
            "outcome_at_virtual": self.outcome_at_virtual.isoformat(),
            # Derived, and written anyway: this is the number a reader of the
            # fixture is looking for, and __post_init__ refuses to load a file
            # where it disagrees with the timestamps.
            "duration_seconds": int(self.duration_virtual.total_seconds()),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> ConversationTurn:
        return cls(
            round_no=int(payload["round_no"]),
            chase=Message.from_dict(payload["chase"]),
            outcome=outcome_from_dict(payload["outcome"]),
            outcome_at_virtual=datetime.fromisoformat(str(payload["outcome_at_virtual"])),
        )


@dataclass(frozen=True, slots=True)
class Conversation:
    """One persona's whole exchange at one seed — the committed artefact.

    The quote is stored with the turns rather than referenced by id. A
    conversation is only reproducible against the document it was recorded
    against — the simulator restates values the document already carries and
    invents only the ones it does not — so a fixture that named a corpus file
    would silently change meaning the day that file was re-rendered.
    """

    persona: PersonaName
    seed: int
    quote: QuoteDocument
    turns: tuple[ConversationTurn, ...]

    def __post_init__(self) -> None:
        if not self.turns:
            raise ValueError("a conversation with no turns is not a recording")
        expected = list(range(1, len(self.turns) + 1))
        actual = [turn.round_no for turn in self.turns]
        if actual != expected:
            raise ValueError(f"conversation rounds must run 1..N in order; got {actual}")
        for earlier, later in zip(self.turns, self.turns[1:], strict=False):
            sent = later.chase.sent_at_virtual
            assert sent is not None  # ConversationTurn refuses a chase without one
            if sent < earlier.outcome_at_virtual:
                raise ValueError(
                    f"round {later.round_no} was chased at {sent.isoformat()}, before round "
                    f"{earlier.round_no} finished at {earlier.outcome_at_virtual.isoformat()}"
                )

    @property
    def rounds(self) -> int:
        return len(self.turns)

    @property
    def started_at_virtual(self) -> datetime:
        sent = self.turns[0].chase.sent_at_virtual
        assert sent is not None
        return sent

    @property
    def ended_at_virtual(self) -> datetime:
        return self.turns[-1].outcome_at_virtual

    @property
    def elapsed_virtual(self) -> timedelta:
        """Virtual time from the first chase to the last outcome.

        The number the ``silent`` persona exists to push past
        ``agent.time_budget_hours``.
        """
        return self.ended_at_virtual - self.started_at_virtual

    @property
    def model_calls(self) -> int:
        """How many billed calls the *recording* made. Replay adds none."""
        return sum(
            1
            for turn in self.turns
            if isinstance(turn.outcome, SupplierReply) and turn.outcome.model_call is not None
        )

    @property
    def cost_usd(self) -> Decimal:
        total = Decimal("0")
        for turn in self.turns:
            outcome = turn.outcome
            if isinstance(outcome, SupplierReply) and outcome.model_call is not None:
                total += outcome.model_call.cost_usd
        return total

    def turn(self, round_no: int) -> ConversationTurn | None:
        for item in self.turns:
            if item.round_no == round_no:
                return item
        return None

    def history_before(self, round_no: int) -> tuple[Message, ...]:
        """The thread as it stood when round ``round_no`` was chased.

        Silences contribute nothing, because a supplier who did not write did not
        put a message in the thread — which is exactly why the agent cannot tell
        ``silent`` from a lost email without the clock.
        """
        messages: list[Message] = []
        for item in self.turns:
            if item.round_no >= round_no:
                break
            messages.append(item.chase)
            if isinstance(item.outcome, SupplierReply):
                messages.append(
                    Message.from_reply(item.outcome, sent_at_virtual=item.outcome_at_virtual)
                )
        return tuple(messages)

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": FIXTURE_VERSION,
            "persona": self.persona.value,
            "seed": self.seed,
            "started_at_virtual": self.started_at_virtual.isoformat(),
            "ended_at_virtual": self.ended_at_virtual.isoformat(),
            "rounds": self.rounds,
            "model_calls": self.model_calls,
            "cost_usd": str(self.cost_usd),
            "quote": self.quote.model_dump(mode="json"),
            "turns": [turn.to_dict() for turn in self.turns],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Conversation:
        version = int(payload.get("version", 0))
        if version != FIXTURE_VERSION:
            raise ValueError(
                f"conversation fixture is version {version}; this build reads "
                f"version {FIXTURE_VERSION}. Re-record rather than hand-edit."
            )
        return cls(
            persona=PersonaName(payload["persona"]),
            seed=int(payload["seed"]),
            quote=QuoteDocument.model_validate(payload["quote"]),
            turns=tuple(ConversationTurn.from_dict(item) for item in payload["turns"]),
        )

    @classmethod
    def load(cls, path: Path) -> Conversation:
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))

    def save(self, path: Path) -> None:
        """Write atomically: a fixture half-written by an interrupted paid run is
        worse than no fixture, because it looks like one."""
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        os.replace(temporary, path)


def conversation_path(
    persona: Persona | PersonaName | str, seed: int, *, directory: Path | None = None
) -> Path:
    """``{persona}_{seed}.json`` — plan.md Prompt 25's naming, unchanged."""
    name = _persona_name(persona)
    return (directory or DEFAULT_CONVERSATIONS_DIR) / f"{name.value}_{seed}.json"


def conversations_dir(settings: Settings | None = None) -> Path:
    """Where conversations live, derived from ``llm.fixtures_dir`` rather than pinned.

    A run pointed at a temporary fixtures directory — which is how the recorder is
    tested — must not write into the committed one, and deriving rather than
    hard-coding is what makes that automatic.
    """
    if settings is None:
        return DEFAULT_CONVERSATIONS_DIR
    return Path(settings.llm.fixtures_dir).parent / "conversations"


# ------------------------------------------------------------------------ divergence


class ConversationNotRecordedError(LookupError):
    """No fixture for this ``(persona, seed)`` at all — a missing artefact, not a drift."""


class ConversationDivergence(RuntimeError):  # noqa: N818 - the name plan.md Prompt 25 gives it
    """The agent sent a chase the recording does not contain.

    Carries the recorded chase and the sent one, both in full and both in the
    message, because the only useful form of this error is a diff. Truncating
    either would leave the reader running the scenario by hand to find out what
    changed, and the agent's chase text is a few lines long.
    """

    def __init__(
        self,
        *,
        persona: PersonaName,
        seed: int,
        round_no: int,
        actual: str,
        expected: str | None,
        rounds_recorded: int,
    ) -> None:
        self.persona = persona
        self.seed = seed
        self.round_no = round_no
        self.actual = actual
        self.expected = expected
        self.rounds_recorded = rounds_recorded
        if expected is None:
            headline = (
                f"the recording holds {rounds_recorded} round(s) and the agent chased "
                f"round {round_no}"
            )
            recorded = f"expected chase: <no round {round_no} was recorded>"
        else:
            headline = f"the chase for round {round_no} is not the one that was recorded"
            recorded = f"expected chase: {expected}"
        super().__init__(
            f"conversation {persona.value}/{seed} diverged at round {round_no}: {headline}.\n"
            f"  {recorded}\n"
            f"  actual chase:   {actual}\n"
            "Divergence means the agent's behaviour changed. Re-record deliberately "
            "(scripts/record_conversations.py) — do not relax the comparison."
        )


# --------------------------------------------------------------------- the interface


class ConversationSource(Protocol):
    """Seam I7's shape, which the live simulator, the recorder and the replayer share.

    Deliberately identical to
    :meth:`titrate.simulation.simulator.SupplierSimulator.reply` down to the
    keyword-only-ness: the information boundary is enforced by the parameter list,
    so a wrapper that widened it would be a hole in the boundary rather than a
    convenience.
    """

    async def reply(
        self,
        *,
        persona: Persona | PersonaName | str,
        seed: int,
        original_quote: QuoteDocument,
        chase_message: str,
        round_no: int,
        history: Sequence[Message] = (),
    ) -> ReplyOutcome: ...


def without_model_call(outcome: ReplyOutcome) -> ReplyOutcome:
    """The same outcome with its ``model_call`` dropped.

    What the replayer returns. Replay dispatched nothing, and a replayed reply
    that reported the recording's ``ModelCall`` would put money into spec §10.2's
    per-stage cost attribution that nobody spent — so a CI run of the conversation
    suite would appear to cost a few cents every time. The recording's real cost
    stays on :attr:`Conversation.cost_usd`, which is a property of the artefact
    rather than of the run replaying it.
    """
    if isinstance(outcome, SupplierReply) and outcome.model_call is not None:
        return replace(outcome, model_call=None)
    return outcome


# ----------------------------------------------------------------------- recording


class ConversationRecorder:
    """Wraps a simulator, keeps the transcript, writes it after every turn.

    Writing per turn rather than at the end is a cost decision: a recording run
    dispatches billed calls, and an exception in round 3 must not throw away the
    two rounds already paid for.

    The clock is read, never advanced. Advancing it is the caller's business —
    Wave 6's scheduler in production, :func:`run_scripted_conversation` here — and
    a recorder that moved a shared ``VirtualClock`` on its own would make the
    system behave differently while it was being recorded, which is the one thing
    a recorder must never do.
    """

    def __init__(
        self,
        simulator: ConversationSource,
        *,
        clock: Clock,
        directory: Path | None = None,
    ) -> None:
        self._simulator = simulator
        self._clock = clock
        self._directory = directory or DEFAULT_CONVERSATIONS_DIR
        self._conversations: dict[tuple[PersonaName, int], Conversation] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def conversations(self) -> Mapping[tuple[PersonaName, int], Conversation]:
        return dict(self._conversations)

    def conversation(
        self,
        persona: Persona | PersonaName | str,
        seed: int,
    ) -> Conversation | None:
        return self._conversations.get((_persona_name(persona), seed))

    async def reply(
        self,
        *,
        persona: Persona | PersonaName | str,
        seed: int,
        original_quote: QuoteDocument,
        chase_message: str,
        round_no: int,
        history: Sequence[Message] = (),
    ) -> ReplyOutcome:
        sent_at = self._clock.now()
        outcome = await self._simulator.reply(
            persona=persona,
            seed=seed,
            original_quote=original_quote,
            chase_message=chase_message,
            round_no=round_no,
            history=history,
        )
        name = _persona_name(persona)
        turn = ConversationTurn(
            round_no=round_no,
            chase=Message.chase(chase_message, round_no=round_no, sent_at_virtual=sent_at),
            outcome=outcome,
            outcome_at_virtual=sent_at + _duration_of(outcome),
        )
        self._append(name, seed, quote=original_quote, turn=turn)
        return outcome

    def _append(
        self, persona: PersonaName, seed: int, *, quote: QuoteDocument, turn: ConversationTurn
    ) -> None:
        key = (persona, seed)
        existing = self._conversations.get(key)
        if existing is None:
            conversation = Conversation(persona=persona, seed=seed, quote=quote, turns=(turn,))
        else:
            if existing.quote != quote:
                # Two documents in one transcript would make the fixture
                # unreproducible: the simulator restates values the quote already
                # carries, so a different quote is a different conversation.
                raise ValueError(
                    f"conversation {persona.value}/{seed} was recorded against one quote and "
                    f"round {turn.round_no} arrived with a different one"
                )
            conversation = replace(existing, turns=(*existing.turns, turn))
        self._conversations[key] = conversation
        conversation.save(conversation_path(persona, seed, directory=self._directory))


# ------------------------------------------------------------------------- replaying


class ConversationReplayer:
    """Serves recorded turns. Holds no model client and can dispatch nothing.

    Lookup is by ``(persona, seed, round_no)`` rather than by a cursor that must
    be walked from round 1. That mirrors the simulator, which keys its RNG on the
    round for the same reason (``simulator._rng_for``): an eval harness has to be
    able to start a case at round 3 without replaying rounds 1 and 2.

    ``original_quote`` and ``history`` are accepted and ignored — the recording
    already contains the outcome they produced. The chase text is the one input
    that is verified, because it is the one the agent generates and therefore the
    one that can change underneath a passing test.
    """

    def __init__(self, conversations: Iterable[Conversation]) -> None:
        self._conversations: dict[tuple[PersonaName, int], Conversation] = {}
        for conversation in conversations:
            key = (conversation.persona, conversation.seed)
            if key in self._conversations:
                raise ValueError(f"two recordings for {conversation.persona.value}/{key[1]}")
            self._conversations[key] = conversation
        self.served = 0

    @classmethod
    def from_dir(cls, directory: Path | None = None) -> ConversationReplayer:
        root = directory or DEFAULT_CONVERSATIONS_DIR
        paths = sorted(root.glob("*.json")) if root.is_dir() else []
        return cls(Conversation.load(path) for path in paths)

    @property
    def conversations(self) -> Mapping[tuple[PersonaName, int], Conversation]:
        return dict(self._conversations)

    def conversation(
        self,
        persona: Persona | PersonaName | str,
        seed: int,
    ) -> Conversation | None:
        return self._conversations.get((_persona_name(persona), seed))

    async def reply(
        self,
        *,
        persona: Persona | PersonaName | str,
        seed: int,
        original_quote: QuoteDocument,
        chase_message: str,
        round_no: int,
        history: Sequence[Message] = (),
    ) -> ReplyOutcome:
        name = _persona_name(persona)
        conversation = self._conversations.get((name, seed))
        if conversation is None:
            raise ConversationNotRecordedError(
                f"no recorded conversation for {name.value}/{seed}. "
                f"Expected {conversation_path(name, seed)}; "
                "record it with scripts/record_conversations.py."
            )
        turn = conversation.turn(round_no)
        if turn is None:
            raise ConversationDivergence(
                persona=name,
                seed=seed,
                round_no=round_no,
                actual=chase_message,
                expected=None,
                rounds_recorded=conversation.rounds,
            )
        if normalise_text(turn.chase.body) != normalise_text(chase_message):
            # Whitespace-insensitive and nothing else. The same normalisation the
            # LLM replay layer hashes with, so "the same chase" means one thing in
            # both layers; anything looser would let a reworded chase replay a
            # reply that no longer answers it.
            raise ConversationDivergence(
                persona=name,
                seed=seed,
                round_no=round_no,
                actual=chase_message,
                expected=turn.chase.body,
                rounds_recorded=conversation.rounds,
            )
        self.served += 1
        return without_model_call(turn.outcome)


# --------------------------------------------------------------------------- factory


def build_conversation_source(
    settings: Settings,
    *,
    clock: Clock | None = None,
    directory: Path | None = None,
    llm: LLMClient | None = None,
) -> ConversationSource:
    """Recorder, replayer or live simulator — chosen by ``llm.mode``, like the client.

    Matching the LLM client's switch rather than adding a second one is the point:
    there is exactly one place in the system that decides whether this process may
    spend money, and a conversation source that could dispatch while
    ``llm.mode == "replay"`` would be a way around it.
    """
    mode = settings.llm.mode
    root = directory if directory is not None else conversations_dir(settings)

    if mode == "replay":
        return ConversationReplayer.from_dir(root)

    client = llm if llm is not None else _live_client(settings)
    simulator = SupplierSimulator(client)

    if mode == "record":
        if clock is None:
            raise ValueError(
                "recording a conversation needs a clock: the transcript's virtual "
                "timestamps are read from it, and inventing them here would be the "
                "fake timing seam I1 exists to prevent"
            )
        return ConversationRecorder(simulator, clock=clock, directory=root)

    if mode == "live":
        # Live runs the real simulator and writes nothing. A live run that also
        # recorded would let an unreviewed conversation reach the committed
        # fixtures as a side effect of a demo.
        return simulator

    raise ValueError(f"unknown llm.mode: {mode!r} (expected live, record or replay)")


def _live_client(settings: Settings) -> LLMClient:
    # Imported here rather than at module scope: build_llm_client reaches the
    # anthropic adapter, and a replay-mode import of this module must not need it.
    from titrate.infra.llm.factory import build_llm_client

    return build_llm_client(settings)


# ------------------------------------------------------------- the scripted scenario

#: Fixed, and arbitrary beyond that. Changing it invalidates every fixture in
#: ``fixtures/conversations/`` and costs real money to re-record.
SCRIPTED_SEED: Final = 20260817

#: Virtual, so the transcripts are identical whenever they are re-recorded. Well
#: inside the seeded suppliers' approval windows (WAVE_4_REPORT §2c: Levant lapses
#: on 2026-07-02, which is a Wave 6 demo affordance and not something a
#: conversation fixture should be sitting on top of).
SCRIPTED_START: Final = datetime(2026, 2, 2, 9, 0, tzinfo=UTC)

#: ``agent.chase_interval_hours``. The gap the driver leaves after a reply lands
#: before it sends the next chase.
SCRIPTED_CHASE_INTERVAL: Final = timedelta(hours=48)

#: One chase per round, ``agent.rounds_budget`` of them. Each names its fields in
#: the words :data:`titrate.simulation.simulator.FIELD_CUES` recognises, because
#: the simulator reads the request out of the prose — that is seam I7's whole
#: point — and a chase whose fields do not parse would produce seven personas all
#: supplying nothing and a fixture set that looked fine.
#:
#: Round 1 asks for price, shelf life and lead time together: shelf life and lead
#: time are ``CONFUSABLE_WITH`` each other, which is what gives ``misunderstands``
#: a plausible mistake to make. Every round asks about price, so
#: ``evasive_on_price`` has to deflect three times and ``consecutive_no_progress``
#: can reach the round budget. Round 2 names no line, so it addresses both lines
#: of the quote.
SCRIPTED_CHASES: Final[tuple[str, ...]] = (
    "Dear Sir or Madam,\n\n"
    "Thank you for your offer. Before we can proceed to purchase order I need "
    "three things confirmed for line 1: your unit price, the remaining shelf life "
    "at the point of shipment, and your lead time in days.\n\n"
    "Kind regards,\nProcurement",
    "Dear Sir or Madam,\n\n"
    "Following up on my message of last week, which I appreciate may have been "
    "missed. Could you please confirm the unit price and the pack size, and let me "
    "know what quantity you are able to release from stock?\n\n"
    "Kind regards,\nProcurement",
    "Dear Sir or Madam,\n\n"
    "This is my final follow-up on this enquiry. To keep line 1 in the current "
    "tender I still need your unit price and your delivery terms.\n\n"
    "Kind regards,\nProcurement",
)


def scripted_quote() -> QuoteDocument:
    """The document all seven conversations are recorded against.

    Line 1 carries a price so ``contradictory`` has one to revise — that is the
    mechanism WAVE_4_REPORT §2c records as missing, since the 120-quote corpus is
    all first contact and ``PRICE_REVISED_MID_THREAD`` has never had a second
    price to fire on. Line 2 carries none, so there is something for a persona to
    genuinely supply rather than restate.
    """
    return QuoteDocument(
        supplier_ref="SUP-CONV",
        quote_ref="Q-CONV-1",
        currency="USD",
        lines=[
            ExtractedLine(
                line_no=1,
                product_text="Amoxicillin 500 mg capsules, blister",
                inn="amoxicillin",
                strength_value=Decimal("500"),
                strength_unit="mg",
                dosage_form=DosageForm.CAPSULE,
                pack_size=100,
                unit_price=Decimal("2.5000"),
                quantity=10_000,
            ),
            ExtractedLine(
                line_no=2,
                product_text="Metformin 850 mg film-coated tablets",
                inn="metformin",
                strength_value=Decimal("850"),
                strength_unit="mg",
                dosage_form=DosageForm.TABLET,
            ),
        ],
    )


async def run_scripted_conversation(
    source: ConversationSource,
    *,
    persona: Persona | PersonaName | str,
    seed: int = SCRIPTED_SEED,
    quote: QuoteDocument | None = None,
    chases: Sequence[str] = SCRIPTED_CHASES,
    clock: VirtualClock,
    chase_interval: timedelta = SCRIPTED_CHASE_INTERVAL,
) -> tuple[ReplyOutcome, ...]:
    """Drive one whole exchange, advancing virtual time the way a scheduler would.

    A stand-in for Wave 6's scheduler, and small on purpose: it advances by the
    outcome's own duration — a reply's delay, a silence's length — and then by the
    chase interval, so the timestamps in a recording are the ones the scheduler
    will produce rather than a rounder set invented here.

    The same function drives the recorder and the replayer, which is what makes
    "recording then replaying yields identical behaviour" a comparison of two runs
    of one driver rather than of two hand-written scripts.
    """
    document = quote if quote is not None else scripted_quote()
    history: list[Message] = []
    outcomes: list[ReplyOutcome] = []

    for round_no, chase in enumerate(chases, start=1):
        outcome = await source.reply(
            persona=persona,
            seed=seed,
            original_quote=document,
            chase_message=chase,
            round_no=round_no,
            history=tuple(history),
        )
        history.append(Message.chase(chase, round_no=round_no, sent_at_virtual=clock.now()))
        clock.advance(_duration_of(outcome))
        if isinstance(outcome, SupplierReply):
            history.append(Message.from_reply(outcome, sent_at_virtual=clock.now()))
        clock.advance(chase_interval)
        outcomes.append(outcome)

    return tuple(outcomes)


# ------------------------------------------------------------------------- helpers


def _persona_name(persona: Persona | PersonaName | str) -> PersonaName:
    if isinstance(persona, Persona):
        return persona.name
    return persona_for(persona).name


def _duration_of(outcome: ReplyOutcome) -> timedelta:
    if isinstance(outcome, Silence):
        return outcome.duration_virtual
    return outcome.delay_virtual

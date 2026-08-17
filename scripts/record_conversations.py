#!/usr/bin/env python3
"""Record one full conversation per persona and commit them — plan.md Prompt 25.

Seven personas × three scripted chases is at most 21 ``simulation`` calls on
``claude-haiku-4-5``, and the ``silent`` persona makes none at all because it
never writes back. That is the cheapest recording pass in the project, and it is
still run behind two ceilings and a probe, because the habit is what has kept the
project inside $10.00.

Usage::

    # free: replays the committed LLM fixtures, verifies the conversations
    python scripts/record_conversations.py --verify

    # free: says how many calls have no fixture, dispatches nothing
    python scripts/record_conversations.py --replay-only

    # spends money — only under a task that says so, and check `make cost` first
    LLM__MODE=record python scripts/record_conversations.py --persona cooperative  # PROBE
    LLM__MODE=record python scripts/record_conversations.py                        # the rest

**Replay-first, record on miss.** ``RecordingLLMClient`` always dispatches, so a
run interrupted at persona 5 of 7 would re-buy the first four. With the replay
client in front, a pass is resumable, a completed pass costs nothing to re-run,
and the fixtures the committed conversations were recorded from are the fixtures
the suite replays.

**Two ceilings, not one.** ``infra.llm.budget`` refuses a call that would take
lifetime spend past $10.00. This script additionally refuses to *start* a call
once this run's own spend plus a conservative estimate would pass ``--max-spend``,
which defaults to this task's stated allowance. Neither may be raised to make a
run fit: if the allowance is not enough, that is a report, not a flag.

**What ``--verify`` proves.** It re-runs every persona through the LLM replay
client and compares the result, field by field, against the committed
conversation — so the assertion is not "a file exists" but "this file is what the
simulator produces today". It also drives the same scenario through
``ConversationReplayer``, which is the path CI takes and the one that raises
``ConversationDivergence`` when a chase moves.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final, Protocol, TextIO, cast

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    # Run straight from a checkout, without an editable install.
    sys.path.insert(0, str(REPO_ROOT / "src"))

from titrate.domain.enums import PersonaName  # noqa: E402
from titrate.infra.clock import VirtualClock  # noqa: E402
from titrate.infra.config import Settings, load_settings  # noqa: E402
from titrate.infra.llm.base import (  # noqa: E402
    Effort,
    LLMClient,
    Purpose,
    StructuredResult,
    TextResult,
)
from titrate.infra.llm.budget import estimate_cost  # noqa: E402
from titrate.infra.llm.errors import ReplayMissError  # noqa: E402
from titrate.infra.llm.factory import build_llm_client  # noqa: E402
from titrate.simulation.messages import Silence, SupplierReply  # noqa: E402
from titrate.simulation.recording import (  # noqa: E402
    SCRIPTED_CHASES,
    SCRIPTED_SEED,
    SCRIPTED_START,
    Conversation,
    ConversationRecorder,
    ConversationReplayer,
    conversation_path,
    conversations_dir,
    run_scripted_conversation,
    scripted_quote,
    without_model_call,
)
from titrate.simulation.simulator import SupplierSimulator  # noqa: E402

CONFIG_FILE = REPO_ROOT / "config" / "default.yaml"

#: This task's stated allowance. A run-scoped ceiling, on top of — never instead
#: of — the $10.00 lifetime ceiling in ``infra/llm/budget.py``.
DEFAULT_MAX_SPEND_USD: Final = Decimal("0.30")


class OptionalEffortClient(Protocol):
    """What every concrete client actually accepts.

    Seam I2 declares ``effort: Effort = "low"``; the adapter, the recorder and the
    replay client all take ``Effort | None = None``, and the ``None`` is
    load-bearing — it means "resolve from config", which is what puts a simulation
    call on ``claude-haiku-4-5`` at ``low`` rather than at a literal default that
    would change the request hash and strand every fixture.
    """

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]: ...

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult: ...


class SpendCeilingReachedError(RuntimeError):
    """This run's own ceiling, hit before a call was dispatched."""


class ReplayOrRecord:
    """Serve from the LLM fixtures; dispatch — and pay — only on a miss.

    The run ceiling is checked *before* the recorder is reached, so hitting it
    costs nothing and leaves everything already bought intact on disk.
    """

    def __init__(
        self,
        replay: OptionalEffortClient,
        recorder: OptionalEffortClient | None,
        *,
        max_spend: Decimal,
        model_id: str,
    ) -> None:
        self._replay = replay
        self._recorder = recorder
        self._max_spend = max_spend
        self._model_id = model_id
        self.replayed = 0
        self.recorded = 0
        self.missed = 0
        self.spent = Decimal("0")

    @property
    def calls(self) -> int:
        return self.replayed + self.recorded

    @property
    def will_dispatch(self) -> bool:
        """Whether a fixture miss can reach the provider — i.e. whether this run can bill."""
        return self._recorder is not None

    async def text(
        self, *, system: str, user: str, effort: Effort | None = None, purpose: Purpose
    ) -> TextResult:
        try:
            result = await self._replay.text(
                system=system, user=user, effort=effort, purpose=purpose
            )
        except ReplayMissError:
            if self._recorder is None:
                self.missed += 1
                raise
            estimate = estimate_cost(purpose, self._model_id)
            if self.spent + estimate > self._max_spend:
                raise SpendCeilingReachedError(
                    f"this run has spent ${self.spent} and a {purpose!r} call estimated at "
                    f"${estimate} would pass the ${self._max_spend} run ceiling. "
                    "Nothing was dispatched. Everything already recorded is on disk."
                ) from None
            recorded = await self._recorder.text(
                system=system, user=user, effort=effort, purpose=purpose
            )
            self.recorded += 1
            self.spent += recorded.call.cost_usd
            return recorded
        self.replayed += 1
        return result

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type[Any],
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> StructuredResult[Any]:
        raise AssertionError("the simulator never calls structured(); this would be a silent cost")


@dataclass(frozen=True, slots=True)
class PersonaResult:
    persona: PersonaName
    conversation: Conversation
    replies: int
    silences: int

    def line(self) -> str:
        return (
            f"{self.persona.value:<18} rounds {self.conversation.rounds}  "
            f"replies {self.replies}  silences {self.silences}  "
            f"fields {sum(len(t.outcome.supplied) for t in self.conversation.turns if isinstance(t.outcome, SupplierReply))}  "  # noqa: E501
            f"elapsed {self.conversation.elapsed_virtual}  "
            f"calls {self.conversation.model_calls}  "
            f"cost ${self.conversation.cost_usd:.6f}"
        )


def build_client(settings: Settings, *, replay_only: bool, max_spend: Decimal) -> ReplayOrRecord:
    """Replay-first, and a recorder only when ``llm.mode`` actually says ``record``.

    Reading the mode rather than forcing it is deliberate: the difference between
    a free run and a billed one is then a variable the operator set on purpose,
    not a flag they forgot.
    """
    replay = cast(
        OptionalEffortClient,
        build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"})),
    )
    recorder: OptionalEffortClient | None = None
    if not replay_only and settings.llm.mode != "replay":
        recorder = cast(OptionalEffortClient, build_llm_client(settings))
    return ReplayOrRecord(
        replay,
        recorder,
        max_spend=max_spend,
        model_id=settings.llm.model_for("simulation"),
    )


async def record_one(
    client: ReplayOrRecord, persona: PersonaName, *, seed: int, directory: Path
) -> PersonaResult:
    clock = VirtualClock(SCRIPTED_START)
    recorder = ConversationRecorder(
        SupplierSimulator(cast(LLMClient, client)), clock=clock, directory=directory
    )
    outcomes = await run_scripted_conversation(recorder, persona=persona, seed=seed, clock=clock)
    conversation = recorder.conversation(persona, seed)
    assert conversation is not None  # a completed run always has one
    return PersonaResult(
        persona=persona,
        conversation=conversation,
        replies=sum(1 for outcome in outcomes if isinstance(outcome, SupplierReply)),
        silences=sum(1 for outcome in outcomes if isinstance(outcome, Silence)),
    )


async def verify(
    personas: Sequence[PersonaName], *, seed: int, directory: Path, out: TextIO
) -> int:
    """Re-run every persona from the LLM fixtures and diff against the committed file."""
    replay = build_llm_client(load_settings(config_file=CONFIG_FILE, llm={"mode": "replay"}))
    simulator = SupplierSimulator(replay)
    replayer = ConversationReplayer.from_dir(directory)
    failures = 0

    for persona in personas:
        path = conversation_path(persona, seed, directory=directory)
        if not path.exists():
            print(f"{persona.value:<18} MISSING {path}", file=out)
            failures += 1
            continue
        committed = Conversation.load(path)

        clock = VirtualClock(SCRIPTED_START)
        try:
            fresh = await run_scripted_conversation(
                simulator, persona=persona, seed=seed, clock=clock
            )
        except ReplayMissError as error:
            print(f"{persona.value:<18} NO LLM FIXTURE — {error}", file=out)
            failures += 1
            continue

        recorded = tuple(without_model_call(turn.outcome) for turn in committed.turns)
        if tuple(without_model_call(outcome) for outcome in fresh) != recorded:
            print(f"{persona.value:<18} DIFFERS from {path}", file=out)
            failures += 1
            continue

        clock = VirtualClock(SCRIPTED_START)
        served = await run_scripted_conversation(replayer, persona=persona, seed=seed, clock=clock)
        if served != recorded:
            print(f"{persona.value:<18} REPLAYER DISAGREES with {path}", file=out)
            failures += 1
            continue

        print(
            f"{persona.value:<18} OK  {committed.rounds} rounds, "
            f"{committed.model_calls} recorded calls, ${committed.cost_usd:.6f}",
            file=out,
        )

    return failures


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--persona",
        action="append",
        choices=[name.value for name in PersonaName],
        help="record only this persona (repeatable). Probe with one before the rest.",
    )
    parser.add_argument("--seed", type=int, default=SCRIPTED_SEED)
    parser.add_argument("--dir", type=Path, default=None, help="conversations directory")
    parser.add_argument(
        "--replay-only",
        action="store_true",
        help="never construct a recording client; report fixture misses instead",
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="free: re-run from the LLM fixtures and diff against the committed conversations",
    )
    parser.add_argument(
        "--max-spend",
        type=Decimal,
        default=DEFAULT_MAX_SPEND_USD,
        help="this run's own ceiling in USD, checked before every dispatch",
    )
    return parser


async def run(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = stdout if stdout is not None else sys.stdout

    settings = load_settings(config_file=CONFIG_FILE)
    directory = args.dir if args.dir is not None else conversations_dir(settings)
    personas = (
        tuple(PersonaName(name) for name in args.persona) if args.persona else tuple(PersonaName)
    )

    if args.verify:
        failures = await verify(personas, seed=args.seed, directory=directory, out=out)
        print(f"\n{len(personas) - failures} of {len(personas)} conversations verified", file=out)
        return 1 if failures else 0

    client = build_client(settings, replay_only=args.replay_only, max_spend=args.max_spend)
    if client.will_dispatch:
        print(
            f"[record_conversations] llm.mode is {settings.llm.mode!r}: every fixture miss will "
            f"DISPATCH AND BILL {settings.llm.model_for('simulation')}. Run ceiling "
            f"${args.max_spend}. Use --replay-only to be sure.",
            file=sys.stderr,
        )

    results: list[PersonaResult] = []
    for persona in personas:
        try:
            result = await record_one(client, persona, seed=args.seed, directory=directory)
        except SpendCeilingReachedError as error:
            print(f"\nstopped: {error}", file=sys.stderr)
            break
        except ReplayMissError as error:
            print(f"{persona.value:<18} NO FIXTURE — {error}", file=out, flush=True)
            continue
        results.append(result)
        print(result.line(), file=out, flush=True)

    total_cost = sum((item.conversation.cost_usd for item in results), Decimal("0"))
    print(
        f"\n{len(results)} of {len(personas)} conversations written to {directory}\n"
        f"chases {len(SCRIPTED_CHASES)} per conversation, seed {args.seed}, "
        f"quote {scripted_quote().quote_ref}\n"
        f"replayed {client.replayed} calls | recorded {client.recorded} calls | "
        f"this run spent ${client.spent:.6f} of the ${args.max_spend} run ceiling\n"
        f"recorded conversations account for ${total_cost:.6f}",
        file=out,
    )
    if client.missed:
        print(f"{client.missed} call(s) had no fixture and were skipped.", file=out)
    return 0 if len(results) == len(personas) else 1


def main(argv: Sequence[str] | None = None) -> int:
    return asyncio.run(run(argv))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())

"""The conversation vocabulary the simulator speaks — seam I7's value types.

Three things live here and nothing else: the thread :class:`Message`, the
:class:`SupplierReply` a persona produces, and the :class:`Silence` it produces
instead. They are split out of ``simulator.py`` because Wave 5's recorder and
Wave 6's scheduler both need the vocabulary without needing the machine that
produces it, and a scheduler that has to import a simulator in order to name a
timedelta has the dependency backwards.

**A reply carries structure, not only prose.** ``SupplierReply.supplied`` is the
list of ``(line_no, field, value)`` triples the persona decided to give, and it is
decided by seeded RNG *before* any model is asked to phrase it (spec §5.1,
AGENT_CONTRACT §I7). ``body`` is the wording; ``supplied`` is the content. Tests
and the merge layer assert on ``supplied``, so a change of model wording can never
change what a scenario means.

**Silence carries a duration.** A supplier who does not answer is not an absence
of an event — it is an event with a length, and the length is what the Wave 6
scheduler advances the virtual clock by to reach the next wake. Returning ``None``
for silence would force the scheduler to invent that number itself, which is
exactly the fake-timing the virtual clock exists to avoid (spec §5.5).

Everything here is frozen, hashable-by-value and JSON round-trippable, because
``fixtures/conversations/`` (plan.md Prompt 25) is a committed artefact and a
conversation that does not survive a round trip is not a fixture.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from enum import StrEnum
from typing import Any, Final, TypeAlias

from titrate.domain.enums import PersonaName
from titrate.domain.schemas import ExtractedLine
from titrate.infra.llm.base import ModelCall, model_call_from_dict, model_call_to_dict

__all__ = [
    "SUPPLIABLE_FIELDS",
    "FieldValue",
    "Message",
    "MessageRole",
    "ReplyOutcome",
    "Silence",
    "SuppliedField",
    "SupplierReply",
    "outcome_from_dict",
    "thread_supplied",
]

# A persona may only speak about fields a quote line actually has. Deriving the
# set from the schema rather than restating it means a new extracted field is
# suppliable the day it is added, and a typo in a persona table is a load error
# rather than a silently-ignored triple.
SUPPLIABLE_FIELDS: Final[frozenset[str]] = ExtractedLine.extracted_field_names()

# The value kinds a supplier can state. Kept narrow deliberately: these are the
# only three shapes ``ExtractedLine`` holds once ``None`` is excluded, and a
# broader union would have no round-trip encoding.
FieldValue: TypeAlias = Decimal | int | str


class MessageRole(StrEnum):
    """Who spoke. Two roles, because a thread has exactly two participants."""

    AGENT = "agent"
    SUPPLIER = "supplier"


@dataclass(frozen=True, slots=True)
class SuppliedField:
    """One field a supplier stated, for one line.

    ``value`` is the value the persona chose, already typed the way
    ``ExtractedLine`` types it — ``Decimal`` for money and strengths, ``int`` for
    counts and durations, ``str`` for the rest. The merge layer therefore compares
    like with like; rendering it into prose is the body composer's problem, not
    the value's.
    """

    line_no: int
    field: str
    value: FieldValue

    def __post_init__(self) -> None:
        if self.line_no < 1:
            raise ValueError(f"line_no is 1-based; got {self.line_no}")
        if self.field not in SUPPLIABLE_FIELDS:
            raise ValueError(
                f"{self.field!r} is not a field of ExtractedLine; "
                f"suppliable fields are {sorted(SUPPLIABLE_FIELDS)}"
            )
        if isinstance(self.value, bool) or not isinstance(self.value, Decimal | int | str):
            raise TypeError(f"unsupported value type for {self.field}: {type(self.value).__name__}")
        if isinstance(self.value, str) and not self.value.strip():
            raise ValueError(f"{self.field} was supplied as an empty string")

    def as_text(self) -> str:
        """The value as a supplier would type it into an email."""
        return f"{self.value:f}" if isinstance(self.value, Decimal) else str(self.value)

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "field": self.field,
            "kind": _kind_of(self.value),
            # str, never a JSON number: a Decimal that re-enters as a float stops
            # comparing equal to the one that was recorded.
            "value": self.as_text(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SuppliedField:
        return cls(
            line_no=int(payload["line_no"]),
            field=str(payload["field"]),
            value=_value_from(str(payload["kind"]), str(payload["value"])),
        )


def _kind_of(value: FieldValue) -> str:
    if isinstance(value, Decimal):
        return "decimal"
    if isinstance(value, int):
        return "int"
    return "str"


def _value_from(kind: str, raw: str) -> FieldValue:
    if kind == "decimal":
        return Decimal(raw)
    if kind == "int":
        return int(raw)
    if kind == "str":
        return raw
    raise ValueError(f"unknown supplied-value kind: {kind!r}")


@dataclass(frozen=True, slots=True)
class Message:
    """One turn in the thread, from either side.

    ``supplied`` is populated only on supplier turns and is what lets a later
    round see what an earlier one gave — the ``contradictory`` persona revises a
    price it can only know about by reading its own history.
    """

    role: MessageRole
    round_no: int
    body: str
    sent_at_virtual: datetime | None = None
    supplied: tuple[SuppliedField, ...] = ()

    def __post_init__(self) -> None:
        if self.round_no < 0:
            raise ValueError(f"round_no must be >= 0; got {self.round_no}")
        if self.role is MessageRole.AGENT and self.supplied:
            raise ValueError("an agent turn cannot supply supplier fields")
        if self.sent_at_virtual is not None and _is_naive(self.sent_at_virtual):
            raise ValueError(f"sent_at_virtual must be tz-aware; got {self.sent_at_virtual!r}")

    @classmethod
    def chase(cls, body: str, *, round_no: int, sent_at_virtual: datetime | None = None) -> Message:
        """The agent's outbound turn."""
        return cls(
            role=MessageRole.AGENT, round_no=round_no, body=body, sent_at_virtual=sent_at_virtual
        )

    @classmethod
    def from_reply(
        cls, reply: SupplierReply, *, sent_at_virtual: datetime | None = None
    ) -> Message:
        """The supplier's inbound turn, keeping the structure alongside the prose."""
        return cls(
            role=MessageRole.SUPPLIER,
            round_no=reply.round_no,
            body=reply.body,
            sent_at_virtual=sent_at_virtual,
            supplied=reply.supplied,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role.value,
            "round_no": self.round_no,
            "body": self.body,
            "sent_at_virtual": (
                self.sent_at_virtual.isoformat() if self.sent_at_virtual is not None else None
            ),
            "supplied": [item.to_dict() for item in self.supplied],
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Message:
        stamp = payload.get("sent_at_virtual")
        return cls(
            role=MessageRole(payload["role"]),
            round_no=int(payload["round_no"]),
            body=str(payload["body"]),
            sent_at_virtual=datetime.fromisoformat(stamp) if stamp else None,
            supplied=tuple(SuppliedField.from_dict(item) for item in payload.get("supplied", ())),
        )


@dataclass(frozen=True, slots=True)
class SupplierReply:
    """What a persona said, and what it actually gave.

    ``model_call`` is ``None`` when the body was composed deterministically, which
    is the free path the whole test suite runs on. When a model phrased the reply
    the call is carried here so spec §10.2's per-stage cost attribution can see
    simulation spend beside every other purpose.
    """

    persona: PersonaName
    seed: int
    round_no: int
    body: str
    supplied: tuple[SuppliedField, ...] = ()
    delay_virtual: timedelta = timedelta(0)
    model_call: ModelCall | None = None

    def __post_init__(self) -> None:
        if self.round_no < 1:
            raise ValueError(f"a reply belongs to round 1 or later; got {self.round_no}")
        if self.delay_virtual < timedelta(0):
            raise ValueError(f"delay_virtual cannot be negative; got {self.delay_virtual}")
        if not self.body.strip():
            raise ValueError("a reply with an empty body is a Silence, not a reply")

    @property
    def supplied_fields(self) -> frozenset[tuple[int, str]]:
        """``(line_no, field)`` pairs this reply gave. Empty means no progress."""
        return frozenset((item.line_no, item.field) for item in self.supplied)

    def value_for(self, line_no: int, name: str) -> FieldValue | None:
        """The value supplied for one field, or ``None`` if this reply did not give it."""
        for item in self.supplied:
            if item.line_no == line_no and item.field == name:
                return item.value
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "reply",
            "persona": self.persona.value,
            "seed": self.seed,
            "round_no": self.round_no,
            "body": self.body,
            "supplied": [item.to_dict() for item in self.supplied],
            "delay_seconds": int(self.delay_virtual.total_seconds()),
            "model_call": model_call_to_dict(self.model_call) if self.model_call else None,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> SupplierReply:
        call = payload.get("model_call")
        return cls(
            persona=PersonaName(payload["persona"]),
            seed=int(payload["seed"]),
            round_no=int(payload["round_no"]),
            body=str(payload["body"]),
            supplied=tuple(SuppliedField.from_dict(item) for item in payload.get("supplied", ())),
            delay_virtual=timedelta(seconds=int(payload.get("delay_seconds", 0))),
            model_call=model_call_from_dict(dict(call)) if call else None,
        )


@dataclass(frozen=True, slots=True)
class Silence:
    """No answer, and how long the not-answering lasts in virtual time.

    ``duration_virtual`` is the whole point of the type. The scheduler advances by
    it to find the next wake, and a silence longer than ``agent.time_budget_hours``
    is how ``TIME_BUDGET_EXHAUSTED`` is reached without waiting five real days.
    """

    persona: PersonaName
    seed: int
    round_no: int
    duration_virtual: timedelta
    reason: str = ""

    def __post_init__(self) -> None:
        if self.round_no < 1:
            raise ValueError(f"a silence belongs to round 1 or later; got {self.round_no}")
        # Zero-length silence is the bug this guard exists for: it would make the
        # scheduler advance by nothing and spin on the same wake forever.
        if self.duration_virtual <= timedelta(0):
            raise ValueError(f"a silence must have positive duration; got {self.duration_virtual}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": "silence",
            "persona": self.persona.value,
            "seed": self.seed,
            "round_no": self.round_no,
            "duration_seconds": int(self.duration_virtual.total_seconds()),
            "reason": self.reason,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Silence:
        return cls(
            persona=PersonaName(payload["persona"]),
            seed=int(payload["seed"]),
            round_no=int(payload["round_no"]),
            duration_virtual=timedelta(seconds=int(payload["duration_seconds"])),
            reason=str(payload.get("reason", "")),
        )


ReplyOutcome: TypeAlias = SupplierReply | Silence


def outcome_from_dict(payload: Mapping[str, Any]) -> ReplyOutcome:
    """Rebuild whichever of the two a recorded turn was."""
    kind = payload.get("kind")
    if kind == "reply":
        return SupplierReply.from_dict(payload)
    if kind == "silence":
        return Silence.from_dict(payload)
    raise ValueError(f"unknown conversation turn kind: {kind!r}")


def thread_supplied(history: Iterable[Message]) -> tuple[SuppliedField, ...]:
    """Every field the supplier has stated so far, oldest first.

    Used by ``contradictory`` to find a price it has already given. Agent turns
    carry nothing, so they contribute nothing.
    """
    out: list[SuppliedField] = []
    for message in history:
        if message.role is MessageRole.SUPPLIER:
            out.extend(message.supplied)
    return tuple(out)


def _is_naive(value: datetime) -> bool:
    return value.tzinfo is None or value.tzinfo.utcoffset(value) is None

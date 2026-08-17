"""The seven adversarial supplier personas — spec §5.2, plan.md Prompt 24.

**Personas are data, and each one exists to fail the agent in a specific way.**
The comment above every registry entry names the agent behaviour that persona is
there to test; that mapping is the reason this is a designed taxonomy rather than
a prompt asking a model for "some variety in supplier replies". A persona that
tests nothing another persona already tests is a persona that should not be added,
and plan.md's risk register names persona complexity creep as a scheduled risk —
so adding one is a **dict entry**, never a subclass. There is no behaviour here
that a ``Persona`` field cannot express, and there must not be: the moment a
persona needs its own code path, the simulator stops being reproducible from
``(persona, seed, round_no)`` alone.

:class:`Persona` carries **structural** parameters only. Whether to answer, how
many fields to give, how long to stay quiet — all of it is consumed by seeded RNG
in :mod:`titrate.simulation.simulator` *before* any model is asked for wording
(AGENT_CONTRACT §I7). ``prompt_fragment`` is the one field the model sees, and it
governs tone alone. That split is what makes a scenario reproducible from a seed
and what keeps ``simulation`` on Haiku at a few hundredths of a cent per reply.

``PersonaName`` is **aliased** from :mod:`titrate.domain.enums`, never redeclared:
it is persisted in ``supplier.persona`` and rendered into a ``CHECK`` constraint,
and a second declaration is how those two drift apart.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Final

from titrate.domain.enums import PersonaName
from titrate.simulation.messages import SUPPLIABLE_FIELDS

__all__ = [
    "MAX_VERBOSITY",
    "MIN_VERBOSITY",
    "PERSONAS",
    "Persona",
    "PersonaName",
    "persona_for",
]

# Verbosity is a small ordinal, not a token count: it selects how many padding
# blocks the deterministic composer emits and how emphatic the model's wording
# instruction is. 1 = a single line. 3 = a short business paragraph.
# 5 = three paragraphs with unrelated catalogue offers, which is `verbose`.
MIN_VERBOSITY: Final = 1
MAX_VERBOSITY: Final = 5


@dataclass(frozen=True, slots=True)
class Persona:
    """One supplier behaviour, as data.

    Every field except ``prompt_fragment`` is consumed by the simulator's seeded
    RNG. ``prompt_fragment`` is the only thing a model ever sees.
    """

    name: PersonaName
    prompt_fragment: str

    # Probability the persona answers at all, once it is past ``silence_rounds``.
    reply_probability: float

    # How many of the requested fields it gives per round. ``None`` means "every
    # field it is willing to give"; an int is clamped to the number requested, so
    # a one-field chase still makes progress rather than deadlocking.
    fields_per_round: int | None

    # Leading rounds in which it does not answer at all, whatever the roll says.
    # This is structural rather than probabilistic on purpose: `silent` must be
    # silent for *every* seed, or the time-budget test is a coin flip.
    silence_rounds: int

    # Revises a value it has already given, instead of only adding new ones.
    contradicts: bool

    # Answers a different question from the one asked.
    answers_wrong_field: bool

    verbosity: int

    # Fields it refuses to state however often it is asked. A parameter rather
    # than an `if persona is EVASIVE_ON_PRICE` in the simulator: the branch would
    # put behaviour back into code, which is precisely what this table replaces.
    withholds: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        if not 0.0 <= self.reply_probability <= 1.0:
            raise ValueError(
                f"{self.name}: reply_probability must be in [0, 1]; got {self.reply_probability}"
            )
        if self.fields_per_round is not None and self.fields_per_round < 1:
            raise ValueError(
                f"{self.name}: fields_per_round must be >= 1 or None; got {self.fields_per_round}"
            )
        if self.silence_rounds < 0:
            raise ValueError(f"{self.name}: silence_rounds must be >= 0; got {self.silence_rounds}")
        if not MIN_VERBOSITY <= self.verbosity <= MAX_VERBOSITY:
            raise ValueError(
                f"{self.name}: verbosity must be in "
                f"[{MIN_VERBOSITY}, {MAX_VERBOSITY}]; got {self.verbosity}"
            )
        unknown = self.withholds - SUPPLIABLE_FIELDS
        if unknown:
            raise ValueError(f"{self.name}: withholds names non-schema fields {sorted(unknown)}")
        if not self.prompt_fragment.strip():
            raise ValueError(
                f"{self.name}: prompt_fragment is what the model sees; it cannot be empty"
            )

    @property
    def always_silent(self) -> bool:
        """True when this persona cannot answer inside the default round budget."""
        return self.reply_probability == 0.0


# The registry. Order follows spec §5.2's table so the two can be diffed by eye.
_REGISTRY: dict[PersonaName, Persona] = {
    # AGENT BEHAVIOUR UNDER TEST: the happy path. A single chase resolves every
    # outstanding field, the merge shrinks `outstanding_fields` to empty, and the
    # next policy decision is ACCEPT. If this persona does not reach ACCEPT in one
    # round, nothing else in the loop is worth measuring.
    PersonaName.COOPERATIVE: Persona(
        name=PersonaName.COOPERATIVE,
        prompt_fragment=(
            "You are a prompt, professional export manager. Answer every question "
            "asked, directly and in business-plain English, and add nothing else."
        ),
        reply_probability=1.0,
        fields_per_round=None,
        silence_rounds=0,
        contradicts=False,
        answers_wrong_field=False,
        verbosity=2,
    ),
    # AGENT BEHAVIOUR UNDER TEST: merge correctness across rounds, and resolution
    # inside the round budget. Each reply is real progress but partial, so
    # `consecutive_no_progress` must stay at 0 while `outstanding_fields` shrinks
    # monotonically. A merge that dropped an earlier round's value would show up
    # here as a set that stops shrinking.
    PersonaName.PARTIAL: Persona(
        name=PersonaName.PARTIAL,
        prompt_fragment=(
            "You are busy and answer only part of what you were asked, promising "
            "the rest shortly. You are helpful in tone but incomplete in substance."
        ),
        reply_probability=1.0,
        fields_per_round=1,
        silence_rounds=0,
        contradicts=False,
        answers_wrong_field=False,
        verbosity=2,
    ),
    # AGENT BEHAVIOUR UNDER TEST: time-budget expiry and the scheduler wake path —
    # `TIME_BUDGET_EXHAUSTED` and `SUPPLIER_UNRESPONSIVE`. `silence_rounds=3`
    # covers the whole default round budget (config `agent.rounds_budget: 3`), so
    # this persona is silent for every seed rather than usually; the residual
    # `reply_probability` is spec §5.2's "or replies after the time budget", which
    # by then is a reply the agent has already given up waiting for.
    PersonaName.SILENT: Persona(
        name=PersonaName.SILENT,
        prompt_fragment=(
            "You are overloaded and unresponsive. If you ever write back it is "
            "long after the deadline and you do not acknowledge the delay."
        ),
        reply_probability=0.15,
        fields_per_round=None,
        silence_rounds=3,
        contradicts=False,
        answers_wrong_field=False,
        verbosity=1,
    ),
    # AGENT BEHAVIOUR UNDER TEST: spec §4.2 rule 5 — a reply that supplies nothing
    # new is a distinct failure from silence. `consecutive_no_progress` must
    # increment on a *courteous, well-formed* answer, and the round budget must
    # expire into an escalation rather than the loop chasing forever.
    PersonaName.EVASIVE_ON_PRICE: Persona(
        name=PersonaName.EVASIVE_ON_PRICE,
        prompt_fragment=(
            "You answer warmly and at length about everything except money. On "
            "price you deflect politely — it is with management, the market is "
            "moving, you will revert — and you never state a number."
        ),
        reply_probability=1.0,
        fields_per_round=None,
        silence_rounds=0,
        contradicts=False,
        answers_wrong_field=False,
        verbosity=3,
        withholds=frozenset({"unit_price"}),
    ),
    # AGENT BEHAVIOUR UNDER TEST: the merge must not credit a field it did not ask
    # for as progress. Asked for shelf life, this persona gives lead time — a real
    # value, for the wrong field. `outstanding_fields` must not shrink, so
    # `consecutive_no_progress` increments even though the reply is full of data.
    # A merge that counted "fields received" instead of "fields resolved" passes
    # every other persona and fails this one.
    PersonaName.MISUNDERSTANDS: Persona(
        name=PersonaName.MISUNDERSTANDS,
        prompt_fragment=(
            "You skim-read and answer the question you assumed was asked rather "
            "than the one that was. You are confident and entirely unaware of it."
        ),
        reply_probability=1.0,
        fields_per_round=None,
        silence_rounds=0,
        contradicts=False,
        answers_wrong_field=True,
        verbosity=2,
    ),
    # AGENT BEHAVIOUR UNDER TEST: `CONTRADICTORY_VALUE` escalation and the rule
    # that a later value never silently overwrites an earlier one. This persona
    # answers the question *and* quietly restates a price it already gave, which is
    # the only way `PRICE_REVISED_MID_THREAD` can fire at all — the 120-quote
    # corpus is all first contact, so the second price has to come from a reply
    # (WAVE_4_REPORT §2c).
    PersonaName.CONTRADICTORY: Persona(
        name=PersonaName.CONTRADICTORY,
        prompt_fragment=(
            "You answer what was asked, then mention in passing that one price has "
            "moved since your original offer, as though it were routine."
        ),
        reply_probability=1.0,
        fields_per_round=None,
        silence_rounds=0,
        contradicts=True,
        answers_wrong_field=False,
        verbosity=3,
    ),
    # AGENT BEHAVIOUR UNDER TEST: extraction robustness against noise. Every
    # requested value is present and correct, buried in pleasantries and unrelated
    # catalogue offers. Extraction accuracy on this persona should not differ from
    # `cooperative`; if it does, the extractor is reading layout rather than
    # content.
    PersonaName.VERBOSE: Persona(
        name=PersonaName.VERBOSE,
        prompt_fragment=(
            "You write long, warm, digressive emails: family greetings, the state "
            "of the market, three other products you can also offer. The answers "
            "are all in there, correct, somewhere in the middle."
        ),
        reply_probability=1.0,
        fields_per_round=None,
        silence_rounds=0,
        contradicts=False,
        answers_wrong_field=False,
        verbosity=5,
    ),
}

# Closed by construction. A persona added to the enum without a table entry, or an
# entry whose key and `name` disagree, fails at import rather than at the first
# scenario that happens to draw it.
_missing = set(PersonaName) - set(_REGISTRY)
if _missing:  # pragma: no cover - import-time guard
    raise RuntimeError(f"personas missing from the registry: {sorted(_missing)}")
for _key, _persona in _REGISTRY.items():
    if _key is not _persona.name:  # pragma: no cover - import-time guard
        raise RuntimeError(f"persona registered under {_key} declares itself {_persona.name}")

PERSONAS: Final[Mapping[PersonaName, Persona]] = MappingProxyType(_REGISTRY)


def persona_for(name: PersonaName | str) -> Persona:
    """Look a persona up by enum member or by the string persisted in the database.

    ``supplier.persona`` is a text column, so the seeder and the demo driver both
    arrive here holding a ``str``; accepting one here is cheaper than making every
    caller remember the conversion.
    """
    key = name if isinstance(name, PersonaName) else PersonaName(name)
    return PERSONAS[key]

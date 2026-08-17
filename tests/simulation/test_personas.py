"""The persona taxonomy — spec §5.2, plan.md Prompt 24.

Two kinds of assertion live here and they are different in kind.

The **table tests** pin each persona's parameters against the row of spec §5.2 it
implements, so a silent retune ("give `partial` two fields a round, it resolves
faster") shows up as a failed assertion beside the sentence it contradicts rather
than as a scenario that quietly stops testing multi-round merge.

The **shape tests** hold the taxonomy's design down: seven entries and exactly
seven, every one documenting the agent behaviour it exists to test, no subclass
anywhere, and ``PersonaName`` aliased rather than redeclared. plan.md's risk
register names persona complexity creep as a scheduled risk; these are what make
the risk visible the first time someone reaches for a subclass.

Pure module, no fixtures, no database, no model.
"""

from __future__ import annotations

import inspect
from dataclasses import FrozenInstanceError, fields, is_dataclass

import pytest

from titrate.domain import enums
from titrate.simulation import personas as personas_module
from titrate.simulation.messages import SUPPLIABLE_FIELDS
from titrate.simulation.personas import (
    MAX_VERBOSITY,
    MIN_VERBOSITY,
    PERSONAS,
    Persona,
    PersonaName,
    persona_for,
)

SOURCE = inspect.getsource(personas_module)

# The marker every registry entry must carry. Spec §5.2's third column is the
# whole reason the taxonomy is designed rather than sampled, so the mapping is
# asserted to exist, not merely hoped for.
BEHAVIOUR_MARKER = "AGENT BEHAVIOUR UNDER TEST:"


# ------------------------------------------------------------------ registry shape


def test_the_registry_holds_exactly_the_seven_personas_of_spec_5_2() -> None:
    assert set(PERSONAS) == set(PersonaName)
    assert len(PERSONAS) == 7
    assert {name.value for name in PERSONAS} == {
        "cooperative",
        "partial",
        "silent",
        "evasive_on_price",
        "misunderstands",
        "contradictory",
        "verbose",
    }


def test_every_entry_is_registered_under_its_own_name() -> None:
    for key, persona in PERSONAS.items():
        assert key is persona.name, f"{key} is registered against {persona.name}"


def test_the_registry_cannot_be_mutated_by_a_caller() -> None:
    # MappingProxyType, so a demo driver cannot "just tweak" a persona at runtime
    # and make a recorded conversation unreplayable.
    with pytest.raises(TypeError):
        PERSONAS[PersonaName.SILENT] = PERSONAS[PersonaName.COOPERATIVE]  # type: ignore[index]


def test_persona_name_is_aliased_from_domain_enums_and_never_redeclared() -> None:
    assert personas_module.PersonaName is enums.PersonaName
    assert "class PersonaName" not in SOURCE


def test_a_persona_is_a_frozen_dataclass() -> None:
    assert is_dataclass(Persona)
    cooperative = PERSONAS[PersonaName.COOPERATIVE]
    with pytest.raises(FrozenInstanceError):
        cooperative.verbosity = 5  # type: ignore[misc]


def test_the_dataclass_carries_exactly_the_behaviour_parameters_plan_24_names() -> None:
    names = {f.name for f in fields(Persona)}
    required = {
        "name",
        "prompt_fragment",
        "reply_probability",
        "fields_per_round",
        "silence_rounds",
        "contradicts",
        "answers_wrong_field",
        "verbosity",
    }
    assert required <= names
    # `withholds` is the one addition, and it is data for the same reason the rest
    # is: the alternative is an `if persona is EVASIVE_ON_PRICE` in the simulator.
    assert names - required == {"withholds"}


def test_adding_a_persona_is_a_dict_entry_not_a_class() -> None:
    assert Persona.__subclasses__() == [], "a persona subclass is behaviour escaping the table"
    declared = [line for line in SOURCE.splitlines() if line.startswith("class ")]
    assert declared == ["class Persona:"]


@pytest.mark.parametrize("name", list(PersonaName))
def test_every_entry_documents_the_agent_behaviour_it_exists_to_test(name: PersonaName) -> None:
    """The spec §5.2 mapping must be at the entry, not only in a document."""
    lines = SOURCE.splitlines()
    entry = next(
        index
        for index, line in enumerate(lines)
        if line.strip() == f"PersonaName.{name.name}: Persona("
    )
    preamble = "\n".join(lines[max(0, entry - 12) : entry])
    assert BEHAVIOUR_MARKER in preamble, f"{name.value} does not say what it is testing"


def test_there_are_exactly_seven_behaviour_comments() -> None:
    assert SOURCE.count(BEHAVIOUR_MARKER) == len(PersonaName)


def test_every_persona_has_a_prompt_fragment_and_it_is_the_only_thing_a_model_sees() -> None:
    for persona in PERSONAS.values():
        assert persona.prompt_fragment.strip()
        # Tone, not structure. A fragment that told the model which fields to
        # answer would move the decision out of the RNG and break replay.
        assert "field" not in persona.prompt_fragment.lower()


# --------------------------------------------------------------- the spec §5.2 table


def test_cooperative_replies_promptly_with_everything_asked_for() -> None:
    persona = PERSONAS[PersonaName.COOPERATIVE]
    assert persona.reply_probability == 1.0
    assert persona.silence_rounds == 0
    assert persona.fields_per_round is None, "None means 'all of them'"
    assert not persona.contradicts
    assert not persona.answers_wrong_field
    assert persona.withholds == frozenset()


def test_partial_supplies_a_subset_each_round() -> None:
    persona = PERSONAS[PersonaName.PARTIAL]
    assert persona.reply_probability == 1.0
    assert persona.fields_per_round == 1
    assert persona.silence_rounds == 0


def test_silent_cannot_answer_inside_the_default_round_budget() -> None:
    persona = PERSONAS[PersonaName.SILENT]
    # config `agent.rounds_budget: 3`. Structural rather than probabilistic, so
    # the time-budget test is not a coin flip on the seed.
    assert persona.silence_rounds >= 3
    assert persona.reply_probability < 1.0


def test_evasive_on_price_withholds_exactly_the_price() -> None:
    persona = PERSONAS[PersonaName.EVASIVE_ON_PRICE]
    assert persona.withholds == frozenset({"unit_price"})
    # It answers everything else, promptly and at length — that is what makes it
    # a rule-5 test rather than a second `silent`.
    assert persona.reply_probability == 1.0
    assert persona.fields_per_round is None


def test_misunderstands_answers_the_wrong_question_and_nothing_else_does() -> None:
    assert PERSONAS[PersonaName.MISUNDERSTANDS].answers_wrong_field
    others = [p for p in PERSONAS.values() if p.name is not PersonaName.MISUNDERSTANDS]
    assert not any(p.answers_wrong_field for p in others)


def test_contradictory_is_the_only_persona_that_revises() -> None:
    assert PERSONAS[PersonaName.CONTRADICTORY].contradicts
    others = [p for p in PERSONAS.values() if p.name is not PersonaName.CONTRADICTORY]
    assert not any(p.contradicts for p in others)


def test_verbose_is_the_noisiest_persona() -> None:
    persona = PERSONAS[PersonaName.VERBOSE]
    assert persona.verbosity == MAX_VERBOSITY
    assert persona.verbosity == max(p.verbosity for p in PERSONAS.values())
    # It buries correct information in noise; it does not withhold or mangle it.
    assert not persona.contradicts
    assert not persona.answers_wrong_field
    assert persona.withholds == frozenset()


def test_no_two_personas_are_parameterised_identically() -> None:
    """A persona that behaves like another tests nothing new (spec §5.2).

    ``verbosity`` counts as a behaviour here because it is the whole of what
    separates ``verbose`` from ``cooperative``: same answers, same promptness,
    buried in noise. That is a real second thing to test — extraction robustness
    — and it is the only pair whose difference is a single parameter.
    """
    shapes = {
        (
            p.reply_probability,
            p.fields_per_round,
            p.silence_rounds,
            p.contradicts,
            p.answers_wrong_field,
            p.withholds,
            p.verbosity,
        )
        for p in PERSONAS.values()
    }
    assert len(shapes) == len(PERSONAS)


# ------------------------------------------------------------------ validation


def _valid(**overrides: object) -> Persona:
    kwargs: dict[str, object] = {
        "name": PersonaName.COOPERATIVE,
        "prompt_fragment": "Answer plainly.",
        "reply_probability": 1.0,
        "fields_per_round": None,
        "silence_rounds": 0,
        "contradicts": False,
        "answers_wrong_field": False,
        "verbosity": 2,
    }
    kwargs.update(overrides)
    return Persona(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize("probability", [-0.1, 1.1])
def test_reply_probability_outside_zero_to_one_is_rejected(probability: float) -> None:
    with pytest.raises(ValueError, match="reply_probability"):
        _valid(reply_probability=probability)


def test_fields_per_round_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="fields_per_round"):
        _valid(fields_per_round=0)


def test_negative_silence_rounds_is_rejected() -> None:
    with pytest.raises(ValueError, match="silence_rounds"):
        _valid(silence_rounds=-1)


@pytest.mark.parametrize("verbosity", [MIN_VERBOSITY - 1, MAX_VERBOSITY + 1])
def test_verbosity_outside_the_scale_is_rejected(verbosity: int) -> None:
    with pytest.raises(ValueError, match="verbosity"):
        _valid(verbosity=verbosity)


def test_withholding_a_field_the_schema_does_not_have_is_rejected() -> None:
    """A typo in the table must be an import error, not a silently ignored rule."""
    with pytest.raises(ValueError, match="non-schema"):
        _valid(withholds=frozenset({"unit_prise"}))


def test_an_empty_prompt_fragment_is_rejected() -> None:
    with pytest.raises(ValueError, match="prompt_fragment"):
        _valid(prompt_fragment="   ")


def test_every_withheld_field_is_a_real_extracted_field() -> None:
    for persona in PERSONAS.values():
        assert persona.withholds <= SUPPLIABLE_FIELDS


# ------------------------------------------------------------------------ lookup


def test_persona_for_accepts_the_string_persisted_in_the_supplier_table() -> None:
    # `supplier.persona` is a text column, so the seeder arrives holding a str.
    assert persona_for("evasive_on_price") is PERSONAS[PersonaName.EVASIVE_ON_PRICE]
    assert persona_for(PersonaName.VERBOSE) is PERSONAS[PersonaName.VERBOSE]


def test_persona_for_rejects_an_unknown_name() -> None:
    with pytest.raises(ValueError):
        persona_for("helpful_but_slow")


def test_every_seeded_supplier_persona_resolves() -> None:
    """The seeded supplier master and this registry must not drift apart."""
    from titrate.domain.seed.suppliers import SUPPLIER_SPECS

    for spec in SUPPLIER_SPECS:
        assert persona_for(spec.persona) is PERSONAS[spec.persona]

"""Seam I7 — the supplier simulator (spec §5.1, plan.md Prompt 24).

The tests that matter most in this file are the two that hold the seam's shape.

:func:`test_reply_cannot_be_handed_agent_internal_state` asserts on
``inspect.signature``, so a later agent that "just needs" the outstanding-field
list gets a red suite rather than a simulator that has quietly been given the
answer sheet. Its behavioural twin,
:func:`test_evasive_still_withholds_price_when_price_is_the_only_field_asked_for`,
proves the boundary is real and not merely narrow: the persona has to read the
request out of the chase prose, and it still refuses.

:func:`test_the_same_seed_produces_an_identical_reply` compares whole replies, not
one field — body, supplied values, delay and all. Structure is drawn from a seeded
RNG before any model call, so a scenario is reproducible from ``(persona, seed,
round_no)`` alone; comparing a single field would pass even if the delay or the
prose drifted, and a drifting conversation cannot be recorded and replayed.

**No model is called anywhere in this file.** ``SupplierSimulator()`` with no
client composes bodies deterministically; the handful of tests that exercise the
wording path use :class:`ScriptedLLMClient`, which counts calls and never opens a
socket (AGENT_CONTRACT §7). Wave 5 records; this wave costs $0.00.
"""

from __future__ import annotations

import inspect
from datetime import timedelta
from decimal import Decimal
from typing import Any

import pytest

from titrate.domain.enums import PersonaName
from titrate.domain.schemas import DosageForm, ExtractedLine, QuoteDocument
from titrate.infra.llm.base import Effort, ModelCall, Purpose, StructuredResult, TextResult
from titrate.simulation import simulator as simulator_module
from titrate.simulation.messages import (
    Message,
    MessageRole,
    Silence,
    SuppliedField,
    SupplierReply,
    outcome_from_dict,
)
from titrate.simulation.personas import PERSONAS, Persona
from titrate.simulation.simulator import (
    SILENCE_UNIT_HOURS,
    SupplierSimulator,
    compose_body,
    parse_request,
    states_every_value,
)

# config `agent.time_budget_hours: 120`. Named here so the assertion that the
# `silent` persona blows the budget says what it is comparing against.
TIME_BUDGET_HOURS = 120

CHASE_THREE_FIELDS = (
    "Following up on your offer: could you confirm the unit price, the remaining "
    "shelf life and the lead time for line 1?"
)
CHASE_PRICE_ONLY = "Kindly confirm your unit price so we can proceed."
CHASE_SHELF_LIFE_ONLY = "Please confirm the remaining shelf life on line 1."


def quote() -> QuoteDocument:
    """A two-line offer that already states a price — hand-built, no fixtures."""
    return QuoteDocument(
        supplier_ref="SUP-1",
        quote_ref="Q-77",
        currency="USD",
        lines=[
            ExtractedLine(
                line_no=1,
                product_text="Amoxicillin 500 mg capsules",
                inn="amoxicillin",
                strength_value=Decimal("500"),
                strength_unit="mg",
                dosage_form=DosageForm.CAPSULE,
                unit_price=Decimal("2.5000"),
                quantity=10_000,
            ),
            ExtractedLine(
                line_no=2,
                product_text="Metformin 850 mg tablets",
                unit_price=Decimal("1.2000"),
            ),
        ],
    )


class ScriptedLLMClient:
    """Fixed prose, a counter, and no socket.

    ``text`` returns whatever the script says regardless of the prompt, which is
    the point: if the *structure* of a reply depended on the model at all, the
    tests comparing a scripted run against a client-free run would diverge.
    """

    def __init__(self, prose: str = "Dear buyer, everything you asked for is below.\n") -> None:
        self.prose = prose
        self.calls: list[dict[str, Any]] = []

    async def structured(
        self,
        *,
        system: str,
        user: str,
        schema: type,
        effort: Effort = "low",
        purpose: Purpose,
    ) -> StructuredResult[Any]:  # pragma: no cover - the simulator asks for text only
        raise AssertionError("the simulator must ask for text, not a structured result")

    async def text(
        self, *, system: str, user: str, effort: Effort = "low", purpose: Purpose
    ) -> TextResult:
        self.calls.append({"system": system, "user": user, "effort": effort, "purpose": purpose})
        return TextResult(
            value=self.prose,
            call=ModelCall(
                prompt_tokens=210,
                completion_tokens=90,
                cache_read_tokens=0,
                cache_creation_tokens=0,
                cost_usd=Decimal("0.00066"),
                latency_ms=7,
                model_id="claude-haiku-4-5",
                purpose=purpose,
            ),
        )


async def reply_of(
    persona: PersonaName,
    *,
    seed: int = 11,
    chase: str = CHASE_THREE_FIELDS,
    round_no: int = 1,
    history: tuple[Message, ...] = (),
    document: QuoteDocument | None = None,
) -> SupplierReply | Silence:
    return await SupplierSimulator().reply(
        persona=persona,
        seed=seed,
        original_quote=document if document is not None else quote(),
        chase_message=chase,
        round_no=round_no,
        history=history,
    )


# ---------------------------------------------------- the information boundary (I7)


def test_reply_cannot_be_handed_agent_internal_state() -> None:
    """AGENT_CONTRACT §I7: the boundary is in the signature, not in a convention."""
    signature = inspect.signature(SupplierSimulator.reply)
    parameters = {name: p for name, p in signature.parameters.items() if name != "self"}

    assert set(parameters) == {
        "persona",
        "seed",
        "original_quote",
        "chase_message",
        "round_no",
        "history",
    }

    # Keyword-only throughout, so nothing can be smuggled in positionally either.
    assert all(p.kind is inspect.Parameter.KEYWORD_ONLY for p in parameters.values())

    # No **kwargs: a var-keyword parameter would make the assertion above
    # decorative, because any agent-internal argument would be accepted anyway.
    kinds = {p.kind for p in signature.parameters.values()}
    assert inspect.Parameter.VAR_KEYWORD not in kinds
    assert inspect.Parameter.VAR_POSITIONAL not in kinds


@pytest.mark.parametrize(
    "forbidden",
    [
        "outstanding_fields",
        "confidence",
        "risk_findings",
        "rounds_budget",
        "deadline_virtual",
        "agent_state",
        "state",
    ],
)
async def test_passing_agent_internal_state_is_a_type_error(forbidden: str) -> None:
    with pytest.raises(TypeError):
        await SupplierSimulator().reply(
            persona=PersonaName.COOPERATIVE,
            seed=1,
            original_quote=quote(),
            chase_message=CHASE_THREE_FIELDS,
            round_no=1,
            history=(),
            **{forbidden: object()},
        )


def test_the_simulator_does_not_import_the_decision_layer_at_all() -> None:
    """Confidence, risk and budgets live in `decision/`; a supplier cannot see them."""
    source = inspect.getsource(simulator_module)
    assert "titrate.decision" not in source


async def test_evasive_still_withholds_price_when_price_is_the_only_field_asked_for() -> None:
    """The behavioural half of the boundary test.

    The persona is never told which fields are outstanding — it reads the chase.
    With a chase that asks for nothing but the price, a simulator that had been
    handed the request could not help but answer it; this one refuses, and the
    reply is a well-formed, courteous, entirely empty one. That is what makes
    spec §4.2 rule 5 (`consecutive_no_progress`) testable.
    """
    asked = parse_request(CHASE_PRICE_ONLY, quote())
    assert {field for fields in asked.values() for field in fields} == {"unit_price"}

    for seed in range(25):
        reply = await reply_of(PersonaName.EVASIVE_ON_PRICE, seed=seed, chase=CHASE_PRICE_ONLY)
        assert isinstance(reply, SupplierReply)
        assert reply.supplied == (), f"seed {seed} leaked a price"
        assert reply.body.strip(), "a deflection is still a reply, not a silence"
        assert "unit price" in reply.body.lower()


# ------------------------------------------------------------------ reproducibility


@pytest.mark.parametrize("persona", list(PersonaName))
async def test_the_same_seed_produces_an_identical_reply(persona: PersonaName) -> None:
    """Whole-object equality, not one field: body, values, delay and duration."""
    first = await reply_of(persona, seed=4242)
    second = await reply_of(persona, seed=4242)
    assert first == second

    # And from a second simulator instance, since nothing may be carried on self.
    third = await SupplierSimulator().reply(
        persona=persona,
        seed=4242,
        original_quote=quote(),
        chase_message=CHASE_THREE_FIELDS,
        round_no=1,
    )
    assert first == third


@pytest.mark.parametrize("persona", list(PersonaName))
async def test_a_different_seed_is_a_different_scenario(persona: PersonaName) -> None:
    """Seeds must actually do something, or `seed` is decoration."""
    outcomes = {await reply_of(persona, seed=seed) for seed in range(30)}
    assert len(outcomes) > 1


async def test_a_round_is_reproducible_without_replaying_the_rounds_before_it() -> None:
    """The RNG is keyed on the round, so an eval can start a case in the middle."""
    direct = await reply_of(PersonaName.PARTIAL, seed=9, round_no=3)
    for earlier in (1, 2):
        await reply_of(PersonaName.PARTIAL, seed=9, round_no=earlier)
    again = await reply_of(PersonaName.PARTIAL, seed=9, round_no=3)
    assert direct == again


def test_the_rng_key_does_not_depend_on_the_interpreter_hash_seed() -> None:
    """`hash()` is salted per process; a salted persona is an unreplayable fixture."""
    source = inspect.getsource(simulator_module)
    assert "blake2b" in source
    assert "hash(" not in source


# ------------------------------------------------ each persona's documented behaviour


async def test_cooperative_supplies_everything_that_was_asked_for() -> None:
    asked = parse_request(CHASE_THREE_FIELDS, quote())
    reply = await reply_of(PersonaName.COOPERATIVE)
    assert isinstance(reply, SupplierReply)
    assert reply.supplied_fields == {
        (line_no, field) for line_no, fields in asked.items() for field in fields
    }


async def test_partial_supplies_a_subset_and_resolves_across_rounds() -> None:
    """Real progress every round, never all of it at once — the merge's test case."""
    outstanding = {"unit_price", "shelf_life_months", "lead_time_days"}
    seen: set[str] = set()
    rounds = 0
    while outstanding - seen and rounds < 6:
        rounds += 1
        remaining = sorted(outstanding - seen)
        chase = (
            "Please confirm " + ", ".join(_phrase_for(name) for name in remaining) + " on line 1."
        )
        reply = await reply_of(PersonaName.PARTIAL, seed=5, chase=chase, round_no=rounds)
        assert isinstance(reply, SupplierReply)
        given = {field for _, field in reply.supplied_fields}
        assert given, f"round {rounds} made no progress at all"
        assert given < set(remaining) or len(remaining) == 1, "partial gave everything at once"
        seen |= given

    assert outstanding <= seen, "partial never resolved inside the round budget"
    assert rounds > 1, "partial resolved in one round; that is `cooperative`"


@pytest.mark.parametrize("seed", range(12))
async def test_silent_returns_silence_with_a_virtual_duration(seed: int) -> None:
    persona = PERSONAS[PersonaName.SILENT]
    for round_no in range(1, persona.silence_rounds + 1):
        outcome = await reply_of(PersonaName.SILENT, seed=seed, round_no=round_no)
        assert isinstance(outcome, Silence)
        assert outcome.duration_virtual > timedelta(0)
        # The point of the duration: the scheduler advances by it and the time
        # budget expires, without the test waiting five real days.
        assert outcome.duration_virtual > timedelta(hours=TIME_BUDGET_HOURS)
        assert outcome.duration_virtual >= timedelta(
            hours=SILENCE_UNIT_HOURS * persona.silence_rounds
        )
        assert outcome.reason


async def test_silent_is_silent_for_every_seed_inside_the_round_budget() -> None:
    """Structural, not probabilistic — a coin-flip persona is an unusable test."""
    outcomes = [
        await reply_of(PersonaName.SILENT, seed=seed, round_no=round_no)
        for seed in range(60)
        for round_no in (1, 2, 3)
    ]
    assert all(isinstance(outcome, Silence) for outcome in outcomes)


async def test_silent_may_answer_long_after_the_budget_has_gone() -> None:
    """spec §5.2's "or replies after the time budget" — the residual probability."""
    late = [await reply_of(PersonaName.SILENT, seed=seed, round_no=9) for seed in range(60)]
    assert any(isinstance(outcome, SupplierReply) for outcome in late)
    assert any(isinstance(outcome, Silence) for outcome in late)


async def test_evasive_answers_everything_except_the_price() -> None:
    reply = await reply_of(PersonaName.EVASIVE_ON_PRICE)
    assert isinstance(reply, SupplierReply)
    given = {field for _, field in reply.supplied_fields}
    assert given == {"shelf_life_months", "lead_time_days"}
    assert "unit_price" not in given


@pytest.mark.parametrize("seed", range(20))
async def test_misunderstands_supplies_a_field_that_was_not_requested(seed: int) -> None:
    asked = parse_request(CHASE_SHELF_LIFE_ONLY, quote())
    requested = {field for fields in asked.values() for field in fields}
    assert requested == {"shelf_life_months"}

    reply = await reply_of(PersonaName.MISUNDERSTANDS, seed=seed, chase=CHASE_SHELF_LIFE_ONLY)
    assert isinstance(reply, SupplierReply)
    given = {field for _, field in reply.supplied_fields}

    assert given, "answering the wrong question still means answering something"
    # Both halves matter. It must give something nobody asked for, *and* it must
    # not accidentally answer the real question — a merge that counted "fields
    # received" instead of "fields resolved" would otherwise still look right.
    assert given & requested == set()
    assert given - requested == given


async def test_misunderstands_gives_a_plausible_neighbour_not_a_random_field() -> None:
    """spec §5.2's example: asked for shelf life, gives lead time."""
    answers = {
        field
        for seed in range(40)
        for _, field in _supplied(
            await reply_of(PersonaName.MISUNDERSTANDS, seed=seed, chase=CHASE_SHELF_LIFE_ONLY)
        )
    }
    assert "lead_time_days" in answers
    assert "shelf_life_months" not in answers


@pytest.mark.parametrize("seed", range(20))
async def test_contradictory_revises_a_previously_supplied_price(seed: int) -> None:
    """The second price the whole PRICE_REVISED_MID_THREAD rule needs to exist.

    WAVE_4_REPORT §2c: the 120-quote corpus is all first contact, so the rule
    cannot fire from a document. It fires from here.
    """
    document = quote()
    original = {1: Decimal("2.5000"), 2: Decimal("1.2000")}

    reply = await reply_of(
        PersonaName.CONTRADICTORY, seed=seed, chase=CHASE_SHELF_LIFE_ONLY, document=document
    )
    assert isinstance(reply, SupplierReply)

    revisions = [item for item in reply.supplied if item.field == "unit_price"]
    assert len(revisions) == 1, "a revision, unprompted — the chase never mentioned price"
    revision = revisions[0]
    assert revision.value != original[revision.line_no], "an unchanged price is not a revision"
    assert isinstance(revision.value, Decimal)


async def test_contradictory_revises_the_price_it_last_gave_not_the_documents() -> None:
    """A price given in round 2 is the one the agent holds; that is what moves."""
    document = QuoteDocument(
        currency="USD",
        lines=[ExtractedLine(line_no=1, product_text="Amoxicillin", unit_price=Decimal("2.5000"))],
    )
    earlier = Decimal("3.3300")
    history = (
        Message.chase("Please confirm shelf life on line 1.", round_no=1),
        Message(
            role=MessageRole.SUPPLIER,
            round_no=1,
            body="Our price is now 3.3300.",
            supplied=(SuppliedField(line_no=1, field="unit_price", value=earlier),),
        ),
    )
    seen: set[Decimal] = set()
    for seed in range(20):
        reply = await reply_of(
            PersonaName.CONTRADICTORY,
            seed=seed,
            chase=CHASE_SHELF_LIFE_ONLY,
            round_no=2,
            history=history,
            document=document,
        )
        assert isinstance(reply, SupplierReply)
        value = reply.value_for(1, "unit_price")
        assert isinstance(value, Decimal)
        assert value != earlier
        seen.add(value)
    # Every revision is a move off 3.3300, not off the document's 2.5000.
    assert Decimal("2.5000") not in seen


async def test_contradictory_cannot_revise_a_price_that_was_never_given() -> None:
    """No previous price, no contradiction — it answers and says nothing about money."""
    priceless = QuoteDocument(
        currency="USD", lines=[ExtractedLine(line_no=1, product_text="Amoxicillin")]
    )
    reply = await reply_of(
        PersonaName.CONTRADICTORY, chase=CHASE_SHELF_LIFE_ONLY, document=priceless
    )
    assert isinstance(reply, SupplierReply)
    assert reply.value_for(1, "unit_price") is None


async def test_verbose_buries_correct_answers_in_noise() -> None:
    cooperative = await reply_of(PersonaName.COOPERATIVE, seed=31)
    verbose = await reply_of(PersonaName.VERBOSE, seed=31)
    assert isinstance(cooperative, SupplierReply)
    assert isinstance(verbose, SupplierReply)

    # Same answers.
    assert {field for _, field in verbose.supplied_fields} == {
        field for _, field in cooperative.supplied_fields
    }
    # More words around them, and every value still literally present — the noise
    # is what extraction has to survive, so it must not have eaten the content.
    assert len(verbose.body) > len(cooperative.body)
    assert states_every_value(verbose.body, verbose.supplied)


# ------------------------------------------------------------- reading the chase text


def test_field_cues_match_on_word_boundaries() -> None:
    """`cif` is a substring of "specific"; a bare substring match invents a request."""
    document = quote()
    assert "incoterm" not in _fields(parse_request("Any specific requirements?", document))
    assert "incoterm" in _fields(parse_request("Please confirm CIF terms.", document))


def test_a_chase_naming_a_line_asks_only_about_that_line() -> None:
    asked = parse_request("Could you confirm the unit price on line 2?", quote())
    assert set(asked) == {2}


def test_a_chase_naming_no_line_asks_about_the_whole_quote() -> None:
    asked = parse_request("Could you confirm the unit price?", quote())
    assert set(asked) == {1, 2}


def test_a_chase_that_asks_for_nothing_parses_to_nothing() -> None:
    assert parse_request("Thanks for your time, speak soon.", quote()) == {}


async def test_a_chase_that_asks_for_nothing_produces_a_reply_that_supplies_nothing() -> None:
    reply = await reply_of(PersonaName.COOPERATIVE, chase="Thanks, speak soon.")
    assert isinstance(reply, SupplierReply)
    assert reply.supplied == ()
    assert reply.body.strip()


# ----------------------------------------------------- structure before wording


async def test_no_client_means_no_model_call_and_a_usable_body() -> None:
    """The free path. The whole suite runs here; Wave 5 pays for the prose."""
    reply = await reply_of(PersonaName.COOPERATIVE)
    assert isinstance(reply, SupplierReply)
    assert reply.model_call is None
    assert states_every_value(reply.body, reply.supplied)


async def test_the_model_phrases_a_decision_it_did_not_make() -> None:
    """Same seed, with and without a client: identical structure, different prose."""
    client = ScriptedLLMClient(
        "Dear buyer,\n\nunit price 2.5000, shelf life 24 months, lead time 30 days.\n"
    )
    free = await reply_of(PersonaName.COOPERATIVE, seed=88)
    priced = await SupplierSimulator(client).reply(
        persona=PersonaName.COOPERATIVE,
        seed=88,
        original_quote=quote(),
        chase_message=CHASE_THREE_FIELDS,
        round_no=1,
    )
    assert isinstance(free, SupplierReply)
    assert isinstance(priced, SupplierReply)

    assert priced.supplied == free.supplied
    assert priced.delay_virtual == free.delay_virtual
    assert len(client.calls) == 1
    assert client.calls[0]["purpose"] == "simulation"


async def test_the_prompt_never_names_the_agents_request() -> None:
    """Even the wording call is inside the boundary: it sees decisions, not demands."""
    client = ScriptedLLMClient()
    await SupplierSimulator(client).reply(
        persona=PERSONAS[PersonaName.EVASIVE_ON_PRICE],
        seed=2,
        original_quote=quote(),
        chase_message=CHASE_THREE_FIELDS,
        round_no=1,
    )
    prompt = client.calls[0]["user"] + client.calls[0]["system"]
    assert CHASE_THREE_FIELDS not in prompt
    assert "outstanding" not in prompt.lower()
    assert "confidence" not in prompt.lower()


async def test_prose_that_drops_a_value_is_rejected_in_favour_of_the_composed_body() -> None:
    """The structured tuple is authoritative; a body disagreeing with it is a bug.

    The call is still reported even when its prose is discarded, so money spent
    stays visible in the ledger and in spec §10.2's per-stage attribution.
    """
    client = ScriptedLLMClient("Dear buyer, I will come back to you on all of that.\n")
    reply = await SupplierSimulator(client).reply(
        persona=PersonaName.COOPERATIVE,
        seed=88,
        original_quote=quote(),
        chase_message=CHASE_THREE_FIELDS,
        round_no=1,
    )
    assert isinstance(reply, SupplierReply)
    assert states_every_value(reply.body, reply.supplied)
    assert reply.body != client.prose
    assert reply.model_call is not None


async def test_a_persona_may_be_named_by_string_enum_or_object() -> None:
    document = quote()
    kwargs: dict[str, Any] = {
        "seed": 6,
        "original_quote": document,
        "chase_message": CHASE_THREE_FIELDS,
        "round_no": 1,
    }
    by_string = await SupplierSimulator().reply(persona="cooperative", **kwargs)
    by_enum = await SupplierSimulator().reply(persona=PersonaName.COOPERATIVE, **kwargs)
    by_object = await SupplierSimulator().reply(persona=PERSONAS[PersonaName.COOPERATIVE], **kwargs)
    assert by_string == by_enum == by_object


async def test_round_zero_is_rejected() -> None:
    with pytest.raises(ValueError, match="round_no"):
        await reply_of(PersonaName.COOPERATIVE, round_no=0)


# ------------------------------------------------------------------- the value types


def test_a_silence_must_have_a_positive_duration() -> None:
    # A zero-length silence would make the scheduler advance by nothing and spin.
    with pytest.raises(ValueError, match="positive duration"):
        Silence(persona=PersonaName.SILENT, seed=1, round_no=1, duration_virtual=timedelta(0))


def test_a_reply_with_an_empty_body_is_a_silence_not_a_reply() -> None:
    with pytest.raises(ValueError, match="Silence"):
        SupplierReply(persona=PersonaName.COOPERATIVE, seed=1, round_no=1, body="   ")


def test_a_supplied_field_must_name_a_real_extracted_field() -> None:
    with pytest.raises(ValueError, match="ExtractedLine"):
        SuppliedField(line_no=1, field="delivery_note", value="soon")


def test_an_agent_turn_cannot_carry_supplied_fields() -> None:
    with pytest.raises(ValueError, match="agent turn"):
        Message(
            role=MessageRole.AGENT,
            round_no=1,
            body="Please confirm the price.",
            supplied=(SuppliedField(line_no=1, field="unit_price", value=Decimal("1.0000")),),
        )


@pytest.mark.parametrize("persona", list(PersonaName))
async def test_every_outcome_round_trips_through_json(persona: PersonaName) -> None:
    """`fixtures/conversations/` is a committed artefact (plan.md Prompt 25)."""
    outcome = await reply_of(persona, seed=17)
    assert outcome_from_dict(outcome.to_dict()) == outcome


def test_compose_body_is_a_pure_function_of_its_arguments() -> None:
    import random

    supplied = (
        SuppliedField(line_no=1, field="unit_price", value=Decimal("2.5000")),
        SuppliedField(line_no=1, field="lead_time_days", value=30),
    )
    persona: Persona = PERSONAS[PersonaName.VERBOSE]
    first = compose_body(persona, supplied=supplied, withheld=frozenset(), rng=random.Random(3))
    second = compose_body(persona, supplied=supplied, withheld=frozenset(), rng=random.Random(3))
    assert first == second
    assert states_every_value(first, supplied)


# ------------------------------------------------------------------------- helpers


def _fields(request: object) -> set[str]:
    assert isinstance(request, dict)
    return {field for fields in request.values() for field in fields}


def _supplied(outcome: SupplierReply | Silence) -> frozenset[tuple[int, str]]:
    assert isinstance(outcome, SupplierReply)
    return outcome.supplied_fields


def _phrase_for(name: str) -> str:
    return {
        "unit_price": "the unit price",
        "shelf_life_months": "the remaining shelf life",
        "lead_time_days": "the lead time",
    }[name]

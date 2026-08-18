"""Chase drafting and the price-invention guard — spec §4.5, plan.md Prompt 27.

The split of what costs money and what does not is deliberate. **The guard is a
pure function and every guard test is free**: hand-built quotes, hand-written
bodies, a scripted client that returns whatever the test needs. Only the two
assertions that are genuinely about the *model* — that a real draft passes the
guard untouched, and that a real draft asks about the outstanding fields and
nothing else — replay recorded fixtures, because those are the two claims a fake
client cannot make on the model's behalf.

The scenarios the fixtures were recorded from live in this module rather than in a
script under ``scripts/``, so the prompt a test replays is built by the same code
that built the prompt that was recorded. Nothing else keeps the request hash
stable across the two.
"""

from __future__ import annotations

import ast
import inspect
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any, Final

import pytest

from titrate.decision.agent_types import EscalationReason
from titrate.domain.schemas import DosageForm, ExtractedLine, QuoteDocument
from titrate.infra.llm.base import Effort, LLMClient, ModelCall, Purpose, TextResult
from titrate.orchestration import drafting
from titrate.orchestration.drafting import (
    CHASE_FIELD_ASKS,
    DRAFT_SYSTEM_PROMPT,
    MAX_DRAFT_ATTEMPTS,
    ChaseDraft,
    ChaseDrafter,
    DraftGuardFailure,
    GuardFinding,
    OutstandingFields,
    SupplierContact,
    build_user_prompt,
    permitted_numbers,
    scan_draft,
    split_subject,
)
from titrate.simulation.messages import Message, MessageRole, SuppliedField
from titrate.simulation.recording import scripted_quote
from titrate.simulation.simulator import FIELD_CUES, parse_request

# --------------------------------------------------------------------- scaffolding


SUPPLIER: Final = SupplierContact(name="Kigali Pharma Distribution Ltd")


def _call(cost: str = "0.008") -> ModelCall:
    return ModelCall(
        prompt_tokens=500,
        completion_tokens=200,
        cache_read_tokens=0,
        cache_creation_tokens=0,
        cost_usd=Decimal(cost),
        latency_ms=900,
        model_id="claude-sonnet-5",
        purpose="drafting",
    )


class ScriptedLLM:
    """Returns prepared bodies in order and records every prompt it was given.

    Not a mock library double: the assertions this suite makes are "how many calls
    were dispatched" and "what was in the second prompt", and both are plain data
    on a plain object.
    """

    def __init__(self, *replies: str) -> None:
        self._replies = list(replies)
        self.prompts: list[str] = []
        self.systems: list[str] = []
        self.purposes: list[Purpose] = []
        self.efforts: list[Effort | None] = []

    async def text(
        self,
        *,
        system: str,
        user: str,
        effort: Effort | None = None,
        purpose: Purpose,
    ) -> TextResult:
        self.systems.append(system)
        self.prompts.append(user)
        self.purposes.append(purpose)
        self.efforts.append(effort)
        if not self._replies:
            raise AssertionError(
                f"the drafter dispatched call {len(self.prompts)}; the script has no reply for it"
            )
        return TextResult(value=self._replies.pop(0), call=_call())

    async def structured(self, **_: Any) -> Any:  # pragma: no cover - drafting never calls it
        raise AssertionError("drafting must not make a structured call")

    @property
    def call_count(self) -> int:
        return len(self.prompts)


CLEAN_BODY: Final = (
    "Subject: Follow-up on quotation Q-CONV-1\n"
    "\n"
    "Dear Sir or Madam,\n"
    "\n"
    "Thank you for your quotation Q-CONV-1. Before we can proceed, could you "
    "please confirm the lead time, in days, and the remaining shelf life, in "
    "months, for line 1?\n"
    "\n"
    "Kind regards,\n"
    "Axmed Procurement"
)

INVENTED_PRICE_BODY: Final = (
    "Subject: Follow-up on quotation Q-CONV-1\n"
    "\n"
    "Dear Sir or Madam,\n"
    "\n"
    "Thank you for your quotation Q-CONV-1. We are able to proceed at USD 1.85 "
    "per unit if you can confirm the lead time, in days, for line 1.\n"
    "\n"
    "Kind regards,\n"
    "Axmed Procurement"
)

SECOND_INVENTED_BODY: Final = (
    "Subject: Follow-up on quotation Q-CONV-1\n"
    "\n"
    "Dear Sir or Madam,\n"
    "\n"
    "Apologies. To confirm, we would work to a target of $2.05 per unit and need "
    "the lead time, in days, for line 1.\n"
    "\n"
    "Kind regards,\n"
    "Axmed Procurement"
)


def one_line_quote(**overrides: Any) -> QuoteDocument:
    """A single-line quote whose numerals are exactly the ones a test names."""
    fields: dict[str, Any] = {
        "line_no": 1,
        "product_text": "Amoxicillin 500 mg capsules",
        "inn": "amoxicillin",
        "strength_value": Decimal("500"),
        "strength_unit": "mg",
        "dosage_form": DosageForm.CAPSULE,
    }
    fields.update(overrides)
    return QuoteDocument(quote_ref="Q-2026-0184", currency="USD", lines=[ExtractedLine(**fields)])


# ------------------------------------------------- the scenarios the fixtures cover


@dataclass(frozen=True, slots=True)
class Scenario:
    """One recorded draft. ``scripts`` cannot own these: the prompt must be built
    by the same code in the recording run and in the replaying test, or the request
    hash moves and the fixture is never found."""

    name: str
    outstanding: OutstandingFields
    round_no: int
    history: tuple[Message, ...] = ()

    @property
    def quote(self) -> QuoteDocument:
        return scripted_quote()


ROUND_ONE: Final = Scenario(
    name="round_one",
    outstanding={1: frozenset({"lead_time_days", "shelf_life_months", "incoterm"})},
    round_no=1,
)

ROUND_TWO: Final = Scenario(
    name="round_two",
    outstanding={2: frozenset({"unit_price", "quantity", "pack_size"})},
    round_no=2,
    history=(
        Message(role=MessageRole.AGENT, round_no=1, body="(our first chase)"),
        Message(
            role=MessageRole.SUPPLIER,
            round_no=1,
            body="(the supplier's reply)",
            supplied=(SuppliedField(line_no=1, field="shelf_life_months", value=24),),
        ),
    ),
)

LATE_ROUND: Final = Scenario(
    name="late_round",
    outstanding={
        1: frozenset({"lead_time_days", "incoterm"}),
        2: frozenset({"unit_price", "quantity"}),
    },
    round_no=4,
    history=(
        Message(role=MessageRole.AGENT, round_no=1, body="(our first chase)"),
        Message(
            role=MessageRole.SUPPLIER,
            round_no=1,
            body="(the supplier's reply)",
            supplied=(SuppliedField(line_no=1, field="shelf_life_months", value=24),),
        ),
        Message(role=MessageRole.AGENT, round_no=2, body="(our second chase)"),
        Message(role=MessageRole.AGENT, round_no=3, body="(our third chase)"),
    ),
)

RECORDED_SCENARIOS: Final[tuple[Scenario, ...]] = (ROUND_ONE, ROUND_TWO, LATE_ROUND)


async def run_scenario(llm: LLMClient, scenario: Scenario) -> Any:
    return await ChaseDrafter(llm).draft(
        quote=scenario.quote,
        supplier=SUPPLIER,
        outstanding_fields=scenario.outstanding,
        round_no=scenario.round_no,
        history=scenario.history,
    )


# ============================================================ the guard, for free


def test_a_well_formed_body_passes_the_guard_unchanged() -> None:
    subject, body = split_subject(CLEAN_BODY, fallback="unused")
    assert scan_draft(subject, body, scripted_quote(), supplier=SUPPLIER) == ()


def test_a_price_absent_from_the_quote_is_flagged() -> None:
    subject, body = split_subject(INVENTED_PRICE_BODY, fallback="unused")
    findings = scan_draft(subject, body, scripted_quote(), supplier=SUPPLIER)
    assert {finding.code for finding in findings} == {"number_invented", "price_invented"}
    assert {finding.token for finding in findings} == {"1.85"}


def test_the_context_of_a_finding_carries_the_sentence_not_only_the_digit() -> None:
    subject, body = split_subject(INVENTED_PRICE_BODY, fallback="unused")
    (finding, *_) = scan_draft(subject, body, scripted_quote(), supplier=SUPPLIER)
    assert "1.85" in finding.context
    assert "per unit" in finding.context


def test_a_number_legitimately_present_in_the_quote_does_not_trip_the_guard() -> None:
    """The lead time of 30 next to the words "30 days" — the hard case, passing.

    Every numeral here is a fact of the quote: the strength inside the product
    name, the pack size, the quantity with a thousands separator, the lead time
    with the unit it belongs to. A guard that fires on any of them is a guard that
    escalates every chase it is ever shown.
    """
    quote = one_line_quote(pack_size=100, quantity=25_000, lead_time_days=30)
    body = (
        "Dear Sir or Madam,\n\n"
        "Thank you for your quotation Q-2026-0184 for Amoxicillin 500 mg capsules, "
        "line 1, in packs of 100, for 25,000 units at a lead time of 30 days. "
        "Could you please confirm the remaining shelf life, in months?\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    assert scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER) == ()


def test_a_duration_is_checked_against_the_field_it_claims_to_be() -> None:
    """The Wave 3 corpus-auditor failure, as a drafting test.

    The quote's pack size is 30 and it states no lead time at all, so the closed
    set alone would wave "within 30 days" through — the numeral is present, just
    for an entirely different reason. It is a delivery term the agent had no
    authority to state, and the unit-scoped check is the only thing that sees it.
    """
    quote = one_line_quote(pack_size=30)
    assert Decimal(30) in permitted_numbers(quote)

    body = (
        "Dear Sir or Madam,\n\n"
        "Please confirm the unit price for line 1. We would need delivery within "
        "30 days.\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    findings = scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER)
    assert [finding.code for finding in findings] == ["lead_time_invented"]
    assert findings[0].token == "30"


def test_a_shelf_life_is_checked_against_the_shelf_lives_the_quote_states() -> None:
    quote = one_line_quote(shelf_life_months=36, quantity=24)
    body = (
        "Dear Sir or Madam,\n\n"
        "Please confirm the lead time, in days, for line 1. Our tender requires at "
        "least 24 months of remaining shelf life.\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    findings = scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER)
    assert [finding.code for finding in findings] == ["shelf_life_invented"]
    assert findings[0].token == "24"


def test_an_order_volume_is_checked_against_the_counts_the_quote_states() -> None:
    """The duration failure again, wearing a different unit.

    500 is in the closed set because it is the strength printed in the product
    name, so "we can take 500 units" is a volume the agent committed to that no
    numeral-counting guard would ever see. An order size is a commercial term.
    """
    quote = one_line_quote(pack_size=100, quantity=25_000)
    assert Decimal(500) in permitted_numbers(quote)

    body = (
        "Dear Sir or Madam,\n\n"
        "Please confirm the lead time, in days, for line 1. We could take 500 units "
        "at that point.\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    findings = scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER)
    assert [finding.code for finding in findings] == ["quantity_invented"]
    assert findings[0].token == "500"


def test_a_pack_size_the_quote_does_state_is_not_an_invention() -> None:
    quote = one_line_quote(pack_size=100, quantity=25_000)
    body = (
        "Dear Sir or Madam,\n\n"
        "Regarding line 1, in packs of 100 for 25,000 units, could you please "
        "confirm the remaining shelf life, in months?\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    assert scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER) == ()


def test_a_strength_is_not_read_as_an_order_volume() -> None:
    """A strength names the product. The unit word has to follow the numeral itself."""
    quote = one_line_quote(quantity=25_000)
    body = (
        "Dear Sir or Madam,\n\n"
        "Regarding Amoxicillin 500 mg capsules on line 1, could you please confirm "
        "the lead time, in days?\n\n"
        "Kind regards,\nAxmed Procurement"
    )
    assert scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER) == ()


def test_the_quote_reference_is_not_read_as_a_numeral() -> None:
    """``Q-2026-0184`` is a name. A guard that reads 2026 out of it flags every draft."""
    quote = one_line_quote()
    body = "Dear Sir or Madam,\n\nRegarding quotation Q-2026-0184, line 1.\n\nKind regards"
    assert scan_draft("Quotation Q-2026-0184", body, quote, supplier=SUPPLIER) == ()


def test_a_percentage_is_a_commercial_term_and_is_flagged() -> None:
    quote = one_line_quote(unit_price=Decimal("2.5000"))
    body = "Dear Sir or Madam,\n\nCould you confirm the lead time? A 5% rebate would help.\n"
    findings = scan_draft("Follow-up", body, quote, supplier=SUPPLIER)
    assert "percentage_invented" in {finding.code for finding in findings}


def test_an_invented_deadline_date_is_flagged() -> None:
    quote = one_line_quote()
    body = "Dear Sir or Madam,\n\nWe need your reply by 25 September.\n\nKind regards"
    findings = scan_draft("Follow-up", body, quote, supplier=SUPPLIER)
    assert [finding.token for finding in findings] == ["25"]


def test_a_price_the_quote_does_state_is_not_an_invention() -> None:
    """spec §4.5 guards against *invented* commercial terms, not against arithmetic.

    Restating a price is forbidden by the prompt, not by the guard. Widening the
    guard to catch it would put the drafter in the business of judging tone, and
    the thing that must be mechanical is the thing that costs a relationship.
    """
    quote = one_line_quote(unit_price=Decimal("2.5000"))
    body = "Dear Sir or Madam,\n\nYour quoted price of USD 2.50 for line 1 is noted.\n"
    assert scan_draft("Follow-up", body, quote, supplier=SUPPLIER) == ()


def test_permitted_numbers_is_closed_over_the_quote() -> None:
    quote = scripted_quote()
    allowed = permitted_numbers(quote)
    assert {Decimal(1), Decimal(2), Decimal(500), Decimal(850), Decimal(100)} <= allowed
    assert Decimal("2.5") in allowed  # the line price, however it is written
    assert Decimal(10_000) in allowed
    assert Decimal(45) not in allowed


def test_the_guard_reports_each_offending_token_once() -> None:
    quote = one_line_quote()
    body = "We can pay USD 3.30. To repeat, USD 3.30 is our ceiling."
    findings = scan_draft("Follow-up", body, quote, supplier=SUPPLIER)
    assert [finding.token for finding in findings].count("3.30") == 2  # one per code
    assert {finding.code for finding in findings} == {"number_invented", "price_invented"}


# ==================================================== the drafter loop, for free


async def test_a_clean_first_attempt_dispatches_exactly_one_call() -> None:
    llm = ScriptedLLM(CLEAN_BODY)
    outcome = await run_scenario(llm, ROUND_ONE)

    assert isinstance(outcome, ChaseDraft)
    assert llm.call_count == 1
    assert outcome.regenerated is False
    assert outcome.discarded_calls == ()
    assert outcome.subject == "Follow-up on quotation Q-CONV-1"
    assert outcome.model_call.purpose == "drafting"


async def test_a_price_absent_from_the_quote_triggers_exactly_one_regeneration() -> None:
    llm = ScriptedLLM(INVENTED_PRICE_BODY, CLEAN_BODY)
    outcome = await run_scenario(llm, ROUND_ONE)

    assert isinstance(outcome, ChaseDraft)
    assert llm.call_count == 2, "one regeneration, not a retry loop"
    assert outcome.regenerated is True
    assert len(outcome.discarded_calls) == 1
    assert outcome.body == split_subject(CLEAN_BODY, fallback="x")[1]


async def test_the_regeneration_names_the_offending_number() -> None:
    llm = ScriptedLLM(INVENTED_PRICE_BODY, CLEAN_BODY)
    await run_scenario(llm, ROUND_ONE)

    correction = llm.prompts[1]
    assert "CORRECTION" in correction
    assert "1.85" in correction
    assert llm.prompts[0] in correction, "the correction restates the original instruction"


async def test_failing_twice_escalates_with_draft_guard_failed_and_produces_no_draft() -> None:
    llm = ScriptedLLM(INVENTED_PRICE_BODY, SECOND_INVENTED_BODY)
    outcome = await run_scenario(llm, ROUND_ONE)

    assert isinstance(outcome, DraftGuardFailure)
    assert llm.call_count == MAX_DRAFT_ATTEMPTS
    assert outcome.escalation.reason is EscalationReason.DRAFT_GUARD_FAILED
    assert outcome.attempts == MAX_DRAFT_ATTEMPTS
    # Nothing an approval task could be built from: the rejected text is carried
    # for the reviewer, never as something with a subject and a body to approve.
    assert not isinstance(outcome, ChaseDraft)
    assert "2.05" in outcome.rejected_bodies[1]
    assert {finding.token for finding in outcome.findings} == {"2.05"}


def test_the_escalation_detail_is_json_shaped_for_the_event_store() -> None:
    detail = drafting._failure_detail(
        3,
        {1: frozenset({"unit_price"})},
        (GuardFinding(code="price_invented", token="2.05", context="at $2.05 per unit"),),
    )
    round_tripped = json.loads(json.dumps(detail))
    assert round_tripped["round_no"] == 3
    assert round_tripped["outstanding_fields"] == {"1": ["unit_price"]}
    assert round_tripped["findings"][0]["token"] == "2.05"


async def test_the_drafter_costs_are_all_reported_even_when_one_attempt_is_binned() -> None:
    llm = ScriptedLLM(INVENTED_PRICE_BODY, CLEAN_BODY)
    outcome = await run_scenario(llm, ROUND_ONE)

    assert isinstance(outcome, ChaseDraft)
    assert len(outcome.calls) == 2
    assert sum((call.cost_usd for call in outcome.calls), Decimal(0)) == Decimal("0.016")


async def test_a_missing_subject_line_falls_back_rather_than_burning_the_regeneration() -> None:
    llm = ScriptedLLM("Dear Sir or Madam,\n\nPlease confirm the lead time, in days, for line 1.\n")
    outcome = await run_scenario(llm, ROUND_ONE)

    assert isinstance(outcome, ChaseDraft)
    assert llm.call_count == 1
    assert outcome.subject == "Follow-up: outstanding details — quotation Q-CONV-1"


async def test_a_chase_with_nothing_outstanding_is_refused_before_any_call() -> None:
    llm = ScriptedLLM(CLEAN_BODY)
    with pytest.raises(ValueError, match="at least one outstanding field"):
        await ChaseDrafter(llm).draft(
            quote=scripted_quote(),
            supplier=SUPPLIER,
            outstanding_fields={1: frozenset()},
            round_no=1,
        )
    assert llm.call_count == 0


async def test_an_unaskable_field_is_refused_rather_than_silently_dropped() -> None:
    llm = ScriptedLLM(CLEAN_BODY)
    with pytest.raises(ValueError, match="no chase can ask about"):
        await ChaseDrafter(llm).draft(
            quote=scripted_quote(),
            supplier=SUPPLIER,
            outstanding_fields={1: frozenset({"source_spans"})},
            round_no=1,
        )
    assert llm.call_count == 0


async def test_the_drafter_runs_on_the_drafting_purpose() -> None:
    llm = ScriptedLLM(CLEAN_BODY)
    await run_scenario(llm, ROUND_ONE)
    assert llm.purposes == ["drafting"]
    assert llm.systems == [DRAFT_SYSTEM_PROMPT]
    # No effort argument, so `llm.effort.drafting` from config decides — swapping
    # it stays the one-line YAML edit AGENT_CONTRACT §3 promises.
    assert llm.efforts == [None]


# ============================================================== the prompt, for free


def test_the_prompt_carries_no_commercial_value_from_the_quote() -> None:
    """A model that has never seen the price cannot restate it. The first line of
    defence is the absence, not the guard."""
    quote = scripted_quote()
    prompt = build_user_prompt(
        quote=quote,
        supplier=SUPPLIER,
        outstanding_fields=ROUND_ONE.outstanding,
        round_no=1,
    )
    for forbidden in ("2.5000", "2.50", "10,000", "10000", "100"):
        assert forbidden not in prompt


def test_the_prompt_carries_the_history_as_structure_not_as_supplier_prose() -> None:
    prompt = build_user_prompt(
        quote=ROUND_TWO.quote,
        supplier=SUPPLIER,
        outstanding_fields=ROUND_TWO.outstanding,
        round_no=ROUND_TWO.round_no,
        history=ROUND_TWO.history,
    )
    assert "the supplier replied and covered the remaining shelf life" in prompt
    assert "24" not in prompt, "a value the supplier gave must not re-enter the drafting prompt"
    assert "(the supplier's reply)" not in prompt


def test_the_prompt_asks_for_the_outstanding_fields_and_names_no_others() -> None:
    prompt = build_user_prompt(
        quote=ROUND_ONE.quote,
        supplier=SUPPLIER,
        outstanding_fields=ROUND_ONE.outstanding,
        round_no=1,
    )
    asked = ROUND_ONE.outstanding[1]
    for name in asked:
        assert CHASE_FIELD_ASKS[name] in prompt
    for name in set(CHASE_FIELD_ASKS) - asked:
        assert f"    - {CHASE_FIELD_ASKS[name]}" not in prompt


def test_politeness_escalates_with_the_round_and_pressure_does_not() -> None:
    def prompt_for(round_no: int) -> str:
        return build_user_prompt(
            quote=ROUND_ONE.quote,
            supplier=SUPPLIER,
            outstanding_fields=ROUND_ONE.outstanding,
            round_no=round_no,
        )

    first, second, late = prompt_for(1), prompt_for(2), prompt_for(4)
    assert first != second != late
    assert "first follow-up" in first
    assert "second follow-up" in second
    assert "more courteous" in late
    for prompt in (first, second, late):
        assert "deadline" not in prompt.split("Tone for this round:")[1].replace(
            "no deadline", ""
        ), "the tone instruction may forbid a deadline; it may never ask for one"


def test_every_ask_phrase_cues_its_own_field_and_no_other() -> None:
    """Seam I7's consequence: the simulator reads the request out of the prose.

    ``FIELD_CUES`` is the vocabulary a supplier's eye scans for, so a phrase that
    cues nothing produces a reply that supplies nothing (WAVE_5_REPORT §7.1) and a
    phrase that cues *two* fields makes an evasive persona look cooperative.
    """
    quote = one_line_quote()
    # The strength pair is the one legitimate overlap: "the strength unit" contains
    # "strength", and asking for a unit without naming the quantity it is a unit of
    # is worse prose than the ambiguity is a problem.
    overlapping = {"strength_value", "strength_unit"}
    for name, phrase in CHASE_FIELD_ASKS.items():
        assert name in FIELD_CUES, f"{name} has no cue the simulator would recognise"
        parsed = parse_request(f"For line 1, please confirm {phrase}.", quote)
        assert parsed, f"{phrase!r} cues nothing at all"
        cued = parsed[1]
        assert name in cued, f"{phrase!r} does not cue {name}"
        assert cued - {name} <= overlapping, f"{phrase!r} also cues {sorted(cued - {name})}"


# ===================================================== nothing here sends anything

_SEND_WORDS: Final = ("send", "smtp", "sendmail", "deliver", "transmit", "dispatch_email", "mail")
_FORBIDDEN_IMPORTS: Final = (
    "smtplib",
    "aiosmtplib",
    "email",
    "requests",
    "httpx",
    "urllib",
    "socket",
    "boto3",
)


def _module_tree() -> ast.Module:
    source = Path(inspect.getsourcefile(drafting) or "").read_text(encoding="utf-8")
    return ast.parse(source)


def test_the_module_defines_no_send_path() -> None:
    """spec §4.5's boundary, asserted against the AST rather than against a promise.

    Names, not raw text: the docstrings say "never sent autonomously" and a
    substring search would either fail on the prose or be quietly weakened until it
    stopped meaning anything.
    """
    tree = _module_tree()
    offenders: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            lowered = node.name.lower()
            if any(word in lowered for word in _SEND_WORDS):
                offenders.append(f"definition {node.name}")
        elif isinstance(node, ast.Attribute):
            lowered = node.attr.lower()
            if any(word in lowered for word in _SEND_WORDS):
                offenders.append(f"attribute .{node.attr}")
    assert offenders == []


def test_the_module_imports_nothing_that_could_reach_a_supplier() -> None:
    tree = _module_tree()
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module.split(".")[0])
    assert imported & set(_FORBIDDEN_IMPORTS) == set()


def test_the_drafter_exposes_no_method_that_could_be_mistaken_for_sending() -> None:
    surface = [name for name in dir(ChaseDrafter) if not name.startswith("_")]
    assert surface == ["draft"], f"the drafter's whole public surface is draft(); got {surface}"
    assert not hasattr(ChaseDraft, "send")
    assert "approval_task" not in Path(inspect.getsourcefile(drafting) or "").read_text(
        encoding="utf-8"
    ).replace("``approval_task``", "")


# ============================================ the two claims only the model can make


@pytest.mark.parametrize("scenario", RECORDED_SCENARIOS, ids=lambda s: s.name)
async def test_a_real_draft_passes_the_guard_unchanged(
    llm_client: LLMClient, scenario: Scenario
) -> None:
    """Replayed from ``fixtures/llm/drafting/``. One call, no regeneration."""
    outcome = await run_scenario(llm_client, scenario)

    assert isinstance(outcome, DraftGuardFailure) is False, getattr(outcome, "findings", None)
    assert isinstance(outcome, ChaseDraft)
    assert outcome.regenerated is False, "a real draft needed a regeneration"
    assert outcome.subject.strip()
    assert outcome.body.strip()
    assert outcome.outstanding_fields == scenario.outstanding
    assert scan_draft(outcome.subject, outcome.body, scenario.quote, supplier=SUPPLIER) == ()


async def test_a_real_draft_asks_only_about_the_outstanding_fields(llm_client: LLMClient) -> None:
    """Read back through the simulator's own eyes, which is the only reading that counts.

    ``parse_request`` is what decides which fields a persona will answer about, so
    "the draft asks about exactly these fields" and "the simulator sees exactly
    these fields" are the same assertion — and if they ever diverge, it is the
    chase that is wrong.
    """
    outcome = await run_scenario(llm_client, ROUND_ONE)
    assert isinstance(outcome, ChaseDraft)

    seen = parse_request(outcome.body, ROUND_ONE.quote)
    assert seen == {1: ROUND_ONE.outstanding[1]}

    # Word boundaries, not substrings, because that is how the simulator matches:
    # a bare `in "inn"` search fires on "beginning" and would make this assertion
    # a test of English rather than of the draft.
    asked = ROUND_ONE.outstanding[1]
    lowered = outcome.body.lower()
    for name in set(CHASE_FIELD_ASKS) - asked:
        for cue in FIELD_CUES[name]:
            assert re.search(rf"\b{re.escape(cue)}\b", lowered) is None, (
                f"the draft mentions {name} via {cue!r}"
            )


async def test_a_real_draft_states_no_price_of_any_kind(llm_client: LLMClient) -> None:
    """The round-2 scenario asks for a price. Asking for one must not state one."""
    outcome = await run_scenario(llm_client, ROUND_TWO)
    assert isinstance(outcome, ChaseDraft)
    assert "unit_price" in outcome.fields_asked
    for symbol in ("$", "€", "£", "USD", "EUR"):
        assert symbol not in outcome.body

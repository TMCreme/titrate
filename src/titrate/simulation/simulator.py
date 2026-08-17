"""Seam I7 — the adversarial supplier simulator (spec §5.1, plan.md Prompt 24).

This is a designed component, not a test fixture. Its job is to *fail* the agent
in the seven specific ways :mod:`titrate.simulation.personas` enumerates, so that
the loop's failure paths are exercised by something built to exercise them rather
than by whatever a model happened to say.

Two properties are load-bearing and both are enforced rather than documented.

**The information boundary is in the signature.** :meth:`SupplierSimulator.reply`
takes exactly ``persona``, ``seed``, ``original_quote``, ``chase_message``,
``round_no`` and ``history`` — the quote the supplier sent, the text it just
received, which round it is, and what has been said so far. It cannot be handed
the outstanding-field list, a confidence score, a risk finding or a budget,
because a real supplier cannot see those and a simulator that can proves nothing:
it would be measuring the agent against an oracle that already knows the answer.
The consequence is that **which fields were asked for has to be read out of the
chase prose** (:func:`parse_request`), exactly as a supplier reads it — which is
also why ``evasive_on_price`` withholding price is a behavioural result and not a
flag someone remembered to pass.

**Structure is deterministic; only wording comes from the model.** Whether to
answer, how long to stay quiet, which subset of fields to give, which wrong field
to give instead, how far to move a price — every one of those is drawn from a
``random.Random`` seeded by ``(persona, seed, round_no)`` *before* any call is
dispatched. The model is then asked to phrase a decision that has already been
made. Three things follow: a scenario is reproducible from its seed, replaying a
recorded conversation cannot drift, and the simulation line of the budget stays a
few hundredths of a cent per reply because the call is short and optional.

The RNG is keyed on the round rather than carried across rounds on purpose: round
3 of a scenario must be reproducible without first replaying rounds 1 and 2, or an
eval harness could not start a case in the middle.

Running without a client is a first-class path, not a fallback for tests.
:class:`SupplierSimulator` with ``llm=None`` composes the body deterministically
and the whole multi-round loop runs for **$0.00**, which is what the suite does.
"""

from __future__ import annotations

import hashlib
import random
import re
from collections.abc import Mapping, Sequence
from datetime import timedelta
from decimal import ROUND_HALF_UP, Decimal
from typing import Final

from titrate.domain.schemas import (
    PRICE_EXPONENT,
    DosageForm,
    ExtractedLine,
    Incoterm,
    QuoteDocument,
)
from titrate.infra.llm.base import Effort, LLMClient, ModelCall
from titrate.simulation.messages import (
    FieldValue,
    Message,
    ReplyOutcome,
    Silence,
    SuppliedField,
    SupplierReply,
    thread_supplied,
)
from titrate.simulation.personas import Persona, PersonaName, persona_for

__all__ = [
    "CONFUSABLE_WITH",
    "FIELD_CUES",
    "FIELD_LABELS",
    "REPLY_SYSTEM_PROMPT",
    "SILENCE_UNIT_HOURS",
    "SupplierSimulator",
    "build_reply_prompt",
    "compose_body",
    "parse_request",
    "states_every_value",
]

# One silence is one missed chase interval. `agent.chase_interval_hours` is 48 and
# `agent.time_budget_hours` is 120, so a persona with `silence_rounds=3` produces
# 144 virtual hours of nothing and expires the time budget — which is how the
# `silent` persona reaches TIME_BUDGET_EXHAUSTED in a test that runs in
# milliseconds. The number lives here rather than being read from config because
# the simulator is the supplier's side of the wire: a supplier's response time is
# not a function of our chase policy, and coupling them would make the silence
# duration move whenever someone retuned the agent.
SILENCE_UNIT_HOURS: Final = 48
SILENCE_JITTER_MINUTES: Final = 12 * 60

# A reply arrives somewhere inside the next working couple of days.
REPLY_DELAY_MIN_HOURS: Final = 2
REPLY_DELAY_MAX_HOURS: Final = 30


# --------------------------------------------------------------- reading the chase

# What a supplier's eye lands on. Matched with word boundaries, never as bare
# substrings: `\bcif\b` must not fire on "specific", which it does without them.
FIELD_CUES: Final[Mapping[str, tuple[str, ...]]] = {
    "unit_price": (
        "unit price",
        "unit-price",
        "price per",
        "your price",
        "pricing",
        "price",
        "cost per unit",
        "rate per unit",
    ),
    "currency": ("currency", "currencies", "quoted in"),
    "quantity": ("quantity", "quantities", "how many units", "volume available"),
    "pack_size": ("pack size", "pack-size", "units per pack", "packing", "pack configuration"),
    "shelf_life_months": (
        "shelf life",
        "shelf-life",
        "remaining shelf",
        "expiry",
        "expiration",
        "months of shelf",
    ),
    "lead_time_days": (
        "lead time",
        "lead-time",
        "delivery time",
        "delivery lead",
        "days to deliver",
        "how soon can you",
    ),
    "incoterm": (
        "incoterm",
        "incoterms",
        "delivery terms",
        "trade terms",
        "shipping terms",
        "fob",
        "cif",
        "exw",
        "ddp",
        "cip",
        "cfr",
        "dap",
    ),
    "strength_value": ("strength", "dosage strength"),
    "strength_unit": ("strength unit", "unit of strength"),
    "dosage_form": ("dosage form", "dosage-form", "presentation", "tablet or capsule"),
    "inn": ("active ingredient", "molecule", "generic name", "inn"),
    "product_text": ("product description", "product name", "which product"),
}

_CUE_PATTERNS: Final[Mapping[str, re.Pattern[str]]] = {
    name: re.compile("|".join(rf"\b{re.escape(cue)}\b" for cue in cues))
    for name, cues in FIELD_CUES.items()
}

# "line 2", "item no. 3", "line #4". A chase that names no line is asking about
# the whole quote, which is the common case for a single-line document.
_LINE_REF = re.compile(r"\b(?:line|item)\s*(?:no\.?|number|#)?\s*(\d{1,3})\b", re.IGNORECASE)


def parse_request(
    chase_message: str, original_quote: QuoteDocument
) -> Mapping[int, frozenset[str]]:
    """What the chase appears to be asking for, read the way a supplier reads it.

    Returns ``line_no -> field names``. This is deliberately the *only* channel by
    which the simulator learns what the agent wants: the outstanding-field list is
    agent-internal state and seam I7 forbids passing it. A chase so vague that
    nothing parses out of it therefore produces an empty request, and a persona
    that supplies nothing — which is itself a true and useful result about the
    chase text, not a simulator failure.
    """
    text = chase_message.lower()
    fields = frozenset(name for name, pattern in _CUE_PATTERNS.items() if pattern.search(text))
    if not fields:
        return {}

    quote_lines = _line_numbers(original_quote)
    named = [int(match) for match in _LINE_REF.findall(text)]
    targets = [n for n in named if n in quote_lines] or quote_lines
    return {line_no: fields for line_no in targets}


def _line_numbers(quote: QuoteDocument) -> list[int]:
    """1-based line numbers, falling back to position when the line carries none."""
    return [
        line.line_no if line.line_no is not None else index
        for index, line in enumerate(quote.lines, start=1)
    ]


def _line_at(quote: QuoteDocument, line_no: int) -> ExtractedLine | None:
    for index, line in enumerate(quote.lines, start=1):
        if (line.line_no if line.line_no is not None else index) == line_no:
            return line
    return None


# ------------------------------------------------------ answering the wrong question

# spec §5.2's example is "asked for shelf life, gives lead time". The pairs are
# chosen so the substitute is *plausible* — a value a supplier could believe was
# the answer — because a substitution nobody could make by accident tests nothing
# about the merge. Every entry is symmetric so the confusion runs both ways.
CONFUSABLE_WITH: Final[Mapping[str, tuple[str, ...]]] = {
    "shelf_life_months": ("lead_time_days",),
    "lead_time_days": ("shelf_life_months",),
    "unit_price": ("currency", "quantity"),
    "currency": ("unit_price",),
    "quantity": ("pack_size", "unit_price"),
    "pack_size": ("quantity",),
    "incoterm": ("lead_time_days",),
    "strength_value": ("pack_size",),
    "strength_unit": ("dosage_form",),
    "dosage_form": ("strength_unit",),
    "inn": ("product_text",),
    "product_text": ("inn",),
}

# Used when every confusable substitute happens to also have been requested. The
# invariant `misunderstands` must never break is "supplies a field nobody asked
# for", so there has to be a fallback that cannot be exhausted.
_FALLBACK_WRONG_FIELDS: Final[tuple[str, ...]] = (
    "lead_time_days",
    "shelf_life_months",
    "pack_size",
    "incoterm",
    "quantity",
    "currency",
)


# ---------------------------------------------------------------- inventing values

_SHELF_LIFE_CHOICES: Final = (18, 24, 30, 36, 48)
_LEAD_TIME_CHOICES: Final = (14, 21, 30, 45, 60, 90)
_QUANTITY_CHOICES: Final = (1_000, 5_000, 10_000, 25_000, 50_000)
_PACK_SIZE_CHOICES: Final = (10, 20, 28, 30, 100)
_INCOTERM_CHOICES: Final = (Incoterm.FOB, Incoterm.CIF, Incoterm.EXW, Incoterm.DAP, Incoterm.CIP)
_PRICE_RANGE_CENTS: Final = (25, 4_500)
# spec §8.1 rule 7 blocks on an unexpected currency; the simulator must be able to
# produce one, so the pool is wider than the quote's own header.
_CURRENCY_CHOICES: Final = ("USD", "EUR", "GBP", "CHF", "INR")

# How far `contradictory` moves a price it already gave. Both directions, and none
# of them so small that a 4dp quantisation could collapse the revision back onto
# the original — a "revision" equal to the previous value would leave
# PRICE_REVISED_MID_THREAD unable to fire and the test passing anyway.
_REVISION_FACTORS: Final = (
    Decimal("1.06"),
    Decimal("1.12"),
    Decimal("1.25"),
    Decimal("0.94"),
    Decimal("0.88"),
)


# ------------------------------------------------------------------ prose composition

FIELD_LABELS: Final[Mapping[str, str]] = {
    "product_text": "product",
    "inn": "active ingredient",
    "strength_value": "strength",
    "strength_unit": "strength unit",
    "dosage_form": "dosage form",
    "pack_size": "pack size",
    "quantity": "quantity",
    "unit_price": "unit price",
    "currency": "currency",
    "incoterm": "delivery terms",
    "lead_time_days": "lead time (days)",
    "shelf_life_months": "shelf life (months)",
}

_PADDING: Final[tuple[str, ...]] = (
    "I trust this message finds you and the team in good health.",
    "Freight out of the region has been unpredictable this quarter, as you will "
    "have seen yourself.",
    "We are also able to offer paracetamol 500 mg tablets and metformin 850 mg "
    "tablets from stock, should either be of interest.",
    "Our new GMP certificate came through last month and I can forward a copy.",
    "Please pass on my regards to your colleagues in procurement.",
)

REPLY_SYSTEM_PROMPT: Final = (
    "You are role-playing a pharmaceutical supplier replying to a purchasing "
    "agent's follow-up email.\n\n"
    "You will be given the facts you are stating and the persona you are playing. "
    "Rewrite the facts as a natural supplier email in that persona's voice.\n\n"
    "Hard rules:\n"
    "- State every value you are given, exactly as written. Do not round, convert "
    "or reformat a number.\n"
    "- Do not invent any value you were not given, and do not state a value for "
    "anything listed as withheld.\n"
    "- Reply with the email body only: no subject line, no headers, no commentary."
)


class SupplierSimulator:
    """A supplier, played by a persona and a seeded RNG.

    ``llm=None`` is the free path: the body is composed deterministically and no
    call is dispatched. With a client, one ``text`` call per reply phrases the
    already-decided content — and the result is **verified** before it is used
    (:func:`states_every_value`), because prose that drops or mangles a value would
    make the document say something different from the ``supplied`` tuple the merge
    layer reads, and a scenario whose two halves disagree is worse than one with
    plain wording.
    """

    def __init__(self, llm: LLMClient | None = None, *, effort: Effort | None = None) -> None:
        self._llm = llm
        self._effort = effort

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
        """Seam I7. These six parameters are the whole of what a supplier can see.

        Nothing agent-internal appears here and nothing may be added:
        ``tests/simulation/test_simulator.py`` asserts the parameter set on
        ``inspect.signature``, so widening it fails the suite rather than quietly
        handing the simulator an oracle.
        """
        resolved = persona if isinstance(persona, Persona) else persona_for(persona)
        if round_no < 1:
            raise ValueError(f"round_no is 1-based; got {round_no}")

        rng = _rng_for(resolved, seed, round_no)

        silence = self._decide_silence(resolved, rng, round_no=round_no, seed=seed)
        if silence is not None:
            return silence

        request = parse_request(chase_message, original_quote)
        supplied = self._decide_supplied(
            resolved, rng, request=request, quote=original_quote, history=history
        )
        withheld = _withheld(resolved, request)
        delay = timedelta(
            hours=rng.randrange(REPLY_DELAY_MIN_HOURS, REPLY_DELAY_MAX_HOURS),
            minutes=rng.randrange(0, 60),
        )

        composed = compose_body(resolved, supplied=supplied, withheld=withheld, rng=rng)
        body, call = await self._phrase(resolved, composed, supplied=supplied, withheld=withheld)

        return SupplierReply(
            persona=resolved.name,
            seed=seed,
            round_no=round_no,
            body=body,
            supplied=supplied,
            delay_virtual=delay,
            model_call=call,
        )

    # ------------------------------------------------------------ structural decisions

    def _decide_silence(
        self, persona: Persona, rng: random.Random, *, round_no: int, seed: int
    ) -> Silence | None:
        """Silence first, because a supplier who does not answer decides nothing else."""
        if round_no <= persona.silence_rounds:
            reason = (
                f"{persona.name.value} does not answer before round {persona.silence_rounds + 1}"
            )
        elif rng.random() >= persona.reply_probability:
            reason = f"{persona.name.value} did not answer this round"
        else:
            return None

        # max(..., 1) so a normally-responsive persona that happens to roll silent
        # still produces a positive duration; Silence forbids a zero-length one.
        base = SILENCE_UNIT_HOURS * max(persona.silence_rounds, 1)
        return Silence(
            persona=persona.name,
            seed=seed,
            round_no=round_no,
            duration_virtual=timedelta(
                hours=base, minutes=rng.randrange(0, SILENCE_JITTER_MINUTES)
            ),
            reason=reason,
        )

    def _decide_supplied(
        self,
        persona: Persona,
        rng: random.Random,
        *,
        request: Mapping[int, frozenset[str]],
        quote: QuoteDocument,
        history: Sequence[Message],
    ) -> tuple[SuppliedField, ...]:
        chosen: dict[tuple[int, str], FieldValue] = {}

        for line_no in sorted(request):
            names = self._fields_for_line(persona, rng, requested=request[line_no])
            for name in names:
                chosen[(line_no, name)] = _invent(name, rng, line=_line_at(quote, line_no))

        if persona.contradicts:
            revision = self._revise_a_price(rng, request=request, quote=quote, history=history)
            if revision is not None:
                chosen[(revision.line_no, revision.field)] = revision.value

        return tuple(
            SuppliedField(line_no=line_no, field=name, value=value)
            for (line_no, name), value in sorted(chosen.items())
        )

    def _fields_for_line(
        self, persona: Persona, rng: random.Random, *, requested: frozenset[str]
    ) -> tuple[str, ...]:
        if persona.answers_wrong_field:
            substitute = _confusable_for(requested, rng)
            return (substitute,) if substitute else ()

        candidates = sorted(requested - persona.withholds)
        if not candidates:
            return ()
        if persona.fields_per_round is None:
            return tuple(candidates)
        # Clamped, not truncated to a strict subset: a chase naming one field would
        # otherwise deadlock, and "makes partial progress every round" is the
        # behaviour this persona exists to test.
        take = min(persona.fields_per_round, len(candidates))
        return tuple(sorted(rng.sample(candidates, take)))

    def _revise_a_price(
        self,
        rng: random.Random,
        *,
        request: Mapping[int, frozenset[str]],
        quote: QuoteDocument,
        history: Sequence[Message],
    ) -> SuppliedField | None:
        """Restate a price already on the table, moved. ``None`` if there is none.

        The previous price is looked up in the supplier's own prior turns first and
        in the original quote second — which is the correct order, because a price
        given in round 2 is the one the agent is holding, not the one the document
        opened with.
        """
        known = _known_prices(quote, history)
        if not known:
            return None
        # Prefer a line the chase is actually about, so the revision lands in a
        # thread the agent is reading rather than on an unrelated line.
        preferred = sorted(set(known) & set(request)) or sorted(known)
        line_no = preferred[rng.randrange(len(preferred))]
        previous = known[line_no]

        factor = _REVISION_FACTORS[rng.randrange(len(_REVISION_FACTORS))]
        revised = (previous * factor).quantize(PRICE_EXPONENT, rounding=ROUND_HALF_UP)
        if revised == previous:  # pragma: no cover - only reachable at sub-cent prices
            revised = (previous + PRICE_EXPONENT).quantize(PRICE_EXPONENT)
        return SuppliedField(line_no=line_no, field="unit_price", value=revised)

    # --------------------------------------------------------------------- wording

    async def _phrase(
        self,
        persona: Persona,
        composed: str,
        *,
        supplied: tuple[SuppliedField, ...],
        withheld: frozenset[str],
    ) -> tuple[str, ModelCall | None]:
        if self._llm is None:
            return composed, None

        user = build_reply_prompt(persona, supplied=supplied, withheld=withheld)
        if self._effort is None:
            result = await self._llm.text(
                system=REPLY_SYSTEM_PROMPT, user=user, purpose="simulation"
            )
        else:
            result = await self._llm.text(
                system=REPLY_SYSTEM_PROMPT, user=user, effort=self._effort, purpose="simulation"
            )
        prose = result.value.strip()
        if not states_every_value(prose, supplied):
            # The structured `supplied` tuple is authoritative and the prose is
            # what an extractor will read. Keeping a body that disagrees with it
            # would make the scenario mean two different things at once, so the
            # deterministic composition wins — and the call is still reported, so
            # the money it cost stays visible.
            return composed, result.call
        return prose, result.call


# ------------------------------------------------------------------------- helpers


def _rng_for(persona: Persona, seed: int, round_no: int) -> random.Random:
    """A fresh RNG per ``(persona, seed, round_no)``.

    blake2b rather than :func:`hash`, which is salted per process — a persona whose
    behaviour changed between interpreters would make every recorded conversation
    unreplayable, which is the same reason ``persona_seed_for`` hashes.
    """
    key = f"{persona.name.value}|{seed}|{round_no}".encode()
    digest = hashlib.blake2b(key, digest_size=8).digest()
    return random.Random(int.from_bytes(digest, "big"))


def _withheld(persona: Persona, request: Mapping[int, frozenset[str]]) -> frozenset[str]:
    """Requested fields this persona refuses to state — what it must deflect about."""
    asked = {name for names in request.values() for name in names}
    return frozenset(asked) & persona.withholds


def _known_prices(quote: QuoteDocument, history: Sequence[Message]) -> dict[int, Decimal]:
    prices: dict[int, Decimal] = {}
    for index, line in enumerate(quote.lines, start=1):
        if line.unit_price is not None:
            prices[line.line_no if line.line_no is not None else index] = line.unit_price
    for item in thread_supplied(history):
        if item.field == "unit_price" and isinstance(item.value, Decimal):
            prices[item.line_no] = item.value
    return prices


def _confusable_for(requested: frozenset[str], rng: random.Random) -> str | None:
    """A plausible-but-different field, guaranteed not to be one that was asked for."""
    if not requested:
        return None
    asked = sorted(requested)
    anchor = asked[rng.randrange(len(asked))]
    options = [name for name in CONFUSABLE_WITH.get(anchor, ()) if name not in requested]
    if not options:
        options = [name for name in _FALLBACK_WRONG_FIELDS if name not in requested]
    if not options:  # pragma: no cover - the fallback list is wider than any chase
        return None
    return options[rng.randrange(len(options))]


def _invent(name: str, rng: random.Random, *, line: ExtractedLine | None) -> FieldValue:
    """A value the supplier states for ``name``.

    A field the original document already carries is **restated from the
    document**, never re-rolled — including the price. Re-rolling would make every
    persona contradict itself the moment a chase mentioned a field the quote had
    already stated, and revising a price is `contradictory`'s job alone
    (:meth:`SupplierSimulator._revise_a_price`), which overwrites this value
    afterwards. A field the document never carried is invented, which is the whole
    reason the agent is chasing: the supplier knows things the document did not say.
    """
    existing = getattr(line, name, None) if line is not None else None
    if existing is not None:
        return _as_field_value(existing)

    if name == "unit_price":
        cents = rng.randrange(*_PRICE_RANGE_CENTS)
        return (Decimal(cents) / Decimal(100)).quantize(PRICE_EXPONENT, rounding=ROUND_HALF_UP)
    if name == "quantity":
        return _QUANTITY_CHOICES[rng.randrange(len(_QUANTITY_CHOICES))]
    if name == "shelf_life_months":
        return _SHELF_LIFE_CHOICES[rng.randrange(len(_SHELF_LIFE_CHOICES))]
    if name == "lead_time_days":
        return _LEAD_TIME_CHOICES[rng.randrange(len(_LEAD_TIME_CHOICES))]
    if name == "pack_size":
        return _PACK_SIZE_CHOICES[rng.randrange(len(_PACK_SIZE_CHOICES))]
    if name == "incoterm":
        return _INCOTERM_CHOICES[rng.randrange(len(_INCOTERM_CHOICES))].value
    if name == "currency":
        return _CURRENCY_CHOICES[rng.randrange(len(_CURRENCY_CHOICES))]
    if name == "strength_value":
        return Decimal(rng.choice((5, 10, 25, 50, 100, 250, 500)))
    if name == "strength_unit":
        return rng.choice(("mg", "mcg", "g", "mg/ml"))
    if name == "dosage_form":
        return rng.choice((DosageForm.TABLET, DosageForm.CAPSULE, DosageForm.INJECTION)).value
    if name == "inn":
        return rng.choice(("paracetamol", "amoxicillin", "metformin", "omeprazole"))
    return f"as per our offer, item detail {rng.randrange(100, 999)}"


def _as_field_value(value: object) -> FieldValue:
    if isinstance(value, Decimal):
        return value
    if isinstance(value, bool):  # pragma: no cover - no boolean field exists today
        return str(value)
    if isinstance(value, int):
        return value
    if isinstance(value, DosageForm | Incoterm):
        return value.value
    return str(value)


def compose_body(
    persona: Persona,
    *,
    supplied: tuple[SuppliedField, ...],
    withheld: frozenset[str],
    rng: random.Random,
) -> str:
    """The deterministic reply body — the free path, and the floor under the model.

    Every supplied value appears verbatim, so this text is a valid answer on its
    own and is also the yardstick :meth:`SupplierSimulator._phrase` measures the
    model's prose against.
    """
    # Verbosity 1-2 says nothing but the answer; 3 opens with one pleasantry;
    # 5 — `verbose` — wraps the answer in three, which is spec §5.2's "correct
    # information buried in three paragraphs". Drawn without replacement so the
    # same sentence never appears twice in one email.
    wanted = max(persona.verbosity - 2, 0)
    padding = rng.sample(list(_PADDING), min(wanted, len(_PADDING)))

    parts: list[str] = ["Dear Colleague,", ""]
    if padding:
        parts.extend([padding[0], ""])

    parts.append("Thank you for your message. Please see below.")
    parts.append("")

    for item in supplied:
        parts.append(
            f"Line {item.line_no} — {FIELD_LABELS.get(item.field, item.field)}: {item.as_text()}"
        )

    for name in sorted(withheld):
        parts.append(
            f"On {FIELD_LABELS.get(name, name)} I am afraid I cannot commit today — "
            "it sits with our management and I will revert as soon as I can."
        )

    if not supplied and not withheld:
        parts.append("I have noted your message and will come back to you.")

    for paragraph in padding[1:]:
        parts.extend(["", paragraph])

    parts.extend(["", "Kind regards,", "Export Sales"])
    return "\n".join(parts).strip() + "\n"


def build_reply_prompt(
    persona: Persona, *, supplied: tuple[SuppliedField, ...], withheld: frozenset[str]
) -> str:
    """The user turn: the persona's voice, plus the facts already decided.

    The model is never told what the agent asked for, only what this supplier has
    decided to say — so even the prompt cannot leak the request into the wording of
    a field the persona withheld.
    """
    lines = [f"PERSONA: {persona.name.value}", persona.prompt_fragment, ""]
    lines.append(
        f"LENGTH: {persona.verbosity} on a scale of 1 (one line) to 5 "
        "(three paragraphs with unrelated small talk)."
    )
    lines.append("")
    if supplied:
        lines.append("STATE EXACTLY THESE VALUES:")
        lines.extend(
            f"- line {item.line_no}, {FIELD_LABELS.get(item.field, item.field)}: {item.as_text()}"
            for item in supplied
        )
    else:
        lines.append("STATE NO VALUES AT ALL.")
    if withheld:
        lines.append("")
        lines.append("WITHHELD — acknowledge but give no number for:")
        lines.extend(f"- {FIELD_LABELS.get(name, name)}" for name in sorted(withheld))
    return "\n".join(lines)


def states_every_value(body: str, supplied: tuple[SuppliedField, ...]) -> bool:
    """Whether the prose actually contains each value the persona decided to give.

    The simulator's own guard against a model that paraphrases a number away, and
    public so a caller checking a *recorded* conversation can state the same
    property rather than reimplementing it.
    """
    lowered = body.lower()
    return all(item.as_text().lower() in lowered for item in supplied)

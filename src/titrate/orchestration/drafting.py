"""Chase drafting and the price-invention guard — spec §4.5, plan.md Prompt 27.

**This module is the autonomy boundary of the whole project, and the boundary is
that it cannot send anything.** It turns "we still need these fields from this
supplier" into a subject line and a body, and it stops there. There is no
transport here, no address book, no queue: the draft goes to an
``approval_task`` and a person decides. The rule spec §4.5 states is that the
agent may *read* the outside world freely but anything that speaks to a supplier
in the buyer's name needs a human, and the reason is an asymmetry of cost — a
wrong internal state costs a re-run, a wrong outbound email costs a supplier
relationship. ``tests/orchestration/test_drafting.py`` asserts the absence of a
send path against the module's AST rather than trusting this paragraph.

Three decisions are load-bearing.

**The drafter is never told a price.** :func:`build_user_prompt` passes the quote
reference, the line numbers, the product descriptions and the list of fields to
ask about — and no commercial value at all. A model cannot restate, round or
renegotiate a number it was not given, so spec §4.5's "never restate or
renegotiate a price" is enforced by what is *absent* from the prompt first and by
the guard second. The same reasoning applies to prior correspondence: history
reaches the prompt as a digest of who spoke in which round and which field names
they addressed, never as the supplier's prose, because that prose is full of
values.

**The guard is a closed set, plus unit-scoped checks on top of it.** Every
numeral in the draft must be a numeral the original quote contains. That alone
would miss the failure `simulation/rendering.py` found while auditing the
generated corpus: an invented "valid for 30 days" slips through a closed set
whenever 30 happens to be some other line's pack size. So durations and prices
are additionally checked against the field they claim to be —
``N days`` against the quote's lead times, ``N months`` against its shelf lives,
anything wearing a currency against its unit prices. A number legitimately
present for a *different reason* is the hard case, and it is the one
:func:`scan_draft` is built around.

**Failing the guard twice is not a retry loop.** One regeneration with an
explicit correction, and then the quotation escalates with
``DRAFT_GUARD_FAILED``. :func:`ChaseDrafter.draft` returns
``ChaseDraft | DraftGuardFailure`` rather than raising, so the caller's ``match``
is exhaustive under mypy and "we did not manage to write a safe email" is an
outcome the executor has to handle rather than an exception it might swallow.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal, InvalidOperation
from types import MappingProxyType
from typing import Any, Final, TypeAlias

from titrate.decision.agent_types import Escalate, EscalationReason
from titrate.domain.schemas import ExtractedLine, QuoteDocument
from titrate.infra.llm.base import Effort, LLMClient, ModelCall, TextResult
from titrate.simulation.messages import Message, MessageRole

__all__ = [
    "BUYER_SIGNATURE",
    "CHASE_FIELD_ASKS",
    "DRAFT_SYSTEM_PROMPT",
    "MAX_DRAFT_ATTEMPTS",
    "ChaseDraft",
    "ChaseDrafter",
    "DraftGuardFailure",
    "DraftOutcome",
    "GuardFinding",
    "SupplierContact",
    "build_correction_prompt",
    "build_user_prompt",
    "permitted_numbers",
    "scan_draft",
    "split_subject",
]

#: One regeneration, then escalate. Not a retry budget: a second failure means the
#: model is not going to stop inventing on this input, and spending a third call
#: to find that out delays a human who now has to write the email anyway.
MAX_DRAFT_ATTEMPTS: Final = 2

BUYER_SIGNATURE: Final = "Axmed Procurement"


# --------------------------------------------------------------------- who we ask


@dataclass(frozen=True, slots=True)
class SupplierContact:
    """The supplier, as much of them as a drafter is allowed to need.

    Deliberately not ``domain.models.Supplier``: an ORM row carries a session, and
    a prompt builder that holds one is a prompt builder that can lazy-load half
    the schema while composing a sentence. The executor projects the row onto this
    at the call site.
    """

    name: str
    contact_name: str | None = None

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ValueError("SupplierContact.name must not be blank")

    @property
    def salutation(self) -> str:
        return f"Dear {self.contact_name}" if self.contact_name else "Dear Sir or Madam"


def _as_contact(supplier: SupplierContact | str) -> SupplierContact:
    return supplier if isinstance(supplier, SupplierContact) else SupplierContact(name=supplier)


# ------------------------------------------------------------------ what we ask for

#: The exact phrase the draft uses for each field. Every phrase contains a cue
#: from ``simulation.simulator.FIELD_CUES``, because seam I7 forbids telling the
#: simulator which fields were requested — it has to read them out of the prose,
#: exactly as a supplier does. The wording here is therefore load-bearing for the
#: simulation and not a matter of taste: a chase that cues nothing produces a
#: reply that supplies nothing (WAVE_5_REPORT §7.1, seam 3).
#:
#: No phrase contains a cue belonging to a *different* field. "the currency this
#: is quoted in" rather than "the currency the price is quoted in", because
#: `price` is a `unit_price` cue and the second wording would make every currency
#: question read as a price question.
CHASE_FIELD_ASKS: Final[Mapping[str, str]] = MappingProxyType(
    {
        "unit_price": "the unit price",
        "currency": "the currency this is quoted in",
        "quantity": "the quantity you can release",
        "pack_size": "the pack size",
        "shelf_life_months": "the remaining shelf life, in months",
        "lead_time_days": "the lead time, in days",
        "incoterm": "the delivery terms",
        "strength_value": "the strength",
        "strength_unit": "the strength unit",
        "dosage_form": "the dosage form",
        "inn": "the active ingredient",
        "product_text": "the product description",
    }
)

_ASKABLE_FIELDS: Final[frozenset[str]] = frozenset(CHASE_FIELD_ASKS)


OutstandingFields: TypeAlias = Mapping[int, frozenset[str]]


def _freeze_outstanding(raw: OutstandingFields) -> OutstandingFields:
    """Validate and freeze ``line_no -> field names``, dropping empty lines.

    Rejects a field nobody can be asked about rather than silently omitting it: a
    chase that quietly drops a request would leave the field outstanding forever
    and the loop would spend its whole round budget asking for nothing.
    """
    frozen: dict[int, frozenset[str]] = {}
    for line_no, names in raw.items():
        if not isinstance(line_no, int) or isinstance(line_no, bool):
            raise TypeError(f"outstanding_fields keys are line numbers (int); got {line_no!r}")
        if isinstance(names, str):
            raise TypeError(
                f"outstanding_fields[{line_no}] must be a set of field names, not a bare string"
            )
        wanted = frozenset(names)
        unknown = sorted(wanted - _ASKABLE_FIELDS)
        if unknown:
            raise ValueError(
                f"outstanding_fields[{line_no}] names {unknown}, which no chase can ask about; "
                f"askable fields are {sorted(_ASKABLE_FIELDS)}"
            )
        if wanted:
            frozen[line_no] = wanted
    return MappingProxyType(frozen)


# ------------------------------------------------------------------------ the draft


@dataclass(frozen=True, slots=True)
class GuardFinding:
    """One numeral the draft states that the original quote does not support.

    ``context`` is carried because the reviewer this ends up in front of needs to
    see the sentence, not the digit: "45" means nothing and "we would need 45
    days" is a decision about delivery the agent had no authority to make.
    """

    code: str
    token: str
    context: str

    def to_dict(self) -> dict[str, str]:
        return {"code": self.code, "token": self.token, "context": self.context}


@dataclass(frozen=True, slots=True)
class ChaseDraft:
    """A follow-up email that passed the guard. **Approved by nobody yet.**

    ``model_call`` is the call that produced the accepted text.
    ``discarded_calls`` holds the call of a first attempt the guard rejected, so
    the money a regeneration cost stays visible to spec §10.2's per-stage cost
    attribution instead of vanishing with the text it bought.
    """

    subject: str
    body: str
    outstanding_fields: OutstandingFields
    model_call: ModelCall
    round_no: int = 1
    discarded_calls: tuple[ModelCall, ...] = ()

    def __post_init__(self) -> None:
        if not self.subject.strip():
            raise ValueError("a draft must carry a subject")
        if not self.body.strip():
            raise ValueError("a draft must carry a body")
        object.__setattr__(self, "outstanding_fields", _freeze_outstanding(self.outstanding_fields))

    @property
    def regenerated(self) -> bool:
        """True when the guard rejected an earlier attempt at this draft."""
        return bool(self.discarded_calls)

    @property
    def calls(self) -> tuple[ModelCall, ...]:
        """Every call this draft cost, in the order they were made."""
        return (*self.discarded_calls, self.model_call)

    @property
    def fields_asked(self) -> frozenset[str]:
        return frozenset(name for names in self.outstanding_fields.values() for name in names)


@dataclass(frozen=True, slots=True)
class DraftGuardFailure:
    """Two attempts, both inventing numbers. Nothing is sent and nobody is asked to send it.

    ``escalation`` is a ready-made seam I6 :class:`~titrate.decision.agent_types.Escalate`
    so the executor persists a decision rather than re-deriving one: the module
    that knows *why* the draft is unusable is the module that names the reason.
    """

    escalation: Escalate
    rejected_bodies: tuple[str, ...]
    findings: tuple[GuardFinding, ...]
    calls: tuple[ModelCall, ...]
    outstanding_fields: OutstandingFields = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.escalation.reason is not EscalationReason.DRAFT_GUARD_FAILED:
            raise ValueError(
                f"DraftGuardFailure carries DRAFT_GUARD_FAILED; got {self.escalation.reason!r}"
            )
        object.__setattr__(self, "outstanding_fields", _freeze_outstanding(self.outstanding_fields))

    @property
    def attempts(self) -> int:
        return len(self.rejected_bodies)


#: What one call to :meth:`ChaseDrafter.draft` can produce. Sealed on purpose: a
#: caller matching on it is told by mypy when it forgets the failure branch, which
#: is the branch that must not turn into a send.
DraftOutcome: TypeAlias = ChaseDraft | DraftGuardFailure


# ------------------------------------------------------------------------ the guard

# A numeral, with optional thousands separators and a decimal part. Same shape as
# the corpus auditor's, so "what counts as a number" means one thing in the two
# places this project checks a model against a closed set.
_NUMBER: Final = re.compile(r"\d[\d,]*(?:\.\d+)?")

_DAYS: Final = re.compile(
    r"(\d[\d,]*(?:\.\d+)?)\s*(?:calendar\s+|working\s+|business\s+)?days?\b", re.IGNORECASE
)
_WEEKS: Final = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*weeks?\b", re.IGNORECASE)
_MONTHS: Final = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*months?\b", re.IGNORECASE)

_CURRENCY_WORDS: Final = r"(?:USD|EUR|GBP|CHF|INR|dollars?|euros?|pounds?|cents?)"
# A number wearing a currency, in the three ways prose writes one.
_PRICE_PATTERNS: Final[tuple[re.Pattern[str], ...]] = (
    re.compile(r"[$€£₹]\s*(\d[\d,]*(?:\.\d+)?)"),
    re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*{_CURRENCY_WORDS}\b", re.IGNORECASE),
    re.compile(rf"\b{_CURRENCY_WORDS}\s*(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE),
    # "a price of 2.40", "priced at 2.40", "rate of 2.40", "cost of 2.40". The
    # window is short and stops at a sentence end so a price question and an
    # unrelated numeral in the next clause are not read as one statement.
    re.compile(
        r"\b(?:price|priced|prices|rate|cost|costs)\b[^.\n]{0,32}?(\d[\d,]*(?:\.\d+)?)",
        re.IGNORECASE,
    ),
)

_PERCENT: Final = re.compile(r"(\d[\d,]*(?:\.\d+)?)\s*(?:%|per\s?cent\b|percent\b)", re.IGNORECASE)

# A count wearing the thing it counts. Same reasoning as the duration checks: a
# volume is a commercial term, so "we can take 100 units" must be a count the
# quote states even when 100 is in the closed set for some other reason. The unit
# word has to follow the numeral immediately, which is what keeps "500 mg
# capsules" out of it — the strength is not an order size.
_COUNTED_THINGS: Final = (
    r"(?:units?|pieces?|pcs\.?|tablets?|capsules?|vials?|ampoules?|doses?|packs?"
    r"|packets?|cartons?|boxes?|bottles?|blisters?)"
)
_QUANTITY: Final = re.compile(rf"(\d[\d,]*(?:\.\d+)?)\s*{_COUNTED_THINGS}\b", re.IGNORECASE)
_PACK_OF: Final = re.compile(r"packs?\s+of\s+(\d[\d,]*(?:\.\d+)?)", re.IGNORECASE)

# "line 1", "item no. 3" — the same shape the simulator reads a chase for. A line
# number is a label, and the scoped checks below must not read one as a value:
# "confirm the unit price for line 1" would otherwise report an invented price of
# 1 on every chase that names a line, which is every chase. It stays in the text
# the *closed set* sees, so a reference to a line the quote does not have is still
# caught there.
_LINE_REF: Final = re.compile(r"\b(?:line|item)s?\s*(?:no\.?|number|#)?\s*\d{1,3}\b", re.IGNORECASE)


def _squeeze(text: str) -> str:
    return " ".join(text.split())


def _decimal_or_none(token: str) -> Decimal | None:
    try:
        return Decimal(token.replace(",", ""))
    except InvalidOperation:  # pragma: no cover - the regex cannot produce one
        return None


def _line_no_of(line: ExtractedLine, position: int) -> int:
    return line.line_no if line.line_no is not None else position


def permitted_numbers(quote: QuoteDocument) -> frozenset[Decimal]:
    """Every numeral a draft about ``quote`` is allowed to contain.

    Closed by construction. Digits that are part of a *name* — "500 mg" inside a
    product description, "5ml" inside a strength unit — are permitted because the
    draft has to be able to say which product it is asking about; digits that are
    part of a *value* are permitted because the quote already states them. Nothing
    else is.
    """
    allowed: set[Decimal] = set()
    for position, line in enumerate(quote.lines, start=1):
        allowed.add(Decimal(_line_no_of(line, position)))
        for naming in (line.product_text, line.inn, line.strength_unit):
            for token in _NUMBER.findall(naming or ""):
                if (value := _decimal_or_none(token)) is not None:
                    allowed.add(value)
        for numeric in (
            line.strength_value,
            line.unit_price,
            None if line.pack_size is None else Decimal(line.pack_size),
            None if line.quantity is None else Decimal(line.quantity),
            None if line.lead_time_days is None else Decimal(line.lead_time_days),
            None if line.shelf_life_months is None else Decimal(line.shelf_life_months),
        ):
            if numeric is not None:
                allowed.add(numeric)
    return frozenset(allowed)


def _stated(quote: QuoteDocument, attribute: str) -> frozenset[Decimal]:
    values: set[Decimal] = set()
    for line in quote.lines:
        value = getattr(line, attribute)
        if value is not None:
            values.add(value if isinstance(value, Decimal) else Decimal(value))
    return frozenset(values)


def _identity_stripped(text: str, quote: QuoteDocument, supplier: SupplierContact | None) -> str:
    """Remove the strings whose digits are names before any numeral is counted.

    ``Q-2026-0184`` is a reference, not a quantity, and a guard that reads 2026
    out of it either flags every draft that quotes its own subject line or —
    worse — silently permits "2026" as a price.
    """
    stripped = text
    identities = [quote.quote_ref, quote.supplier_ref]
    if supplier is not None:
        identities.extend([supplier.name, supplier.contact_name])
    for token in identities:
        if token:
            stripped = stripped.replace(token, " ")
    return stripped


def _context_of(text: str, token: str) -> str:
    """A short window around the first occurrence of ``token``, for the reviewer."""
    index = text.find(token)
    if index < 0:  # pragma: no cover - the token came out of this text
        return token
    start = max(0, index - 40)
    end = min(len(text), index + len(token) + 40)
    return ("..." if start else "") + text[start:end].strip() + ("..." if end < len(text) else "")


def scan_draft(
    subject: str,
    body: str,
    quote: QuoteDocument,
    *,
    supplier: SupplierContact | None = None,
) -> tuple[GuardFinding, ...]:
    """Numerals the draft states that the quote does not support. Empty means safe.

    Biased toward flagging, as plan.md Prompt 27 requires: a false positive costs
    one regeneration and a false negative costs a supplier relationship. Four
    checks, in increasing specificity.

    1.  **The closed set.** Any numeral not in :func:`permitted_numbers`.
    2.  **Durations.** ``N days`` / ``N weeks`` must be a lead time the quote
        states, ``N months`` a shelf life it states — *even when N is in the
        closed set*. This is the check the corpus auditor learned the hard way:
        "valid for 30 days" is invisible to a closed set whenever some line's
        pack size is 30, and it is a delivery term nobody agreed to.
    3.  **Money.** A numeral wearing a currency symbol, a currency word or a
        price word must be a unit price the quote states. The drafter is never
        shown a price (:func:`build_user_prompt`), so in practice any such
        numeral is invented; the check is written against the quote anyway so it
        stays correct for a caller that does show one.
    4.  **Counts.** ``N units`` must be a quantity or a pack size the quote
        states and ``packs of N`` a pack size, for the same reason durations are
        scoped: an order volume is a commercial term, and "we can take 100
        units" is invisible to the closed set whenever 100 is some line's
        strength.
    5.  **Percentages.** A percentage is a discount, a rebate or a tolerance —
        all of them commercial terms, none of them in a quote's schema, so the
        closed set is the only thing they can be checked against.
    """
    text = _squeeze(f"{subject}\n{body}")
    countable = _identity_stripped(text, quote, supplier)
    scoped = _LINE_REF.sub(" line ", countable)
    findings: list[GuardFinding] = []
    seen: set[tuple[str, str]] = set()

    def record(code: str, token: str) -> None:
        if (code, token) in seen:
            return
        seen.add((code, token))
        findings.append(GuardFinding(code=code, token=token, context=_context_of(text, token)))

    allowed = permitted_numbers(quote)
    for token in _NUMBER.findall(countable):
        value = _decimal_or_none(token)
        if value is not None and value not in allowed:
            record("number_invented", token)

    for pattern, code, attribute in (
        (_DAYS, "lead_time_invented", "lead_time_days"),
        (_WEEKS, "lead_time_invented", "lead_time_days"),
        (_MONTHS, "shelf_life_invented", "shelf_life_months"),
    ):
        stated = _stated(quote, attribute)
        for token in pattern.findall(scoped):
            value = _decimal_or_none(token)
            if value is not None and value not in stated:
                record(code, token)

    prices = _stated(quote, "unit_price")
    for pattern in _PRICE_PATTERNS:
        for token in pattern.findall(scoped):
            value = _decimal_or_none(token)
            if value is not None and value not in prices:
                record("price_invented", token)

    # A pack size is a legitimate way to say how many, so "100 units" checks
    # against both; "packs of 100" is specifically a pack size and checks against
    # that alone.
    pack_sizes = _stated(quote, "pack_size")
    for pattern, code, stated in (
        (_QUANTITY, "quantity_invented", _stated(quote, "quantity") | pack_sizes),
        (_PACK_OF, "pack_size_invented", pack_sizes),
    ):
        for token in pattern.findall(scoped):
            value = _decimal_or_none(token)
            if value is not None and value not in stated:
                record(code, token)

    for token in _PERCENT.findall(scoped):
        value = _decimal_or_none(token)
        if value is not None and value not in allowed:
            record("percentage_invented", token)

    return tuple(findings)


# ----------------------------------------------------------------------- the prompt

DRAFT_SYSTEM_PROMPT: Final = (
    "You are a pharmaceutical procurement officer writing a short follow-up email "
    "to a supplier about a quotation they already sent.\n\n"
    "Your only purpose is to ask for the missing information you are given. "
    "You are not negotiating and you have no authority to agree anything.\n\n"
    "Hard rules:\n"
    "- Ask only for the items listed under 'Please ask for'. Do not ask about "
    "anything else, and do not ask a question that is not on that list.\n"
    "- Use the exact wording given for each item, so the supplier answers the "
    "question you meant.\n"
    "- Never state, restate, propose, estimate or negotiate a price, a discount "
    "or any other commercial term.\n"
    "- Write no number that is not already in the quotation as given to you. No "
    "prices, no quantities, no dates, no deadlines, no delivery windows, no "
    "validity periods, no percentages. Small counts are spelled as words.\n"
    "- Refer to a line by its number and product description exactly as given.\n"
    "- Be brief and professional: a greeting, at most two short paragraphs, a "
    "sign-off. No bullet lists of terms, no invoice-style tables.\n"
    "- Apply no pressure. Do not threaten to withdraw, set a deadline, or imply "
    "a consequence.\n\n"
    "Reply with a subject line on the first line, in the form 'Subject: ...', "
    "then a blank line, then the email body and nothing else."
)

#: Tone per round. Politeness escalates, pressure does not — spec §4.5's boundary
#: is about not speaking for the buyer, and a third chase that starts hinting at
#: consequences is doing exactly that.
_ROUND_TONE: Final[Mapping[int, str]] = MappingProxyType(
    {
        1: (
            "This is the first follow-up. Be direct and businesslike, thank them "
            "for the quotation, and ask plainly."
        ),
        2: (
            "This is the second follow-up. Be warmer and slightly more formal. "
            "Acknowledge that the earlier message may not have reached the right "
            "person. Add no urgency and no deadline."
        ),
    }
)
_LATE_ROUND_TONE: Final = (
    "This is a later follow-up in the same thread. Be markedly more courteous and "
    "more formal than a first approach: apologise for returning to the matter, "
    "acknowledge they are busy, and keep the request itself unchanged. Add no "
    "urgency, no deadline and no consequence of any kind — extra politeness is "
    "the only thing that escalates."
)


def _tone_for(round_no: int) -> str:
    return _ROUND_TONE.get(round_no, _LATE_ROUND_TONE)


def _line_label(quote: QuoteDocument, line_no: int) -> str:
    for position, line in enumerate(quote.lines, start=1):
        if _line_no_of(line, position) == line_no:
            return line.product_text or line.inn or "(product not stated)"
    return "(line not in the quotation)"


def _history_digest(history: Sequence[Message]) -> str:
    """Prior correspondence as structure, never as the supplier's prose.

    The supplier's own words are full of values — a price they revised, a lead
    time they offered — and feeding them back into a drafting prompt is the most
    likely way a draft ends up restating a commercial term. What the drafter
    actually needs from history is who spoke when and what they addressed, and
    that is what this passes.
    """
    if not history:
        return "No earlier messages in this thread."
    lines: list[str] = []
    for message in history:
        if message.role is MessageRole.AGENT:
            lines.append(f"- round {message.round_no}: we wrote to the supplier.")
            continue
        addressed = sorted({supplied.field for supplied in message.supplied})
        if addressed:
            named = ", ".join(CHASE_FIELD_ASKS.get(name, name) for name in addressed)
            lines.append(f"- round {message.round_no}: the supplier replied and covered {named}.")
        else:
            lines.append(
                f"- round {message.round_no}: the supplier replied without covering "
                "anything that was asked."
            )
    return "\n".join(lines)


def build_user_prompt(
    *,
    quote: QuoteDocument,
    supplier: SupplierContact,
    outstanding_fields: OutstandingFields,
    round_no: int,
    history: Sequence[Message] = (),
) -> str:
    """The whole of what the drafter is told. **No commercial value appears here.**

    Not an oversight and not a token saving: a model that has never seen the price
    cannot restate it, cannot round it and cannot offer a better one. Spec §4.5's
    "never restate or renegotiate a price" is a property of this function before it
    is a property of the guard, and the guard is the second line rather than the
    first.
    """
    frozen = _freeze_outstanding(outstanding_fields)
    parts = [
        f"Supplier: {supplier.name}",
        f"Their quotation reference: {quote.quote_ref or '(none given)'}",
        f"Follow-up round: {round_no}",
        "",
        "Thread so far:",
        _history_digest(history),
        "",
        "Please ask for:",
    ]
    for line_no in sorted(frozen):
        parts.append(f"  Line {line_no} — {_line_label(quote, line_no)}:")
        for name in sorted(frozen[line_no]):
            parts.append(f"    - {CHASE_FIELD_ASKS[name]}")
    parts.extend(
        [
            "",
            "Tone for this round:",
            _tone_for(round_no),
            "",
            f"Sign off as {BUYER_SIGNATURE}.",
        ]
    )
    return "\n".join(parts)


def build_correction_prompt(user: str, findings: Iterable[GuardFinding]) -> str:
    """The one regeneration, told exactly what was wrong with the first attempt.

    Naming the offending tokens matters more than restating the rule: "do not
    invent numbers" was already in the system prompt and the model wrote one
    anyway, so the correction has to be about *this* draft.
    """
    offenders = ", ".join(sorted({finding.token for finding in findings}))
    return (
        f"{user}\n\n"
        "CORRECTION — your previous attempt was rejected automatically.\n"
        f"It contained these numbers, which are not in the supplier's quotation: {offenders}.\n"
        "You have no authority to state any of them. Write the email again, asking "
        "for exactly the same items, containing no number that is not already in "
        "the quotation: no price, no quantity, no date, no deadline, no delivery "
        "window, no validity period and no percentage. Spell small counts as words."
    )


_SUBJECT_LINE: Final = re.compile(r"^\s*subject\s*:\s*(.+)$", re.IGNORECASE)


def split_subject(text: str, *, fallback: str) -> tuple[str, str]:
    """Separate the model's ``Subject:`` line from the body.

    A missing subject falls back to a deterministic one rather than failing the
    draft: the subject is the cheapest part of the email to get right without a
    model, and burning the single regeneration on a formatting slip would spend it
    on the wrong problem.
    """
    stripped = text.strip()
    first, _, rest = stripped.partition("\n")
    match = _SUBJECT_LINE.match(first)
    if match is None:
        return fallback, stripped
    body = rest.strip()
    return _squeeze(match.group(1)), body or stripped


def _fallback_subject(quote: QuoteDocument, round_no: int) -> str:
    reference = quote.quote_ref or quote.supplier_ref
    tail = f" — quotation {reference}" if reference else ""
    lead = "Follow-up" if round_no <= 1 else "Further follow-up"
    return f"{lead}: outstanding details{tail}"


# ---------------------------------------------------------------------- the drafter


class ChaseDrafter:
    """Writes the follow-up email. Cannot send it, and has no idea how one is sent.

    One call per attempt, at most :data:`MAX_DRAFT_ATTEMPTS` attempts, on
    ``purpose="drafting"`` — ``claude-sonnet-5`` by AGENT_CONTRACT §3, which is
    where the project recovers budget precisely because the risk here is held by a
    deterministic guard and a human approval step rather than by model judgement.
    """

    def __init__(self, llm: LLMClient, *, effort: Effort | None = None) -> None:
        self._llm = llm
        self._effort = effort

    async def draft(
        self,
        *,
        quote: QuoteDocument,
        supplier: SupplierContact | str,
        outstanding_fields: OutstandingFields,
        round_no: int,
        history: Sequence[Message] = (),
    ) -> DraftOutcome:
        """Draft one chase, guard it, and regenerate once if the guard fires.

        Returns a :class:`ChaseDraft` for a human to approve, or a
        :class:`DraftGuardFailure` carrying a ready-made ``DRAFT_GUARD_FAILED``
        escalation. It never returns text the guard rejected, and there is no
        parameter, flag or subclass hook by which a caller can ask it to.
        """
        if round_no < 1:
            raise ValueError(f"round_no is 1-based; got {round_no}")
        contact = _as_contact(supplier)
        frozen = _freeze_outstanding(outstanding_fields)
        if not frozen:
            raise ValueError("a chase must ask about at least one outstanding field")

        user = build_user_prompt(
            quote=quote,
            supplier=contact,
            outstanding_fields=frozen,
            round_no=round_no,
            history=history,
        )
        fallback = _fallback_subject(quote, round_no)

        calls: list[ModelCall] = []
        rejected: list[str] = []
        findings: tuple[GuardFinding, ...] = ()

        for attempt in range(1, MAX_DRAFT_ATTEMPTS + 1):
            prompt = user if attempt == 1 else build_correction_prompt(user, findings)
            result = await self._text(prompt)
            calls.append(result.call)
            subject, body = split_subject(result.value, fallback=fallback)
            findings = scan_draft(subject, body, quote, supplier=contact)
            if not findings:
                return ChaseDraft(
                    subject=subject,
                    body=body,
                    outstanding_fields=frozen,
                    model_call=result.call,
                    round_no=round_no,
                    discarded_calls=tuple(calls[:-1]),
                )
            rejected.append(f"Subject: {subject}\n\n{body}")

        return DraftGuardFailure(
            escalation=Escalate(
                reason=EscalationReason.DRAFT_GUARD_FAILED,
                detail=_failure_detail(round_no, frozen, findings),
            ),
            rejected_bodies=tuple(rejected),
            findings=findings,
            calls=tuple(calls),
            outstanding_fields=frozen,
        )

    async def _text(self, user: str) -> TextResult:
        if self._effort is None:
            return await self._llm.text(system=DRAFT_SYSTEM_PROMPT, user=user, purpose="drafting")
        return await self._llm.text(
            system=DRAFT_SYSTEM_PROMPT, user=user, effort=self._effort, purpose="drafting"
        )


def _failure_detail(
    round_no: int, outstanding: OutstandingFields, findings: tuple[GuardFinding, ...]
) -> dict[str, Any]:
    """JSON-shaped, because this lands in ``quote_event.detail`` and a reviewer reads it."""
    return {
        "round_no": round_no,
        "attempts": MAX_DRAFT_ATTEMPTS,
        "outstanding_fields": {
            str(line_no): sorted(names) for line_no, names in sorted(outstanding.items())
        },
        "findings": [finding.to_dict() for finding in findings],
    }

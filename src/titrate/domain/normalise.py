"""Turning messy supplier text into comparable data. Pure functions only.

This module is where "Paracetamol 500mg Tabs 1x1000" becomes something a
catalogue lookup can match against. It sits directly under the matching cascade
(spec §7.2) and under catalogue seeding, and both sides call the *same*
functions — a quote and the catalogue row it should match are only comparable if
they were normalised identically.

**The governing rule: return the absent value rather than a guessed one.**
A wrong normalisation is far more expensive than a missing one. A missing field
is visible — it lands in ``outstanding_fields``, the agent chases the supplier
for it, and a human sees a gap. A wrong field is invisible: it matches the wrong
catalogue product, prices against the wrong band, and reads as a confident
answer. So ``parse_strength("Augmentin 625")`` is ``None``, not ``625 mg``;
``normalise_dosage_form("solution")`` is ``UNKNOWN``, not ``ORAL_SOLUTION``; and
``normalise_pack_size("carton of 12 bottles of 30")`` is ``None``, not ``360``.

No imports from ``infra/``, from ``domain/models.py``, or from anything holding a
session or a clock — ``scripts/check_layering.py`` enforces it, and ``decision/``
depends on it.
"""

from __future__ import annotations

import math
import re
import unicodedata
from decimal import Decimal, InvalidOperation
from typing import Final

from titrate.domain.schemas import DosageForm, Incoterm

__all__ = [
    "SALT_SUFFIXES",
    "normalise_dosage_form",
    "normalise_inn",
    "normalise_pack_size",
    "parse_incoterm",
    "parse_strength",
]


# --------------------------------------------------------------------------- INN


# Counter-ions, hydrates and esterified salt forms. These are split off rather
# than discarded: "amoxicillin trihydrate" and "amoxicillin sodium" are the same
# molecule for matching purposes, but the salt changes the mass per tablet and is
# a legitimate thing for a buyer to query, so it is returned, never dropped.
SALT_SUFFIXES: Final[frozenset[str]] = frozenset(
    {
        # acid addition salts
        "hydrochloride",
        "dihydrochloride",
        "hcl",
        "hydrobromide",
        "hydroiodide",
        "sulfate",
        "sulphate",
        "bisulfate",
        "hemisulfate",
        "phosphate",
        "diphosphate",
        "nitrate",
        "maleate",
        "fumarate",
        "tartrate",
        "bitartrate",
        "citrate",
        "succinate",
        "malate",
        "oxalate",
        "acetate",
        "benzoate",
        "salicylate",
        "gluconate",
        "lactate",
        "mesylate",
        "mesilate",
        "besylate",
        "besilate",
        "tosylate",
        "tosilate",
        "camsylate",
        "pamoate",
        "embonate",
        "xinafoate",
        "hyclate",
        # esters commonly written as a trailing salt-like modifier
        "stearate",
        "palmitate",
        "valerate",
        "propionate",
        "dipropionate",
        "furoate",
        "butyrate",
        "caproate",
        "decanoate",
        "enanthate",
        "enantate",
        "undecanoate",
        # counter-cations
        "sodium",
        "disodium",
        "potassium",
        "calcium",
        "magnesium",
        "zinc",
        "lithium",
        "aluminium",
        "aluminum",
        "ammonium",
        "meglumine",
        # anions
        "chloride",
        "bromide",
        "iodide",
        "fluoride",
        "carbonate",
        "bicarbonate",
        "oxide",
        "hydroxide",
        "trisilicate",
        # hydration state
        "anhydrous",
        "monohydrate",
        "dihydrate",
        "trihydrate",
        "hemihydrate",
        "sesquihydrate",
        "pentahydrate",
        "heptahydrate",
        # generic
        "salt",
        "salts",
    }
)

# Spelling variants folded onto one form so that "salbutamol sulphate" and
# "salbutamol sulfate" produce an identical salt component.
_SALT_ALIASES: Final[dict[str, str]] = {
    "hcl": "hydrochloride",
    "sulphate": "sulfate",
    "mesilate": "mesylate",
    "besilate": "besylate",
    "tosilate": "tosylate",
    "aluminum": "aluminium",
    "enantate": "enanthate",
}

# Names where the "salt" is the medicine. Stripping the tail off "ferrous
# sulfate" would leave "ferrous", which is not a drug. The all-tokens-are-salts
# rule below catches "sodium chloride" and "potassium chloride" on its own; these
# are the cases it cannot see.
_INSEPARABLE_NAMES: Final[frozenset[str]] = frozenset(
    {
        "ferrous sulfate",
        "ferrous fumarate",
        "ferrous gluconate",
        "ferric hydroxide",
        "ferrous salt",
        "oral rehydration salts",
    }
)

_PUNCTUATION_RE: Final = re.compile(r"[^0-9a-z\s]+")


def _fold(text: str) -> str:
    """Lowercase, strip accents, and reduce punctuation to whitespace."""
    decomposed = unicodedata.normalize("NFKD", text).lower()
    stripped = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(_PUNCTUATION_RE.sub(" ", stripped).split())


def normalise_inn(text: str | None) -> tuple[str, str | None]:
    """Split product text into ``(base name, salt form or None)``.

    Lowercases, folds accents, reduces punctuation to whitespace and collapses
    runs of space, then peels trailing salt tokens off the end. Combination
    separators (``/``, ``+``, ``-``) become spaces, so "artemether/lumefantrine"
    and "artemether + lumefantrine" normalise alike — the catalogue is seeded
    through this same function, so both sides agree by construction.

    The salt is *returned*, never discarded::

        normalise_inn("Amoxicillin Trihydrate")  -> ("amoxicillin", "trihydrate")
        normalise_inn("Sodium Chloride")         -> ("sodium chloride", None)

    The second case is the reason for the all-tokens-are-salts guard: peeling
    salts off a salt leaves nothing to match on.
    """
    if not text:
        return "", None

    folded = _fold(text)
    if not folded:
        return "", None
    if folded in _INSEPARABLE_NAMES:
        return folded, None

    tokens = folded.split()
    if all(token in SALT_SUFFIXES for token in tokens):
        return folded, None

    salt_tokens: list[str] = []
    while len(tokens) > 1 and tokens[-1] in SALT_SUFFIXES:
        salt_tokens.insert(0, tokens.pop())

    if not salt_tokens:
        return folded, None

    salt = " ".join(_SALT_ALIASES.get(token, token) for token in salt_tokens)
    return " ".join(tokens), salt


# ---------------------------------------------------------------------- strength


_UNIT_CANON: Final[dict[str, str]] = {
    "milligrams": "mg",
    "milligram": "mg",
    "mgs": "mg",
    "mg": "mg",
    "micrograms": "mcg",
    "microgram": "mcg",
    "mcgs": "mcg",
    "mcg": "mcg",
    "ug": "mcg",
    "nanograms": "ng",
    "nanogram": "ng",
    "ng": "ng",
    "grams": "g",
    "gram": "g",
    "gms": "g",
    "gm": "g",
    "g": "g",
    "kilograms": "kg",
    "kilogram": "kg",
    "kg": "kg",
    "millilitres": "ml",
    "millilitre": "ml",
    "milliliters": "ml",
    "milliliter": "ml",
    "mls": "ml",
    "ml": "ml",
    "cc": "ml",
    "litres": "l",
    "litre": "l",
    "liters": "l",
    "liter": "l",
    "ltr": "l",
    "l": "l",
    "i.u.": "IU",
    "i.u": "IU",
    "ius": "IU",
    "iu": "IU",
    "meq": "meq",
    "mmol": "mmol",
    "percent": "%",
    "%": "%",
    "dose": "dose",
    "doses": "dose",
    "actuation": "actuation",
    "actuations": "actuation",
    "puff": "puff",
    "puffs": "puff",
    "spray": "spray",
    "sprays": "spray",
}

# What may legitimately appear after the "/" of a ratio strength: "5 mg/ml",
# "125 mg/5 ml", "100 mcg/dose". Anything else after a slash is packaging
# ("1 g/vial") and is ignored, or a second strength, which is ambiguous.
_DENOMINATOR_UNITS: Final[frozenset[str]] = frozenset(
    {"ml", "l", "kg", "dose", "actuation", "puff", "spray"}
)

# Units that describe a container rather than a potency. A line reading
# "amoxicillin 250mg/5ml suspension, 100ml bottle" has one strength and one
# bottle size; the bottle must not make the line look ambiguous.
_VOLUME_ONLY_UNITS: Final[frozenset[str]] = frozenset({"ml", "l"})

_NUMBER = r"\d+(?:\.\d+)?"


def _alternation(names: frozenset[str] | list[str]) -> str:
    ordered = sorted(names, key=len, reverse=True)
    alpha = [re.escape(name) for name in ordered if name != "%"]
    parts = []
    if alpha:
        parts.append(rf"(?:{'|'.join(alpha)})(?![a-z])")
    if "%" in names:
        parts.append("%")
    return "|".join(parts)


_UNIT_ALT: Final = _alternation(list(_UNIT_CANON))
_DEN_ALT: Final = _alternation(
    [name for name, canon in _UNIT_CANON.items() if canon in _DENOMINATOR_UNITS]
)

_TERM_RE: Final = re.compile(
    rf"(?P<num>{_NUMBER})\s*(?P<unit>{_UNIT_ALT})"
    rf"(?:\s*(?:/|per\b)\s*(?:(?P<den_num>{_NUMBER})\s*)?(?P<den>{_DEN_ALT}))?"
)

# "20/120mg", "125/5ml", "1/2 tablet", "12/2026", "5+5mg": a bare number followed
# by a separator and another number. Every reading of that is a guess.
_COMBINATION_RE: Final = re.compile(rf"\d\s*[/+]\s*{_NUMBER}")
# "1 million IU" is not 1 IU. A multiplier written as a word is not applied
# silently, because applying it wrongly is a 10^6 error in the strength.
_SCALE_WORD_RE: Final = re.compile(r"\b(million|millions|mio|billion|thousand|lakh|crore)\b")
_RANGE_RE: Final = re.compile(rf"\d\s*(?:-|–|—)\s*{_NUMBER}|\b\d+\s+(?:to|or)\s+{_NUMBER}")
_THOUSANDS_RE: Final = re.compile(r"\d{1,3}(?:,\d{3})+")
_COMMA_NUMBER_RE: Final = re.compile(r"\d[\d,]*")


def _strip_thousands(text: str) -> str | None:
    """Remove thousands separators, or return None if a comma is ambiguous.

    "1,000 IU" is a thousands separator. "1,5 g" is a European decimal comma —
    or a typo, or two values. Nothing in the text says which, so nothing is
    returned.
    """
    for match in _COMMA_NUMBER_RE.finditer(text):
        token = match.group()
        if "," in token and not _THOUSANDS_RE.fullmatch(token):
            return None
    return text.replace(",", "")


def _prepare(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text).lower()
    folded = decomposed.replace("μ", "u").replace("µ", "u")
    folded = re.sub(r"international\s+units?", " iu ", folded)
    return " ".join(folded.split())


def parse_strength(text: str | None) -> tuple[Decimal, str] | None:
    """Read a single strength out of free text, or ``None`` if there isn't one.

    Handles "500mg", "500 mg", "0.5g", "5mg/ml", "125 mg / 5 ml", "1,000 IU",
    "10%", and tolerates surrounding noise ("Paracetamol 500mg Tablets, 30s").

    Returns ``None`` — deliberately — when the text carries no unit
    ("Augmentin 625"), when two different strengths are present
    ("500mg/125mg", "amoxicillin 500 mg co-packed with 125 mg"), when a bare
    number precedes a slash ("20/120mg" — the artemether/lumefantrine pattern,
    where neither 20 nor 120 alone is the strength), when a comma is not
    unambiguously a thousands separator, or when the value is a range.

    Ratio strengths keep their denominator verbatim: "250mg/5ml" is
    ``(250, "mg/5ml")``, not ``(50, "mg/ml")``. The arithmetic would be exact but
    the presentation is part of the product identity, and the catalogue is
    normalised by this same function, so the two sides still compare equal.
    """
    if not text:
        return None

    prepared = _prepare(text)
    stripped = _strip_thousands(prepared)
    if stripped is None:
        return None
    if (
        _RANGE_RE.search(stripped)
        or _COMBINATION_RE.search(stripped)
        or _SCALE_WORD_RE.search(stripped)
    ):
        return None

    terms: list[tuple[Decimal, str]] = []
    for match in _TERM_RE.finditer(stripped):
        try:
            value = Decimal(match.group("num"))
        except InvalidOperation:  # pragma: no cover - the regex admits only numerals
            continue
        if value <= 0:
            continue
        unit = _UNIT_CANON[match.group("unit")]
        den = match.group("den")
        if den is not None:
            den_unit = _UNIT_CANON[den]
            den_num = match.group("den_num")
            prefix = ""
            if den_num is not None and Decimal(den_num) != 1:
                prefix = _format_count(Decimal(den_num))
            unit = f"{unit}/{prefix}{den_unit}"
        terms.append((value, unit))

    if not terms:
        return None

    potency = [term for term in terms if term[1] not in _VOLUME_ONLY_UNITS]
    candidates = potency or terms
    distinct = set(candidates)
    if len(distinct) != 1:
        return None
    return candidates[0]


def _format_count(value: Decimal) -> str:
    return str(int(value)) if value == value.to_integral_value() else str(value)


# -------------------------------------------------------------------- dosage form


# Ordered: the first pattern that matches wins, so ordering encodes priority.
# "powder for oral suspension" is a suspension, "suspension for injection" is an
# injection, and "ophthalmic ointment" is an ointment — each of those falls out
# of the order below rather than needing a special case.
_DOSAGE_FORM_RULES: Final[tuple[tuple[str, DosageForm], ...]] = (
    (r"transdermal|\bpatch(es)?\b", DosageForm.PATCH),
    (r"suppositor(y|ies)", DosageForm.SUPPOSITORY),
    (r"inhal|nebulis|nebuliz|\bmdi\b|\bdpi\b|turbohaler|metered\s*dose", DosageForm.INHALER),
    (r"infusion|\biv\s*drip\b", DosageForm.INFUSION),
    (
        r"injection|injectable|\binj\b|ampoule|ampul|\bamps?\b|parenteral|syringe",
        DosageForm.INJECTION,
    ),
    (r"\bcreams?\b", DosageForm.CREAM),
    (r"\bointments?\b|\boint\b", DosageForm.OINTMENT),
    (r"\bgels?\b", DosageForm.GEL),
    (r"\bdrops?\b|ophthalmic|\botic\b", DosageForm.DROPS),
    (r"suspension|\bsusp\b", DosageForm.SUSPENSION),
    (r"\bsyrups?\b|\bsyr\b", DosageForm.SYRUP),
    (r"oral\s*(solution|soln|liquid)|solution\s*,?\s*oral|\belixir\b", DosageForm.ORAL_SOLUTION),
    (r"capsules?|\bcaps?\b|softgels?|soft\s*gelatin", DosageForm.CAPSULE),
    (r"tablets?|\btabs?\b|caplets?", DosageForm.TABLET),
    (r"\bpowders?\b|\bgranules?\b|\bsachets?\b|lyophilis|lyophiliz", DosageForm.POWDER),
)

_COMPILED_DOSAGE_FORM_RULES: Final[tuple[tuple[re.Pattern[str], DosageForm], ...]] = tuple(
    (re.compile(pattern), form) for pattern, form in _DOSAGE_FORM_RULES
)


def normalise_dosage_form(text: str | None) -> DosageForm:
    """Map a supplier's wording onto a dosage-form family.

    "tabs", "Tablet", "TABLETS" and "film-coated tablet" are all
    ``DosageForm.TABLET``; the same holds for the capsule, injection, oral
    solution, suspension, cream and ointment families.

    Returns ``UNKNOWN`` rather than guessing when the text does not identify a
    form. Bare "solution" is the important case: it could be oral, injectable or
    topical, and picking one would silently change the matching key. "vial" is
    likewise ``UNKNOWN`` — vials hold injections, powders and eye drops alike.
    """
    if not text:
        return DosageForm.UNKNOWN
    prepared = _prepare(text)
    if not prepared:
        return DosageForm.UNKNOWN
    for pattern, form in _COMPILED_DOSAGE_FORM_RULES:
        if pattern.search(prepared):
            return form
    return DosageForm.UNKNOWN


# ----------------------------------------------------------------------- incoterm


_INCOTERM_PHRASES: Final[tuple[tuple[str, Incoterm], ...]] = (
    ("delivered at place unloaded", Incoterm.DPU),
    ("delivered at place", Incoterm.DAP),
    ("delivered duty paid", Incoterm.DDP),
    ("delivery duty paid", Incoterm.DDP),
    ("cost insurance and freight", Incoterm.CIF),
    ("cost, insurance and freight", Incoterm.CIF),
    ("cost and freight", Incoterm.CFR),
    ("carriage and insurance paid to", Incoterm.CIP),
    ("carriage and insurance paid", Incoterm.CIP),
    ("carriage paid to", Incoterm.CPT),
    ("free alongside ship", Incoterm.FAS),
    ("free on board", Incoterm.FOB),
    ("free carrier", Incoterm.FCA),
    ("ex works", Incoterm.EXW),
    ("exworks", Incoterm.EXW),
    ("ex-works", Incoterm.EXW),
)

_INCOTERM_ABBREVIATIONS: Final[dict[str, Incoterm]] = {
    "exw": Incoterm.EXW,
    "fca": Incoterm.FCA,
    "fas": Incoterm.FAS,
    "fob": Incoterm.FOB,
    "cfr": Incoterm.CFR,
    "cnf": Incoterm.CFR,
    "cif": Incoterm.CIF,
    "cpt": Incoterm.CPT,
    "cip": Incoterm.CIP,
    "dap": Incoterm.DAP,
    "dpu": Incoterm.DPU,
    "ddp": Incoterm.DDP,
}

# Retired under Incoterms 2020. Their presence means the quote is using an older
# revision; mapping DAT onto DPU would assert who unloads, which is a commercial
# term we are not entitled to invent.
_RETIRED_TERMS: Final[frozenset[str]] = frozenset({"dat", "ddu", "def", "daf", "des", "deq"})

_INCOTERM_CODE_RE: Final = re.compile(
    r"(?<![a-z0-9])("
    + "|".join(sorted(set(_INCOTERM_ABBREVIATIONS) | _RETIRED_TERMS, key=len, reverse=True))
    + r")(?![a-z0-9])"
)
_CFR_SYMBOL_RE: Final = re.compile(r"(?<![a-z0-9])c\s*[&+]\s*f(?![a-z0-9])")
# "F.O.B." and "C.I.F." are as common on a pro-forma as the undotted spelling.
_DOTTED_CODE_RE: Final = re.compile(r"(?<![a-z0-9])([a-z])\.([a-z])\.([a-z])\.?(?![a-z0-9])")


def parse_incoterm(text: str | None) -> Incoterm:
    """Find the delivery term in free text, or ``UNKNOWN``.

    Reads both the three-letter codes ("FOB Mombasa", "CIF - Lagos") and the
    spelled-out phrases ("cost, insurance and freight"), plus the "C&F" and "CNF"
    spellings of CFR that appear constantly in real quotes.

    Word boundaries matter here: "Pacific Pharma Ltd" contains "cif" and must not
    be read as a delivery term. Returns ``UNKNOWN`` when two different terms
    appear ("FOB/CIF"), since a quote naming both has not chosen one, and when a
    retired term appears ("DAT", "DDU").
    """
    if not text:
        return Incoterm.UNKNOWN

    prepared = _DOTTED_CODE_RE.sub(r"\1\2\3", _prepare(text))
    if not prepared:
        return Incoterm.UNKNOWN

    found: set[Incoterm] = set()

    remaining = prepared
    for phrase, term in _INCOTERM_PHRASES:
        if phrase in remaining:
            found.add(term)
            remaining = remaining.replace(phrase, " ")

    for match in _INCOTERM_CODE_RE.finditer(remaining):
        code = match.group(1)
        if code in _RETIRED_TERMS:
            return Incoterm.UNKNOWN
        found.add(_INCOTERM_ABBREVIATIONS[code])

    if _CFR_SYMBOL_RE.search(remaining):
        found.add(Incoterm.CFR)

    if len(found) != 1:
        return Incoterm.UNKNOWN
    return found.pop()


# ---------------------------------------------------------------------- pack size


_NO_VALUE: Final[frozenset[str]] = frozenset(
    {"", "-", "--", "?", "n/a", "na", "nil", "none", "tbd", "tba", "unknown", "various",
     "assorted", "bulk", "as required", "as per requirement"}
)  # fmt: skip

# A number carrying a measurement unit is a strength or a container volume, never
# a count: in "6 x 500mg" the pack is 6, and "100ml bottle" states no pack at all.
_MEASURED_NUMBER_RE: Final = re.compile(
    rf"{_NUMBER}\s*(?:(?:mg|mcg|ug|kg|ml|mls|iu|meq|mmol|litres?|liters?|ltr|g|l)(?![a-z])|%)"
)
_MULTIPLIER_GAP_RE: Final = re.compile(r"\s*x\s*")
_INTEGER_RE: Final = re.compile(r"\d+(?:\.\d+)?")


def normalise_pack_size(text: str | None) -> int | None:
    """Read a pack size (units per pack) out of free text, or ``None``.

    Handles "30s", "30's", "box of 30", "30 x 1", "10 x 10" (a blister grid, so
    100), "1,000 tablets" and "6 x 500mg" (the strength is not a count, so 6).

    Returns ``None`` when the text gives no count ("100ml bottle"), when the
    count is fractional, when it is a range ("30-60", "30 or 60"), and — the
    case that matters most — when two independent counts disagree
    ("carton of 12 bottles of 30 tablets" could mean 12, 30 or 360). Numbers
    joined by an explicit multiplier are multiplied; numbers merely sitting near
    each other are only accepted when every reading agrees, as in
    "pack of 100 tablets (10 x 10)".
    """
    if not text:
        return None

    prepared = _prepare(text).replace("×", "x").replace("*", "x").replace("’", "'")
    if prepared in _NO_VALUE:
        return None

    stripped = _strip_thousands(prepared)
    if stripped is None:
        return None
    if _RANGE_RE.search(stripped):
        return None

    counts_only = _MEASURED_NUMBER_RE.sub(" ", stripped)
    numbers = list(_INTEGER_RE.finditer(counts_only))
    if not numbers:
        return None

    groups: list[list[int]] = []
    for index, match in enumerate(numbers):
        token = match.group()
        if "." in token:
            return None
        value = int(token)
        joined = index > 0 and bool(
            _MULTIPLIER_GAP_RE.fullmatch(counts_only[numbers[index - 1].end() : match.start()])
        )
        if joined:
            groups[-1].append(value)
        else:
            groups.append([value])

    products = {math.prod(group) for group in groups}
    if len(products) != 1:
        return None
    pack_size = products.pop()
    return pack_size if pack_size > 0 else None

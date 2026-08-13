"""Normalisation tables.

Everything downstream of ingestion compares normalised values, so this is the
module where a quiet mistake propagates furthest: a wrong dosage form changes the
matching key, a wrong pack size changes the unit price by an order of magnitude,
and neither shows up as an error anywhere. Hence tables rather than examples, and
hence a deliberate population of ``None``/``UNKNOWN`` rows — for this module, the
refusals are the interesting assertions.

Inputs are real pharmaceutical wording: WHO EML entries, the strings that appear
on African and Indian supplier pro-formas, and the abbreviations quote clerks
actually type.
"""

from __future__ import annotations

from decimal import Decimal

import pytest

from titrate.domain.normalise import (
    normalise_dosage_form,
    normalise_inn,
    normalise_pack_size,
    parse_incoterm,
    parse_strength,
)
from titrate.domain.schemas import DosageForm, Incoterm

# ------------------------------------------------------------------- normalise_inn


INN_CASES: list[tuple[str | None, tuple[str, str | None]]] = [
    # --- plain names, nothing to split
    ("Paracetamol", ("paracetamol", None)),
    ("  PARACETAMOL  ", ("paracetamol", None)),
    ("paracetamol", ("paracetamol", None)),
    ("Ibuprofen", ("ibuprofen", None)),
    ("Artesunate", ("artesunate", None)),
    ("Oxytocin", ("oxytocin", None)),
    ("Insulin Glargine", ("insulin glargine", None)),
    ("Cefuroxime Axetil", ("cefuroxime axetil", None)),  # an ester in the INN, not a salt
    ("Lévofloxacine", ("levofloxacine", None)),  # accents folded
    ("amoxycillin", ("amoxycillin", None)),  # misspelling preserved; fuzzy tier's problem
    # --- salt split off, never discarded
    ("Amoxicillin Trihydrate", ("amoxicillin", "trihydrate")),
    ("amoxicillin sodium", ("amoxicillin", "sodium")),
    ("Ciprofloxacin HCl", ("ciprofloxacin", "hydrochloride")),
    ("ciprofloxacin hydrochloride monohydrate", ("ciprofloxacin", "hydrochloride monohydrate")),
    ("Metformin HCl", ("metformin", "hydrochloride")),
    ("Salbutamol Sulphate", ("salbutamol", "sulfate")),
    ("salbutamol sulfate", ("salbutamol", "sulfate")),
    ("Morphine Sulphate", ("morphine", "sulfate")),
    ("Quinine Sulfate", ("quinine", "sulfate")),
    ("Diclofenac Sodium", ("diclofenac", "sodium")),
    ("Atorvastatin Calcium", ("atorvastatin", "calcium")),
    ("Azithromycin Dihydrate", ("azithromycin", "dihydrate")),
    ("Doxycycline Hyclate", ("doxycycline", "hyclate")),
    ("Amlodipine Besylate", ("amlodipine", "besylate")),
    ("amlodipine besilate", ("amlodipine", "besylate")),
    ("Testosterone Enanthate", ("testosterone", "enanthate")),
    ("Medroxyprogesterone Acetate", ("medroxyprogesterone", "acetate")),
    ("Beclometasone Dipropionate", ("beclometasone", "dipropionate")),
    ("Betamethasone Valerate", ("betamethasone", "valerate")),
    ("Haloperidol Decanoate", ("haloperidol", "decanoate")),
    ("Salmeterol Xinafoate", ("salmeterol", "xinafoate")),
    ("Tenofovir Disoproxil Fumarate", ("tenofovir disoproxil", "fumarate")),
    ("Hydrocortisone Sodium Succinate", ("hydrocortisone", "sodium succinate")),
    ("amoxycillin trihydrate", ("amoxycillin", "trihydrate")),
    # --- the salt IS the medicine; splitting would leave nothing to match on
    ("Sodium Chloride", ("sodium chloride", None)),
    ("Potassium Chloride", ("potassium chloride", None)),
    ("Sodium Bicarbonate", ("sodium bicarbonate", None)),
    ("Calcium Carbonate", ("calcium carbonate", None)),
    ("Magnesium Sulfate", ("magnesium sulfate", None)),
    ("Magnesium Trisilicate", ("magnesium trisilicate", None)),
    ("Zinc Sulfate", ("zinc sulfate", None)),
    ("Ferrous Sulfate", ("ferrous sulfate", None)),
    ("ferrous fumarate", ("ferrous fumarate", None)),
    ("Oral Rehydration Salts", ("oral rehydration salts", None)),
    ("sodium valproate", ("sodium valproate", None)),  # salt written first, drug last
    # --- combinations: separators collapse, order preserved
    ("Amoxicillin/Clavulanic Acid", ("amoxicillin clavulanic acid", None)),
    ("amoxicillin + clavulanate potassium", ("amoxicillin clavulanate", "potassium")),
    ("Artemether/Lumefantrine", ("artemether lumefantrine", None)),
    ("Artemether + Lumefantrine", ("artemether lumefantrine", None)),
    ("Co-trimoxazole", ("co trimoxazole", None)),
    ("sulfamethoxazole/trimethoprim", ("sulfamethoxazole trimethoprim", None)),
    (
        "Rifampicin/Isoniazid/Pyrazinamide/Ethambutol",
        ("rifampicin isoniazid pyrazinamide ethambutol", None),
    ),
    ("Efavirenz/Lamivudine/Tenofovir", ("efavirenz lamivudine tenofovir", None)),
    # --- brand text and noise pass through; this function is not an extractor
    ("AUGMENTIN 625", ("augmentin 625", None)),
    ("Vitamin B12 (Cyanocobalamin)", ("vitamin b12 cyanocobalamin", None)),
    ("Metformin Hydrochloride 500mg", ("metformin hydrochloride 500mg", None)),
    # --- nothing in, nothing out
    ("", ("", None)),
    (None, ("", None)),
    ("   ", ("", None)),
    ("!!!", ("", None)),
    ("---", ("", None)),
]


@pytest.mark.parametrize(("raw", "expected"), INN_CASES, ids=lambda value: str(value))
def test_normalise_inn(raw: str | None, expected: tuple[str, str | None]) -> None:
    assert normalise_inn(raw) == expected


def test_normalise_inn_is_idempotent_on_its_own_output() -> None:
    """The catalogue is seeded through this function and quotes are matched through
    it; a second pass must not move the value, or re-seeding would break matching."""
    for raw, _ in INN_CASES:
        base, _salt = normalise_inn(raw)
        assert normalise_inn(base)[0] == base


# ------------------------------------------------------------------ parse_strength


STRENGTH_CASES: list[tuple[str | None, tuple[Decimal, str] | None]] = [
    # --- the shapes named in the spec
    ("500mg", (Decimal("500"), "mg")),
    ("500 mg", (Decimal("500"), "mg")),
    ("0.5g", (Decimal("0.5"), "g")),
    ("5mg/ml", (Decimal("5"), "mg/ml")),
    ("1,000 IU", (Decimal("1000"), "IU")),
    ("10%", (Decimal("10"), "%")),
    # --- case, spacing and unit spelling
    ("500MG", (Decimal("500"), "mg")),
    ("500Mg", (Decimal("500"), "mg")),
    ("500 milligrams", (Decimal("500"), "mg")),
    ("500mgs", (Decimal("500"), "mg")),
    ("1 g", (Decimal("1"), "g")),
    ("1.5 G", (Decimal("1.5"), "g")),
    ("250 gm", (Decimal("250"), "g")),
    ("100 mcg", (Decimal("100"), "mcg")),
    ("100 micrograms", (Decimal("100"), "mcg")),
    ("100ug", (Decimal("100"), "mcg")),
    ("100µg", (Decimal("100"), "mcg")),
    ("5 ml", (Decimal("5"), "ml")),
    ("10 %", (Decimal("10"), "%")),
    ("0.9%", (Decimal("0.9"), "%")),
    ("2.5mg", (Decimal("2.5"), "mg")),
    ("0.25 mg", (Decimal("0.25"), "mg")),
    # --- international units
    ("1000 IU", (Decimal("1000"), "IU")),
    ("1,000,000 IU", (Decimal("1000000"), "IU")),
    ("5000 i.u.", (Decimal("5000"), "IU")),
    ("100 international units", (Decimal("100"), "IU")),
    ("100 IU/ml", (Decimal("100"), "IU/ml")),
    # --- ratios keep their denominator
    ("125mg/5ml", (Decimal("125"), "mg/5ml")),
    ("amoxicillin 125 mg / 5 ml", (Decimal("125"), "mg/5ml")),
    ("250mg/5ml", (Decimal("250"), "mg/5ml")),
    ("20 mg/ml", (Decimal("20"), "mg/ml")),
    ("40 mg/0.4 ml", (Decimal("40"), "mg/0.4ml")),
    ("100 mcg/dose", (Decimal("100"), "mcg/dose")),
    ("50 mcg/actuation", (Decimal("50"), "mcg/actuation")),
    ("100mcg per dose", (Decimal("100"), "mcg/dose")),
    ("10mg/2ml ampoule", (Decimal("10"), "mg/2ml")),
    # --- noise around the value
    ("Paracetamol 500mg Tablets", (Decimal("500"), "mg")),
    ("paracetamol 500mg tabs, 1000's", (Decimal("500"), "mg")),
    ("Amoxicillin 250mg/5ml suspension, 100ml bottle", (Decimal("250"), "mg/5ml")),
    ("0.9% w/v sodium chloride 500ml", (Decimal("0.9"), "%")),
    ("Ceftriaxone 1 g/vial", (Decimal("1"), "g")),  # /vial is packaging, not a denominator
    ("water for injection 10ml", (Decimal("10"), "ml")),
    ("10 % w/v", (Decimal("10"), "%")),
    # --- refusals: a wrong strength is worse than a missing one
    ("Augmentin 625", None),  # no unit; 625 is a brand shorthand for 500+125
    ("artemether/lumefantrine 20/120mg", None),  # two values, neither is the strength
    ("20/120 mg", None),
    ("80/480", None),
    ("500mg/125mg", None),  # co-formulated, two strengths
    ("Paracetamol 500 mg / Caffeine 65 mg", None),
    ("500 mg + 125 mg", None),
    ("125/5ml", None),  # the numerator's unit was never written
    ("1/2 tablet", None),
    ("exp 12/2026", None),
    ("500-1000mg", None),  # a range
    ("500 to 1000 mg", None),
    ("1,5 g", None),  # decimal comma or thousands separator? unknowable
    ("1 million IU", None),  # a scale word the parser will not silently drop
    ("30 units", None),  # "units" here is a count, not international units
    ("0 mg", None),
    ("mg", None),
    ("tablet", None),
    ("no strength stated", None),
    ("", None),
    (None, None),
    ("   ", None),
]


@pytest.mark.parametrize(("raw", "expected"), STRENGTH_CASES, ids=lambda value: str(value))
def test_parse_strength(raw: str | None, expected: tuple[Decimal, str] | None) -> None:
    assert parse_strength(raw) == expected


def test_parse_strength_returns_decimal_not_float() -> None:
    """AGENT_CONTRACT §8: a strength lands in numeric(14,4) alongside prices."""
    parsed = parse_strength("0.1 mg")
    assert parsed is not None
    value, unit = parsed
    assert isinstance(value, Decimal)
    assert value == Decimal("0.1")
    assert unit == "mg"


# ------------------------------------------------------------- normalise_dosage_form


DOSAGE_FORM_CASES: list[tuple[str | None, DosageForm]] = [
    # --- tablet family
    ("tab", DosageForm.TABLET),
    ("tabs", DosageForm.TABLET),
    ("TAB.", DosageForm.TABLET),
    ("tablet", DosageForm.TABLET),
    ("Tablets", DosageForm.TABLET),
    ("film-coated tablet", DosageForm.TABLET),
    ("film coated tablets", DosageForm.TABLET),
    ("dispersible tablet", DosageForm.TABLET),
    ("chewable tablets", DosageForm.TABLET),
    ("effervescent tablet", DosageForm.TABLET),
    ("scored tablets", DosageForm.TABLET),
    ("sustained release tablets", DosageForm.TABLET),
    ("enteric coated tablets", DosageForm.TABLET),
    ("caplet", DosageForm.TABLET),
    ("caplets", DosageForm.TABLET),
    # --- capsule family
    ("cap", DosageForm.CAPSULE),
    ("caps", DosageForm.CAPSULE),
    ("capsule", DosageForm.CAPSULE),
    ("Capsules", DosageForm.CAPSULE),
    ("hard gelatin capsule", DosageForm.CAPSULE),
    ("soft gelatin capsules", DosageForm.CAPSULE),
    ("softgel", DosageForm.CAPSULE),
    # --- injection family; the presentation wins over the physical state
    ("inj", DosageForm.INJECTION),
    ("injection", DosageForm.INJECTION),
    ("solution for injection", DosageForm.INJECTION),
    ("powder for injection", DosageForm.INJECTION),
    ("suspension for injection", DosageForm.INJECTION),
    ("injectable suspension", DosageForm.INJECTION),
    ("ampoule", DosageForm.INJECTION),
    ("ampoules", DosageForm.INJECTION),
    ("pre-filled syringe", DosageForm.INJECTION),
    ("parenteral solution", DosageForm.INJECTION),
    # --- infusion
    ("infusion", DosageForm.INFUSION),
    ("solution for infusion", DosageForm.INFUSION),
    ("IV infusion", DosageForm.INFUSION),
    ("infusion bag", DosageForm.INFUSION),
    # --- oral liquids
    ("oral solution", DosageForm.ORAL_SOLUTION),
    ("solution, oral", DosageForm.ORAL_SOLUTION),
    ("oral soln", DosageForm.ORAL_SOLUTION),
    ("elixir", DosageForm.ORAL_SOLUTION),
    ("suspension", DosageForm.SUSPENSION),
    ("oral suspension", DosageForm.SUSPENSION),
    ("powder for oral suspension", DosageForm.SUSPENSION),
    ("susp", DosageForm.SUSPENSION),
    ("syrup", DosageForm.SYRUP),
    ("Syrup 100ml", DosageForm.SYRUP),
    ("dry syrup", DosageForm.SYRUP),
    # --- topicals
    ("cream", DosageForm.CREAM),
    ("topical cream", DosageForm.CREAM),
    ("ointment", DosageForm.OINTMENT),
    ("eye ointment", DosageForm.OINTMENT),
    ("ophthalmic ointment", DosageForm.OINTMENT),
    ("gel", DosageForm.GEL),
    ("vaginal gel", DosageForm.GEL),
    # --- drops, route-agnostic by design
    ("eye drops", DosageForm.DROPS),
    ("ear drops", DosageForm.DROPS),
    ("nasal drops", DosageForm.DROPS),
    ("oral drops", DosageForm.DROPS),
    ("ophthalmic solution", DosageForm.DROPS),
    # --- the rest
    ("suppository", DosageForm.SUPPOSITORY),
    ("rectal suppositories", DosageForm.SUPPOSITORY),
    ("transdermal patch", DosageForm.PATCH),
    ("patches", DosageForm.PATCH),
    ("inhaler", DosageForm.INHALER),
    ("metered dose inhaler", DosageForm.INHALER),
    ("MDI", DosageForm.INHALER),
    ("dry powder inhaler", DosageForm.INHALER),
    ("nebuliser solution", DosageForm.INHALER),
    ("powder", DosageForm.POWDER),
    ("powder for reconstitution", DosageForm.POWDER),
    ("granules", DosageForm.POWDER),
    ("sachet", DosageForm.POWDER),
    # --- refusals: text that does not identify a form
    ("solution", DosageForm.UNKNOWN),  # oral? injectable? topical? unknowable
    ("liquid", DosageForm.UNKNOWN),
    ("vial", DosageForm.UNKNOWN),  # vials hold injections, powders and drops alike
    ("bottle", DosageForm.UNKNOWN),
    ("lotion", DosageForm.UNKNOWN),
    ("pessary", DosageForm.UNKNOWN),
    ("kit", DosageForm.UNKNOWN),
    ("Ampicillin", DosageForm.UNKNOWN),  # contains "amp", is not an ampoule
    ("N/A", DosageForm.UNKNOWN),
    ("", DosageForm.UNKNOWN),
    (None, DosageForm.UNKNOWN),
    ("   ", DosageForm.UNKNOWN),
]


@pytest.mark.parametrize(("raw", "expected"), DOSAGE_FORM_CASES, ids=lambda value: str(value))
def test_normalise_dosage_form(raw: str | None, expected: DosageForm) -> None:
    assert normalise_dosage_form(raw) is expected


# -------------------------------------------------------------------- parse_incoterm


INCOTERM_CASES: list[tuple[str | None, Incoterm]] = [
    ("EXW", Incoterm.EXW),
    ("exw", Incoterm.EXW),
    ("EXW Mumbai", Incoterm.EXW),
    ("Ex Works", Incoterm.EXW),
    ("ex-works", Incoterm.EXW),
    ("exworks factory gate", Incoterm.EXW),
    ("FCA", Incoterm.FCA),
    ("FCA Delhi", Incoterm.FCA),
    ("free carrier", Incoterm.FCA),
    ("FAS", Incoterm.FAS),
    ("free alongside ship", Incoterm.FAS),
    ("FOB", Incoterm.FOB),
    ("fob mombasa", Incoterm.FOB),
    ("FOB - Tema Port", Incoterm.FOB),
    ("F.O.B.", Incoterm.FOB),
    ("free on board", Incoterm.FOB),
    ("Terms: FOB", Incoterm.FOB),
    ("CFR", Incoterm.CFR),
    ("C&F", Incoterm.CFR),
    ("C & F Lagos", Incoterm.CFR),
    ("CNF", Incoterm.CFR),
    ("cost and freight", Incoterm.CFR),
    ("CIF", Incoterm.CIF),
    ("CIF Lagos", Incoterm.CIF),
    ("cif  apapa", Incoterm.CIF),
    ("CIF - Dar es Salaam", Incoterm.CIF),
    ("C.I.F.", Incoterm.CIF),
    ("cost, insurance and freight", Incoterm.CIF),
    ("cost insurance and freight", Incoterm.CIF),
    ("CPT", Incoterm.CPT),
    ("carriage paid to", Incoterm.CPT),
    ("carriage paid to Nairobi", Incoterm.CPT),
    ("CIP", Incoterm.CIP),
    ("carriage and insurance paid to Accra", Incoterm.CIP),
    ("DAP", Incoterm.DAP),
    ("delivered at place", Incoterm.DAP),
    ("DAP Kampala warehouse", Incoterm.DAP),
    ("DPU", Incoterm.DPU),
    ("delivered at place unloaded", Incoterm.DPU),
    ("DDP", Incoterm.DDP),
    ("ddp nairobi", Incoterm.DDP),
    ("delivered duty paid", Incoterm.DDP),
    ("delivery duty paid", Incoterm.DDP),
    ("Incoterms 2020: DDP", Incoterm.DDP),
    ("DDP DDP", Incoterm.DDP),  # repeated, still unambiguous
    # --- refusals
    ("FOB/CIF", Incoterm.UNKNOWN),  # naming two terms is naming none
    ("EXW or FOB", Incoterm.UNKNOWN),
    ("either FOB or CIF", Incoterm.UNKNOWN),
    ("DAT", Incoterm.UNKNOWN),  # retired in Incoterms 2020; DPU is not a safe guess
    ("DDU", Incoterm.UNKNOWN),
    ("delivered at terminal", Incoterm.UNKNOWN),
    ("Pacific Pharma Ltd", Incoterm.UNKNOWN),  # contains "cif"
    ("specific packaging required", Incoterm.UNKNOWN),  # contains "cif"
    ("recipient country clearance", Incoterm.UNKNOWN),  # contains "cip"
    ("ex-factory", Incoterm.UNKNOWN),  # not an Incoterm
    ("prices are net", Incoterm.UNKNOWN),
    ("terms: TBD", Incoterm.UNKNOWN),
    ("freight prepaid", Incoterm.UNKNOWN),
    ("", Incoterm.UNKNOWN),
    (None, Incoterm.UNKNOWN),
    ("   ", Incoterm.UNKNOWN),
]


@pytest.mark.parametrize(("raw", "expected"), INCOTERM_CASES, ids=lambda value: str(value))
def test_parse_incoterm(raw: str | None, expected: Incoterm) -> None:
    assert parse_incoterm(raw) is expected


# ---------------------------------------------------------------- normalise_pack_size


PACK_SIZE_CASES: list[tuple[str | None, int | None]] = [
    # --- the shapes named in the spec
    ("30s", 30),
    ("box of 30", 30),
    ("30 x 1", 30),
    # --- counted suffixes
    ("30's", 30),
    ("100's", 100),
    ("24s", 24),
    ("28's", 28),
    ("1000s", 1000),
    # --- containers
    ("pack of 100", 100),
    ("bottle of 60", 60),
    ("blister of 10", 10),
    ("strip of 10", 10),
    ("tin of 1000", 1000),
    ("jar of 500", 500),
    ("box of 10 sachets", 10),
    ("10 vials", 10),
    ("5 ampoules", 5),
    ("500 tabs", 500),
    ("30 tablets", 30),
    ("30 capsules per box", 30),
    ("pack size: 30", 30),
    ("30", 30),
    ("1,000 tablets", 1000),
    ("10,000 tablets", 10000),
    # --- explicit multipliers multiply
    ("1x30", 30),
    ("10 x 10", 100),
    ("10 X 10", 100),
    ("10x10 blister", 100),
    ("3 x 10 x 2", 60),
    ("2 x 14", 28),
    ("1 x 1", 1),
    ("10x10x10", 1000),
    ("pack of 100 tablets (10 x 10)", 100),  # both readings agree
    ("10 x 10 tablets (100)", 100),
    # --- a measured number is a strength or a volume, never a count
    ("6 x 500mg", 6),
    ("20 x 500mg", 20),
    ("500mg x 30", 30),
    ("12 x 1ml ampoules", 12),
    ("10 x 1ml", 10),
    ("1 x 100ml", 1),
    # --- refusals
    ("100ml bottle", None),  # a volume states no count
    ("30 ml", None),
    ("1 litre", None),
    ("500mg", None),
    ("carton of 12 bottles of 30 tablets", None),  # 12? 30? 360?
    ("3 strips of 10 tablets", None),
    ("30 tablets, 10 boxes", None),
    ("30-60", None),
    ("30 to 60", None),
    ("30 or 60", None),
    ("1,5", None),  # decimal comma or thousands separator? unknowable
    ("1.5", None),  # a pack is not fractional
    ("0", None),
    ("box of thirty", None),  # spelled out, not parsed
    ("pack", None),
    ("as required", None),
    ("bulk", None),
    ("various", None),
    ("n/a", None),
    ("N/A", None),
    ("unknown", None),
    ("-", None),
    ("?", None),
    ("", None),
    (None, None),
    ("   ", None),
]


@pytest.mark.parametrize(("raw", "expected"), PACK_SIZE_CASES, ids=lambda value: str(value))
def test_normalise_pack_size(raw: str | None, expected: int | None) -> None:
    assert normalise_pack_size(raw) == expected


def test_normalise_pack_size_returns_int_not_bool_or_float() -> None:
    result = normalise_pack_size("10 x 10")
    assert isinstance(result, int)
    assert not isinstance(result, bool)


# --------------------------------------------------------------------- table health


@pytest.mark.parametrize(
    ("name", "cases"),
    [
        ("normalise_inn", INN_CASES),
        ("parse_strength", STRENGTH_CASES),
        ("normalise_dosage_form", DOSAGE_FORM_CASES),
        ("parse_incoterm", INCOTERM_CASES),
        ("normalise_pack_size", PACK_SIZE_CASES),
    ],
)
def test_every_function_has_a_substantial_table(name: str, cases: list[object]) -> None:
    """The plan sets the floor at 40 rows per function. Thin tables here would let a
    regression through into matching, pricing and the risk rules unnoticed."""
    assert len(cases) >= 40, name


@pytest.mark.parametrize(
    ("name", "refusals"),
    [
        ("parse_strength", [case for case in STRENGTH_CASES if case[1] is None]),
        (
            "normalise_dosage_form",
            [case for case in DOSAGE_FORM_CASES if case[1] is DosageForm.UNKNOWN],
        ),
        ("parse_incoterm", [case for case in INCOTERM_CASES if case[1] is Incoterm.UNKNOWN]),
        ("normalise_pack_size", [case for case in PACK_SIZE_CASES if case[1] is None]),
    ],
)
def test_refusal_cases_are_well_represented(name: str, refusals: list[object]) -> None:
    """Absence is a first-class signal, so the refusal path is not an afterthought."""
    assert len(refusals) >= 10, name


def test_functions_never_raise_on_hostile_input() -> None:
    """Extraction hands these functions whatever the model emitted. A normaliser that
    raises would take down the pipeline over a stray glyph."""
    hostile = [
        "",
        "   ",
        "\n\t",
        "()[]{}",
        "///",
        "0" * 200,
        "mg/ml/mg",
        "500mg" * 50,
        "µg",
        "–—",
        "😀 500mg",
        "NULL",
        "-1",
        "1e9",
        "1/0",
    ]
    for raw in hostile:
        normalise_inn(raw)
        parse_strength(raw)
        normalise_dosage_form(raw)
        parse_incoterm(raw)
        normalise_pack_size(raw)

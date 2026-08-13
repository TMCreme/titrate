"""Load ``data/who_eml.csv`` into ``catalogue_product``.

The catalogue is the reference set the whole matching cascade (spec §7.2) is
measured against, so two properties matter more than anything else here.

**Both sides are normalised by the same functions.** ``inn_normalised``,
``dosage_form`` and the strength pair are produced by
:mod:`titrate.domain.normalise` — the same module the extractor's output goes
through. A quote line and the catalogue row it should match are only comparable
because they were transformed identically; a second normaliser written here,
however similar, would drift and the drift would look like a matching bug.

**Synonyms are generated, not invented at test time.** Every product gets two to
five: real brand names where they are known, real orthographic variants
(``sulfate``/``sulphate``, ``cefalexin``/``cephalexin``, BAN/USAN pairs such as
``paracetamol``/``acetaminophen``), and at least one plausible misspelling.
The fuzzy tier needs something real to reach for; if its corpus were invented by
the test that measures it, the measurement would be meaningless.

The loader is idempotent: it inserts products whose key is absent and touches
nothing else, so re-running changes neither the row count nor any ``created_at``.
"""

from __future__ import annotations

import csv
import hashlib
import os
import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from difflib import SequenceMatcher
from pathlib import Path
from typing import Final

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.normalise import normalise_dosage_form, normalise_inn, parse_strength

__all__ = [
    "DEFAULT_CSV_PATH",
    "CatalogueRow",
    "SeedResult",
    "build_synonyms",
    "load_rows",
    "misspell",
    "product_key",
    "render_strength",
    "seed_catalogue",
]

# src/titrate/domain/seed/catalogue.py -> repository root is four levels up.
DEFAULT_CSV_PATH: Final[Path] = Path(__file__).resolve().parents[4] / "data" / "who_eml.csv"

# Set when the data file is somewhere else (an image that copies it elsewhere, a
# reduced catalogue for a smoke test). Absent, the committed file is used.
CSV_PATH_ENV_VAR: Final = "TITRATE_EML_CSV"

MIN_SYNONYMS: Final = 2
MAX_SYNONYMS: Final = 5
# A "misspelling" a fuzzy matcher could never recover from is not a misspelling,
# it is a different word. Generated candidates below this similarity to the INN
# are rejected and another mutation is tried.
MIN_MISSPELLING_SIMILARITY: Final = 0.80


class SeedError(RuntimeError):
    """Raised when the catalogue cannot be seeded from the data file."""


@dataclass(frozen=True)
class CatalogueRow:
    """One normalised CSV row, ready to become a ``catalogue_product``."""

    inn: str
    inn_normalised: str
    strength_value: Decimal | None
    strength_unit: str | None
    dosage_form: str | None
    route: str | None
    atc_code: str | None
    synonyms: tuple[str, ...]


@dataclass(frozen=True)
class SeedResult:
    """What a seeding pass did. ``inserted == 0`` on every run after the first."""

    inserted: int
    skipped: int

    @property
    def total(self) -> int:
        return self.inserted + self.skipped


# --------------------------------------------------------------------- synonyms


# Brand names that are genuinely current for the INN, keyed by the *base* name
# ``normalise_inn`` produces (so "morphine sulfate" is found under "morphine").
# Deliberately partial: a made-up brand name would be worse than none, because
# the fuzzy tier would be scored against a word no supplier has ever written.
_BRAND_NAMES: Final[dict[str, tuple[str, ...]]] = {
    "abacavir": ("Ziagen",),
    "aciclovir": ("Zovirax",),
    "albendazole": ("Zentel",),
    "alendronic acid": ("Fosamax",),
    "allopurinol": ("Zyloric", "Zyloprim"),
    "alteplase": ("Actilyse",),
    "amiodarone": ("Cordarone",),
    "amitriptyline": ("Elavil",),
    "amlodipine": ("Norvasc", "Amlostin"),
    "amoxicillin": ("Amoxil",),
    "amoxicillin clavulanic acid": ("Augmentin", "Co-amoxiclav"),
    "amphotericin b": ("Fungizone", "AmBisome"),
    "anastrozole": ("Arimidex",),
    "artemether lumefantrine": ("Coartem", "Riamet"),
    "atazanavir": ("Reyataz",),
    "atenolol": ("Tenormin",),
    "atorvastatin": ("Lipitor",),
    "azathioprine": ("Imuran",),
    "azithromycin": ("Zithromax",),
    "beclometasone": ("Becotide", "Qvar"),
    "bedaquiline": ("Sirturo",),
    "bevacizumab": ("Avastin",),
    "biperiden": ("Akineton",),
    "bisoprolol": ("Concor",),
    "budesonide": ("Pulmicort",),
    "buprenorphine": ("Subutex",),
    "carbamazepine": ("Tegretol",),
    "cefalexin": ("Keflex",),
    "cefixime": ("Suprax",),
    "ceftriaxone": ("Rocephin",),
    "cefuroxime axetil": ("Zinnat",),
    "cetirizine": ("Zyrtec",),
    "chlorphenamine": ("Piriton",),
    "chlorpromazine": ("Largactil",),
    "ciclosporin": ("Neoral", "Sandimmun"),
    "ciprofloxacin": ("Cipro", "Ciproxin"),
    "clarithromycin": ("Klacid",),
    "clopidogrel": ("Plavix",),
    "clotrimazole": ("Canesten",),
    "clozapine": ("Clozaril",),
    "darunavir": ("Prezista",),
    "diazepam": ("Valium",),
    "diclofenac": ("Voltaren", "Voltarol"),
    "digoxin": ("Lanoxin",),
    "dolutegravir": ("Tivicay",),
    "doxycycline": ("Vibramycin",),
    "efavirenz": ("Stocrin", "Sustiva"),
    "enalapril": ("Renitec",),
    "enoxaparin": ("Clexane", "Lovenox"),
    "entecavir": ("Baraclude",),
    "epoetin alfa": ("Eprex",),
    "filgrastim": ("Neupogen",),
    "fluconazole": ("Diflucan",),
    "fluoxetine": ("Prozac",),
    "furosemide": ("Lasix",),
    "gliclazide": ("Diamicron",),
    "glibenclamide": ("Daonil",),
    "griseofulvin": ("Grisovin",),
    "haloperidol": ("Haldol",),
    "hydroxychloroquine": ("Plaquenil",),
    "ibuprofen": ("Brufen", "Nurofen"),
    "imatinib": ("Glivec", "Gleevec"),
    "insulin glargine": ("Lantus",),
    "ipratropium": ("Atrovent",),
    "itraconazole": ("Sporanox",),
    "ivermectin": ("Mectizan", "Stromectol"),
    "ketamine": ("Ketalar",),
    "lamivudine": ("Epivir",),
    "lamotrigine": ("Lamictal",),
    "latanoprost": ("Xalatan",),
    "levetiracetam": ("Keppra",),
    "levofloxacin": ("Tavanic",),
    "levonorgestrel": ("Postinor",),
    "levothyroxine": ("Eltroxin", "Euthyrox"),
    "lisinopril": ("Zestril",),
    "loperamide": ("Imodium",),
    "lopinavir ritonavir": ("Kaletra", "Aluvia"),
    "loratadine": ("Clarityn", "Claritin"),
    "lorazepam": ("Ativan",),
    "losartan": ("Cozaar",),
    "mebendazole": ("Vermox",),
    "mefloquine": ("Lariam",),
    "meropenem": ("Meronem",),
    "mesalazine": ("Pentasa", "Asacol"),
    "metformin": ("Glucophage",),
    "methotrexate": ("Trexall",),
    "metoclopramide": ("Maxolon", "Plasil"),
    "metronidazole": ("Flagyl",),
    "midazolam": ("Dormicum",),
    "mifepristone": ("Mifeprex",),
    "misoprostol": ("Cytotec",),
    "moxifloxacin": ("Avelox",),
    "naloxone": ("Narcan",),
    "naltrexone": ("Revia",),
    "nevirapine": ("Viramune",),
    "nifedipine": ("Adalat",),
    "nitrofurantoin": ("Macrobid", "Furadantin"),
    "nystatin": ("Mycostatin",),
    "olanzapine": ("Zyprexa",),
    "omeprazole": ("Losec", "Prilosec"),
    "ondansetron": ("Zofran",),
    "oseltamivir": ("Tamiflu",),
    "oxytocin": ("Syntocinon",),
    "paclitaxel": ("Taxol",),
    "pantoprazole": ("Controloc", "Protonix"),
    "paracetamol": ("Panadol", "Calpol"),
    "permethrin": ("Lyclear",),
    "phenytoin": ("Epanutin", "Dilantin"),
    "praziquantel": ("Biltricide",),
    "propofol": ("Diprivan",),
    "propranolol": ("Inderal",),
    "raltegravir": ("Isentress",),
    "ranitidine": ("Zantac",),
    "ribavirin": ("Rebetol",),
    "rifampicin": ("Rifadin", "Rimactane"),
    "risperidone": ("Risperdal",),
    "ritonavir": ("Norvir",),
    "rituximab": ("MabThera", "Rituxan"),
    "salbutamol": ("Ventolin",),
    "senna": ("Senokot",),
    "simvastatin": ("Zocor",),
    "sofosbuvir": ("Sovaldi",),
    "spironolactone": ("Aldactone",),
    "sumatriptan": ("Imigran", "Imitrex"),
    "tamoxifen": ("Nolvadex",),
    "tenofovir disoproxil": ("Viread",),
    "terbinafine": ("Lamisil",),
    "timolol": ("Timoptol",),
    "tiotropium": ("Spiriva",),
    "tramadol": ("Tramal", "Ultram"),
    "tranexamic acid": ("Cyklokapron",),
    "trastuzumab": ("Herceptin",),
    "valproic acid": ("Depakine", "Epilim"),
    "vancomycin": ("Vancocin",),
    "voriconazole": ("Vfend",),
    "warfarin": ("Coumadin", "Marevan"),
    "zidovudine": ("Retrovir",),
}

# Names that really are used interchangeably in trade documents, keyed by base
# name. Most are BAN/USAN pairs, which is exactly the case a fuzzy matcher cannot
# solve on string distance alone: "paracetamol" and "acetaminophen" share almost
# no characters, so the synonym list is the only thing that connects them.
_NAME_ALIASES: Final[dict[str, tuple[str, ...]]] = {
    "acetylsalicylic acid": ("aspirin",),
    "aciclovir": ("acyclovir",),
    "amoxicillin": ("amoxycillin",),
    "amoxicillin clavulanic acid": ("co-amoxiclav",),
    "ascorbic acid": ("vitamin C",),
    "beclometasone": ("beclomethasone",),
    "benzathine benzylpenicillin": ("penicillin G benzathine",),
    "benzylpenicillin": ("penicillin G",),
    "calcium folinate": ("leucovorin", "folinic acid"),
    "cefalexin": ("cephalexin",),
    "chlorphenamine": ("chlorpheniramine",),
    "ciclosporin": ("cyclosporine", "cyclosporin"),
    "colecalciferol": ("cholecalciferol", "vitamin D3"),
    "epinephrine": ("adrenaline",),
    "ergocalciferol": ("calciferol", "vitamin D2"),
    "ferrous sulfate": ("ferrous sulphate", "iron sulphate"),
    "ferrous fumarate": ("iron fumarate",),
    "furosemide": ("frusemide",),
    "glibenclamide": ("glyburide",),
    "glyceryl trinitrate": ("nitroglycerin", "GTN"),
    "hydroxycarbamide": ("hydroxyurea",),
    "hyoscine butylbromide": ("scopolamine butylbromide",),
    "insulin human soluble": ("regular human insulin", "soluble insulin"),
    "insulin isophane": ("NPH insulin",),
    "levothyroxine": ("L-thyroxine", "thyroxine"),
    "lidocaine": ("lignocaine",),
    "mesalazine": ("mesalamine",),
    "methylthioninium": ("methylene blue", "methylthioninium chloride"),
    "nicotinamide": ("niacinamide", "vitamin B3"),
    "oral rehydration salts": ("ORS",),
    "paracetamol": ("acetaminophen",),
    "phytomenadione": ("phytonadione", "vitamin K1"),
    "pyridoxine": ("vitamin B6",),
    "retinol": ("vitamin A palmitate", "retinyl palmitate"),
    "riboflavin": ("vitamin B2",),
    "rifampicin": ("rifampin",),
    "salbutamol": ("albuterol",),
    "sulfamethoxazole trimethoprim": ("co-trimoxazole",),
    "thiamine": ("vitamin B1",),
    "water for injection": ("sterile water for injection", "WFI"),
}

# Orthographic variants that hold across the whole nomenclature rather than for
# one molecule: British/American ``ph``/``f`` and ``oe``/``e``. Applied to the
# full INN, so "ferrous sulfate" also yields "ferrous sulphate".
_SPELLING_RULES: Final[tuple[tuple[re.Pattern[str], str], ...]] = (
    (re.compile(r"sulf"), "sulph"),
    (re.compile(r"\bcef"), "ceph"),
    (re.compile(r"estr"), "oestr"),
)


def _fold_name(text: str) -> str:
    return " ".join(text.lower().split())


def _digest(text: str) -> int:
    """A stable integer for ``text``.

    ``hash()`` is deliberately not used: it is salted per process, so synonyms
    generated by two runs of the seeder would differ and the loader would stop
    being reproducible.
    """
    return int.from_bytes(hashlib.blake2b(text.encode(), digest_size=8).digest(), "big")


def _alpha_positions(text: str) -> list[int]:
    return [index for index, char in enumerate(text) if char.isalpha()]


def _transpose(text: str, digest: int, positions: list[int]) -> str | None:
    adjacent = [i for i in positions if i + 1 < len(text) and text[i + 1].isalpha()]
    if not adjacent:
        return None
    index = adjacent[digest % len(adjacent)]
    return text[:index] + text[index + 1] + text[index] + text[index + 2 :]


def _double_letter(text: str, digest: int, positions: list[int]) -> str | None:
    if not positions:
        return None
    index = positions[digest % len(positions)]
    return text[: index + 1] + text[index] + text[index + 1 :]


def _drop_letter(text: str, digest: int, positions: list[int]) -> str | None:
    if len(positions) < 6:
        return None
    index = positions[digest % len(positions)]
    return text[:index] + text[index + 1 :]


_VOWEL_CONFUSIONS: Final[dict[str, str]] = {
    "a": "e",
    "e": "a",
    "i": "y",
    "o": "u",
    "u": "o",
    "y": "i",
}


def _swap_vowel(text: str, digest: int, positions: list[int]) -> str | None:
    vowels = [i for i in positions if text[i] in _VOWEL_CONFUSIONS]
    if not vowels:
        return None
    index = vowels[digest % len(vowels)]
    return text[:index] + _VOWEL_CONFUSIONS[text[index]] + text[index + 1 :]


_MUTATIONS: Final = (_transpose, _swap_vowel, _double_letter, _drop_letter)


def misspell(name: str, *, variant: int = 0) -> str | None:
    """A plausible misspelling of ``name``, or ``None`` if none is defensible.

    Deterministic in ``name`` and ``variant``: the same INN always produces the
    same misspelling, so re-seeding is a no-op and the fuzzy tier's corpus is
    fixed rather than resampled.

    The four mutations — transposition, vowel confusion, doubled letter, dropped
    letter — are the ones that actually appear on supplier documents. Candidates
    below :data:`MIN_MISSPELLING_SIMILARITY` are rejected and the next mutation
    is tried, because a string a matcher could not recover from teaches the fuzzy
    tier nothing.
    """
    folded = _fold_name(name)
    positions = _alpha_positions(folded)
    if len(positions) < 4:
        return None
    digest = _digest(f"{variant}:{folded}")
    for offset in range(len(_MUTATIONS)):
        mutate = _MUTATIONS[(digest + offset) % len(_MUTATIONS)]
        candidate = mutate(folded, digest // len(_MUTATIONS), positions)
        if candidate is None or candidate == folded:
            continue
        if SequenceMatcher(None, folded, candidate).ratio() >= MIN_MISSPELLING_SIMILARITY:
            return candidate
    return None


def _spelling_variants(inn: str) -> list[str]:
    folded = _fold_name(inn)
    variants: list[str] = []
    for pattern, replacement in _SPELLING_RULES:
        candidate = pattern.sub(replacement, folded)
        if candidate != folded and candidate not in variants:
            variants.append(candidate)
    return variants


def build_synonyms(inn: str, *, base: str) -> tuple[str, ...]:
    """Two to five synonyms for ``inn``, at least one of them a misspelling.

    Order is brand names, then real orthographic and BAN/USAN variants, then the
    misspelling — but the misspelling is reserved a slot before truncation, so a
    product with four known brand names still gets one.
    """
    known: list[str] = []
    candidates = (
        *_BRAND_NAMES.get(base, ()),
        *_NAME_ALIASES.get(base, ()),
        *_spelling_variants(inn),
    )
    for candidate in candidates:
        if _fold_name(candidate) == _fold_name(inn):
            continue
        if any(_fold_name(candidate) == _fold_name(existing) for existing in known):
            continue
        known.append(candidate)

    misspellings: list[str] = []
    variant = 0
    while len(misspellings) + len(known) < MIN_SYNONYMS or (
        not misspellings and variant < len(_MUTATIONS)
    ):
        mutation = misspell(inn, variant=variant)
        variant += 1
        if mutation is not None and not any(
            _fold_name(mutation) == _fold_name(existing) for existing in (*known, *misspellings)
        ):
            misspellings.append(mutation)
        if variant >= len(_MUTATIONS) + MAX_SYNONYMS:
            break

    keep = max(0, MAX_SYNONYMS - len(misspellings))
    return tuple([*known[:keep], *misspellings])


# ------------------------------------------------------------------- CSV loading


def _decimal_or_none(raw: str) -> Decimal | None:
    text = raw.strip()
    if not text:
        return None
    try:
        return Decimal(text)
    except InvalidOperation as exc:  # pragma: no cover - guarded by the CSV test
        raise SeedError(f"unreadable strength value {raw!r} in the EML data file") from exc


def _strength(value: Decimal | None, unit: str) -> tuple[Decimal | None, str | None]:
    """Canonicalise a strength through ``parse_strength``, falling back to the CSV.

    Running the data file through the same parser the extractor uses is what
    makes "250 mg/5 ml" on a quote and ``250``/``mg/5ml`` in the catalogue the
    same key. When the parser declines — combination products, unitless entries —
    the CSV values are stored verbatim rather than guessed at.
    """
    stripped = unit.strip()
    if value is None:
        return None, stripped or None
    parsed = parse_strength(f"{value} {stripped}") if stripped else None
    if parsed is not None:
        return parsed
    return value, stripped or None


def load_rows(csv_path: Path | None = None) -> list[CatalogueRow]:
    """Read and normalise the EML data file. No database involved."""
    path = csv_path or Path(os.environ.get(CSV_PATH_ENV_VAR) or DEFAULT_CSV_PATH)
    if not path.is_file():
        raise SeedError(f"EML data file not found at {path}; set {CSV_PATH_ENV_VAR} to point at it")

    rows: list[CatalogueRow] = []
    with path.open(newline="", encoding="utf-8") as handle:
        for line_no, record in enumerate(csv.DictReader(handle), start=2):
            inn = (record.get("inn") or "").strip()
            if not inn:
                raise SeedError(f"{path}:{line_no}: row has no INN")
            base, _salt = normalise_inn(inn)
            strength_value, strength_unit = _strength(
                _decimal_or_none(record.get("strength_value") or ""),
                record.get("strength_unit") or "",
            )
            raw_form = (record.get("dosage_form") or "").strip()
            form = normalise_dosage_form(raw_form)
            rows.append(
                CatalogueRow(
                    inn=inn,
                    inn_normalised=base,
                    strength_value=strength_value,
                    strength_unit=strength_unit,
                    # UNKNOWN is stored as NULL: "we could not classify this
                    # presentation" and "this product has no dosage form" are the
                    # same fact for a matching key, and NULL is the one the
                    # cascade already knows how to skip.
                    dosage_form=form.value if form.value != "unknown" else None,
                    route=(record.get("route") or "").strip() or None,
                    atc_code=(record.get("atc_code") or "").strip().upper() or None,
                    synonyms=build_synonyms(inn, base=base),
                )
            )
    if not rows:
        raise SeedError(f"{path} contains no catalogue rows")
    return rows


def product_key(
    inn_normalised: str,
    strength_value: Decimal | None,
    strength_unit: str | None,
    dosage_form: str | None,
) -> tuple[str, str | None, str | None, str | None]:
    """The identity of a catalogue product, as spec §3.1 defines the matching key.

    ``strength_value`` is rendered to a normalised string rather than compared as
    a ``Decimal`` because PostgreSQL returns ``numeric`` with the scale it was
    stored at: ``Decimal("500")`` and ``Decimal("500.0")`` are equal numerically
    but hash differently, and this key goes into a dict.
    """
    return (inn_normalised, render_strength(strength_value), strength_unit, dosage_form)


def render_strength(value: Decimal | None) -> str | None:
    """Canonical text for a strength: ``500``, ``0.5``, ``250``.

    ``str(Decimal("500").normalize())`` is ``"5E+2"``. Fixed-point formatting is
    used instead because this string is part of a stable identity — it keys the
    price-history random stream — and an exponent form would be both unreadable
    and a hostage to how the value happened to be written in the CSV.
    """
    return None if value is None else format(value.normalize(), "f")


def seed_catalogue(session: Session, *, csv_path: Path | None = None) -> SeedResult:
    """Insert every EML row that is not already present. Idempotent.

    Existing rows are left untouched — not refreshed — so a second pass writes
    nothing at all. Synonym generation is deterministic, so a refresh would
    produce byte-identical values anyway; not writing them is what makes
    "re-running changes nothing" checkable against ``created_at``.
    """
    rows = load_rows(csv_path)

    existing = {
        product_key(inn_normalised, strength_value, strength_unit, dosage_form)
        for inn_normalised, strength_value, strength_unit, dosage_form in session.execute(
            select(
                CatalogueProduct.inn_normalised,
                CatalogueProduct.strength_value,
                CatalogueProduct.strength_unit,
                CatalogueProduct.dosage_form,
            )
        ).all()
    }

    inserted = 0
    for row in rows:
        key = product_key(
            row.inn_normalised, row.strength_value, row.strength_unit, row.dosage_form
        )
        if key in existing:
            continue
        existing.add(key)
        session.add(
            CatalogueProduct(
                inn=row.inn,
                inn_normalised=row.inn_normalised,
                strength_value=row.strength_value,
                strength_unit=row.strength_unit,
                dosage_form=row.dosage_form,
                route=row.route,
                atc_code=row.atc_code,
                synonyms=list(row.synonyms),
            )
        )
        inserted += 1

    session.flush()
    return SeedResult(inserted=inserted, skipped=len(rows) - inserted)

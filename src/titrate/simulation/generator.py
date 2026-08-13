"""The synthetic quote corpus and its ground truth (spec §5.4, plan.md Prompt 11).

This is the substrate every measurement in the project stands on, so two
properties matter more than realism.

**Ground truth is written first.** A seeded RNG fixes the whole record — supplier,
layout, line items, planted anomalies, split — and only then is a document
rendered from it (:mod:`titrate.simulation.rendering`). The alternative, asking a
model to invent a quote and then say what it invented, produces labels that are
themselves a model output; measuring an extractor against those measures nothing.
A field the record does not carry is a field the document does not state, which
is what makes ``outstanding_fields`` a checkable quantity rather than a guess.

**The manifest and the 90/30 holdout split are keyed to ground truth, not to
prose.** Quote ids, anomaly assignments and split membership are all derived from
the seeded record before any renderer is consulted. So a later pass that
re-renders the same 120 records as LLM-written supplier prose changes the bytes
on disk and nothing else: the holdout is still the same 30 quotes, the committed
checksum still matches, and accuracy measured before and after is measured
against the same labels. That is why the corpus can be built for free now and
made prettier later without invalidating anything.

**The holdout is frozen from this point.** ``fixtures/quotes/holdout.sha256``
records a digest of the holdout id list; ``tests/simulation/test_generator.py``
pins the same literal. Any change to the seed, the corpus size, the split order
or the catalogue moves the digest and fails the build, which is the only way a
"never inspected during tuning" test set stays honest across waves.

Anomalies are **planted, never incidental**. Suppliers, prices, shelf lives and
lead times for unplanted quotes are drawn from clean ranges on purpose: if an
unapproved supplier were assigned at random it would appear in a quarter of the
corpus, and "recall of ``SUPPLIER_NOT_APPROVED``" would stop being a number about
the rule and become a number about the sampler.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import math
import random
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import ROUND_HALF_UP, Decimal
from enum import StrEnum
from pathlib import Path
from typing import Any, Final, Literal
from uuid import NAMESPACE_URL, UUID, uuid5

from titrate.domain.enums import SourceType
from titrate.domain.schemas import Incoterm
from titrate.domain.seed.catalogue import CatalogueRow, load_rows, misspell, render_strength
from titrate.domain.seed.price_history import (
    DEFAULT_OBSERVATIONS,
    DEFAULT_SEED,
    generate_observations,
)
from titrate.domain.seed.suppliers import SUPPLIER_SPECS, SupplierSpec
from titrate.simulation.rendering import (
    Layout,
    QuoteRenderer,
    TemplateRenderer,
    price_scale,
    to_email_bytes,
    to_pdf_bytes,
)

__all__ = [
    "ANOMALY_PLAN",
    "CORPUS_ANCHOR",
    "CORPUS_ROOT",
    "CORPUS_SIZE",
    "HOLDOUT_CHECKSUM_FILENAME",
    "HOLDOUT_SIZE",
    "MANIFEST_FILENAME",
    "MASTER_SEED",
    "OFF_CATALOGUE_PRODUCTS",
    "REQUIRED_LINE_FIELDS",
    "AnomalyKind",
    "CorpusEntry",
    "GroundTruthLine",
    "GroundTruthQuote",
    "PlantedAnomaly",
    "Split",
    "build_corpus",
    "catalogue_identity",
    "holdout_checksum",
    "manifest_document",
    "plan_corpus",
    "write_corpus",
]

# src/titrate/simulation/generator.py -> repository root is three levels up.
REPO_ROOT: Final[Path] = Path(__file__).resolve().parents[3]
CORPUS_ROOT: Final[Path] = REPO_ROOT / "fixtures" / "quotes"
MANIFEST_FILENAME: Final = "manifest.json"
HOLDOUT_CHECKSUM_FILENAME: Final = "holdout.sha256"

MASTER_SEED: Final = 20260311
# The price seeder's own seed, re-exported under a name that says which of the
# two it is. They are independent on purpose: MASTER_SEED picks products,
# suppliers and layouts, while this one fixes the price series the planted
# outliers are placed relative to, and that series belongs to the database seeder.
PRICE_SEED: Final = DEFAULT_SEED
CORPUS_SIZE: Final = 120
HOLDOUT_SIZE: Final = 30
TRAIN_SIZE: Final = CORPUS_SIZE - HOLDOUT_SIZE
# spec §5.4 asks for roughly 60/40. 72/48 is the exact split of 120.
PDF_COUNT: Final = 72

# Every timestamp in the corpus is derived from this constant rather than from a
# clock. A corpus whose bytes depend on when it was generated cannot be
# regenerated and diffed, and byte-identical regeneration is the test that keeps
# the holdout honest. AGENT_CONTRACT §2 I1 forbids the clock read anyway.
CORPUS_ANCHOR: Final = datetime(2026, 3, 2, 9, 0, tzinfo=UTC)
ISSUE_WINDOW_DAYS: Final = 75

# uuid5 rather than uuid4: quote ids are part of the frozen holdout list, so they
# have to survive a regeneration on another machine.
QUOTE_NAMESPACE: Final = uuid5(NAMESPACE_URL, "https://titrate.invalid/fixtures/quotes")

Split = Literal["train", "holdout"]

# spec §3.5. lead_time_days is deliberately absent: it is in the schema and never
# chased for, so omitting it is not a "missing required field" anomaly.
REQUIRED_LINE_FIELDS: Final[tuple[str, ...]] = (
    "inn",
    "strength_value",
    "strength_unit",
    "dosage_form",
    "pack_size",
    "quantity",
    "unit_price",
    "currency",
    "incoterm",
    "shelf_life_months",
)

# `inn` is never omitted: a line with no product text at all is not a quote line
# with a missing field, it is a blank row, and it would make every other label on
# that line unattributable. Everything else in the required set is genuinely
# missable on a real document.
_LINE_OMISSIONS: Final[tuple[str, ...]] = (
    "strength",  # value and unit go together; "500 capsule" is not a strength
    "dosage_form",
    "pack_size",
    "quantity",
    "unit_price",
    "shelf_life_months",
)
_QUOTE_OMISSIONS: Final[tuple[str, ...]] = ("currency", "incoterm")

# spec §8.1 / config risk.*: the thresholds the planted anomalies must land the
# wrong side of. Duplicated as literals rather than read from config because the
# committed corpus is fixed: a config edit must not silently reclassify a
# document that was generated, labelled and committed under these bounds.
MIN_SHELF_LIFE_MONTHS: Final = 24
MAX_LEAD_TIME_DAYS: Final = 180
PRICE_BAND_SIGMA: Final = Decimal("2.5")
# Outliers are placed at 4σ, not just past 2.5σ. The band the risk rule computes
# comes from the *database* series, which carries the seeder's timestamps and may
# later be windowed; a margin that wide stays outside the band under any windowing
# the rule plausibly grows.
_OUTLIER_SIGMA: Final = Decimal("4.0")


class AnomalyKind(StrEnum):
    """What was deliberately made wrong. One member per spec §5.4 anomaly class."""

    MISSING_REQUIRED_FIELD = "missing_required_field"
    PRICE_OUTSIDE_BAND = "price_outside_band"
    UNAPPROVED_SUPPLIER = "unapproved_supplier"
    PRODUCT_NOT_IN_CATALOGUE = "product_not_in_catalogue"
    SHELF_LIFE_BELOW_MIN = "shelf_life_below_min"
    LEAD_TIME_EXCESSIVE = "lead_time_excessive"


# How many quotes carry each anomaly. Every count is above the spec §5.4 minimum,
# because the split has to leave both sides of it usable: a category with exactly
# the minimum in the corpus would have too few in the 30-quote holdout to mean
# anything.
ANOMALY_PLAN: Final[dict[AnomalyKind, int]] = {
    AnomalyKind.MISSING_REQUIRED_FIELD: 12,  # spec minimum 8
    AnomalyKind.PRICE_OUTSIDE_BAND: 6,  # spec minimum 4
    AnomalyKind.UNAPPROVED_SUPPLIER: 3,  # spec minimum 2
    AnomalyKind.PRODUCT_NOT_IN_CATALOGUE: 3,  # spec minimum 2
    AnomalyKind.SHELF_LIFE_BELOW_MIN: 4,  # spec minimum 3
    AnomalyKind.LEAD_TIME_EXCESSIVE: 4,  # spec minimum 3
}

# Invented molecules. They have to be absent from the WHO EML file *and* look
# like the sort of thing a supplier would offer, or PRODUCT_NOT_IN_CATALOGUE
# would be measuring the matcher's handling of gibberish rather than its handling
# of a product we genuinely do not stock. A test asserts none of them normalises
# onto a catalogue INN.
OFF_CATALOGUE_PRODUCTS: Final[tuple[tuple[str, str, str, str], ...]] = (
    ("Velmoxantin", "250", "mg", "tablet"),
    ("Dexarantel sodium", "100", "mg/ml", "injection"),
    ("Serotivir", "400", "mg", "capsule"),
    ("Combrizolid", "600", "mg", "tablet"),
    ("Pralnavir", "150", "mg", "capsule"),
    ("Torvastine", "20", "mg", "tablet"),
)

_INCOTERMS: Final[tuple[Incoterm, ...]] = (
    Incoterm.EXW,
    Incoterm.FOB,
    Incoterm.CFR,
    Incoterm.CIF,
    Incoterm.CPT,
    Incoterm.CIP,
    Incoterm.DAP,
    Incoterm.DDP,
)

_EURO_COUNTRIES: Final[frozenset[str]] = frozenset({"Germany", "Netherlands"})

# Pack sizes a supplier actually ships, by dosage form. A quantity of 250,000
# "units" of an ampoule presentation is normal; a pack size of 1,000 ampoules is
# not, and an implausible pack size would make QUANTITY_IMPLAUSIBLE fire on
# quotes nobody planted it in.
_PACK_SIZES: Final[dict[str, tuple[int, ...]]] = {
    "tablet": (10, 14, 20, 28, 30, 60, 100, 500, 1000),
    "capsule": (10, 14, 20, 28, 30, 60, 100, 500),
    "injection": (1, 5, 10, 25, 50, 100),
    "infusion": (1, 5, 10, 20),
    "oral_solution": (1, 6, 12, 24),
    "suspension": (1, 6, 12, 24),
    "syrup": (1, 6, 12, 24),
    "powder": (1, 10, 25, 50),
    "cream": (1, 6, 12, 24),
    "ointment": (1, 6, 12, 24),
    "gel": (1, 6, 12, 24),
    "drops": (1, 6, 12, 24),
    "suppository": (5, 10, 12, 30),
    "inhaler": (1, 3, 6, 10),
    "patch": (5, 7, 30),
}
_DEFAULT_PACK_SIZES: Final[tuple[int, ...]] = (1, 10, 30, 100)

# Log-uniform, mirroring the shape price_history uses, so an off-catalogue line
# is not obviously the cheapest or dearest thing on any document.
_OFF_CATALOGUE_PRICE_RANGE: Final[tuple[float, float]] = (0.05, 9.00)

# build_synonyms reserves a slot for a misspelling and tries variants in order;
# nine covers every variant it can reach. Used to tell a generated misspelling
# apart from a real brand name, which the synonym tuple itself does not record.
_MISSPELL_VARIANTS: Final = 9

NamingStyle = Literal["inn", "brand", "abbreviation", "misspelling"]

# spec §5.4: "inconsistent product naming (brand names, misspellings,
# abbreviations, INN vs trade name)". Equal weight, per line, so no single style
# dominates the matcher's score.
_NAMING_STYLES: Final[tuple[NamingStyle, ...]] = ("inn", "brand", "abbreviation", "misspelling")

# Enough places to state a band bound in a manifest note without pretending to
# the precision of the numeric(14,4) column the rule actually compares against.
_BAND_EXPONENT: Final = Decimal("0.0001")


@dataclass(frozen=True)
class PlantedAnomaly:
    """One deliberate defect, recorded so evaluation can score recall against it."""

    kind: AnomalyKind
    line_no: int | None
    field: str | None
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind.value,
            "line_no": self.line_no,
            "field": self.field,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class GroundTruthLine:
    """What a perfect extractor would return for one line of the rendered document.

    Not "what the generator intended" — what the document actually says. A field
    the renderer was told to omit is ``None`` here and named in
    :attr:`omitted_fields`, so the label and the paper agree by construction.
    """

    line_no: int
    product_text: str
    naming_style: NamingStyle
    catalogue_inn: str | None
    inn_normalised: str | None
    # The full ``(inn, strength, unit, form)`` key of the product this line was
    # generated from, ``None`` for the invented ones. Carried separately because
    # the four parts of it are individually omittable from the *document*: a line
    # whose strength was withheld still has an intended catalogue product, and
    # scoring the matcher or recomputing a price band needs to know which.
    catalogue_key: str | None
    strength_value: Decimal | None
    strength_unit: str | None
    dosage_form: str | None
    pack_size: int | None
    quantity: int | None
    unit_price: Decimal | None
    currency: str | None
    incoterm: str | None
    lead_time_days: int | None
    shelf_life_months: int | None
    omitted_fields: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "line_no": self.line_no,
            "product_text": self.product_text,
            "naming_style": self.naming_style,
            "catalogue_inn": self.catalogue_inn,
            "inn_normalised": self.inn_normalised,
            "catalogue_key": self.catalogue_key,
            # Decimals travel as strings: a JSON number re-enters as binary
            # floating point and stops comparing equal to the value on the page.
            "strength_value": _decimal_or_none(self.strength_value),
            "strength_unit": self.strength_unit,
            "dosage_form": self.dosage_form,
            "pack_size": self.pack_size,
            "quantity": self.quantity,
            "unit_price": _decimal_or_none(self.unit_price),
            "currency": self.currency,
            "incoterm": self.incoterm,
            "lead_time_days": self.lead_time_days,
            "shelf_life_months": self.shelf_life_months,
            "omitted_fields": list(self.omitted_fields),
        }


@dataclass(frozen=True)
class GroundTruthQuote:
    """One whole document, fixed before a single character is rendered."""

    quote_id: UUID
    index: int
    quote_ref: str
    supplier_name: str
    supplier_email: str
    supplier_country: str
    supplier_is_approved: bool
    supplier_persona: str
    source_type: SourceType
    layout: Layout
    style: int
    issued_at: datetime
    currency: str | None
    incoterm: str | None
    split: Split
    lines: tuple[GroundTruthLine, ...]
    anomalies: tuple[PlantedAnomaly, ...]
    omitted_fields: tuple[str, ...]

    @property
    def filename(self) -> str:
        suffix = "pdf" if self.source_type is SourceType.PDF else "txt"
        return f"quote_{self.index:03d}.{suffix}"

    @property
    def relative_path(self) -> str:
        return f"{self.split}/{self.filename}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "quote_ref": self.quote_ref,
            "supplier_name": self.supplier_name,
            "supplier_email": self.supplier_email,
            "supplier_country": self.supplier_country,
            "supplier_is_approved": self.supplier_is_approved,
            "supplier_persona": self.supplier_persona,
            "issued_at": self.issued_at.isoformat(),
            "currency": self.currency,
            "incoterm": self.incoterm,
            "omitted_fields": list(self.omitted_fields),
            "lines": [line.to_dict() for line in self.lines],
        }


@dataclass(frozen=True)
class CorpusEntry:
    """A ground-truth record and the bytes rendered from it."""

    truth: GroundTruthQuote
    payload: bytes

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.payload).hexdigest()


# ------------------------------------------------------------------- utilities


def _decimal_or_none(value: Decimal | None) -> str | None:
    return None if value is None else format(value, "f")


def _stream(*parts: object) -> random.Random:
    """A random stream keyed by ``parts``, stable across processes and machines.

    Same construction as the price seeder: :func:`hash` is salted per process, so
    a corpus keyed on it would differ between runs and the holdout checksum would
    be meaningless.
    """
    material = "|".join(str(part) for part in parts).encode()
    return random.Random(int.from_bytes(hashlib.blake2b(material, digest_size=16).digest(), "big"))


def catalogue_identity(row: CatalogueRow) -> str:
    """The key ``price_history`` streams a product's prices from.

    Mirrors ``titrate.domain.seed.price_history._identity``, which takes an ORM
    object this module has no reason to build. The two must agree exactly or the
    planted price outliers would be computed against a different series from the
    one the risk rule reads.
    """
    return "|".join(
        (
            row.inn_normalised,
            render_strength(row.strength_value) or "",
            row.strength_unit or "",
            row.dosage_form or "",
        )
    )


def _price_moments(row: CatalogueRow) -> tuple[Decimal, Decimal]:
    """``(mean, sample stdev)`` of the seeded price series for ``row``.

    Computed from :func:`generate_observations`, which is pure, so the generator
    needs no database. The draws depend only on ``(seed, identity)`` — the anchor
    only shifts timestamps — so this is the same series the seeder writes.
    """
    prices = [
        observation.unit_price
        for observation in generate_observations(
            catalogue_identity(row),
            dosage_form=row.dosage_form,
            anchor=CORPUS_ANCHOR,
            seed=PRICE_SEED,
            count=DEFAULT_OBSERVATIONS,
        )
    ]
    count = Decimal(len(prices))
    mean = sum(prices, Decimal(0)) / count
    variance = sum(((price - mean) ** 2 for price in prices), Decimal(0)) / (count - 1)
    return mean, variance.sqrt()


def _quantise_price(value: Decimal) -> Decimal:
    floor = Decimal("0.0001")
    positive = max(value, floor)
    return positive.quantize(price_scale(positive), rounding=ROUND_HALF_UP)


def _misspellings_of(inn: str) -> frozenset[str]:
    return frozenset(
        candidate.lower()
        for variant in range(_MISSPELL_VARIANTS)
        if (candidate := misspell(inn, variant=variant)) is not None
    )


def _abbreviate(inn: str) -> str:
    """A trade-desk shorthand for ``inn``: ``AMOX/CLA``, ``PARA``, ``SULF/TRI``.

    Deterministic and coarse on purpose. Real quotes carry abbreviations no
    dictionary contains, and the matching cascade has to reach them by fuzzy or
    embedding similarity rather than by lookup — which is only a fair test if the
    abbreviation was not itself drawn from a list the matcher could memorise.
    """
    words = [word for word in inn.replace("+", " ").split() if word.isalpha()]
    if not words:
        return inn.upper()
    head = words[0][:4].upper()
    if len(words) == 1:
        return head
    return f"{head}/{words[1][:3].upper()}"


def _product_text(row: CatalogueRow, style: NamingStyle, rng: random.Random) -> str:
    """Render the product name in one of the four spec §5.4 naming styles.

    ``brand`` and ``misspelling`` fall back to the INN when the catalogue offers
    neither, which is the honest outcome: a generic with no trade name is quoted
    by its INN, and inventing one would put a word in the corpus that no supplier
    has ever written.
    """
    misspelled = _misspellings_of(row.inn)
    match style:
        case "brand":
            brands = [name for name in row.synonyms if name.lower() not in misspelled]
            return rng.choice(brands) if brands else row.inn
        case "abbreviation":
            return _abbreviate(row.inn)
        case "misspelling":
            wrong = [name for name in row.synonyms if name.lower() in misspelled]
            return rng.choice(wrong) if wrong else row.inn
        case _:
            return row.inn


def _currency_for(spec: SupplierSpec, rng: random.Random) -> str:
    if spec.country in _EURO_COUNTRIES:
        return "EUR"
    # One quote in eight is priced in sterling regardless of origin. Export desks
    # price in the buyer's currency more often than in their own, and a corpus
    # where currency is a function of country teaches CURRENCY_UNEXPECTED nothing.
    return "GBP" if rng.random() < 0.125 else "USD"


def _quote_ref(spec: SupplierSpec, rng: random.Random) -> str:
    initials = "".join(word[0] for word in spec.name.split()[:3] if word[:1].isalpha()).upper()
    return f"{initials}-26-{rng.randrange(1000, 9999)}"


def _pack_size(form: str | None, rng: random.Random) -> int:
    return rng.choice(_PACK_SIZES.get(form or "", _DEFAULT_PACK_SIZES))


def _quantity(pack_size: int, rng: random.Random) -> int:
    """A whole number of packs, rendered as units. Tenders are ordered in packs."""
    return pack_size * rng.choice((20, 50, 100, 250, 500, 1000, 2500, 5000))


# ------------------------------------------------------------------- the plan


def _split_assignment(rng: random.Random) -> list[Split]:
    """Which of the 120 slots are holdout. Deterministic and frozen from now on."""
    order = list(range(CORPUS_SIZE))
    rng.shuffle(order)
    holdout = set(order[:HOLDOUT_SIZE])
    assignment: list[Split] = []
    for index in range(CORPUS_SIZE):
        assignment.append("holdout" if index in holdout else "train")
    return assignment


def _anomaly_assignment(splits: Sequence[Split], rng: random.Random) -> dict[int, AnomalyKind]:
    """Give each anomaly category its own disjoint set of quotes, both sides of the split.

    Disjoint because an evaluation that reports per-rule recall needs each
    document to be an unambiguous positive for exactly one rule; a quote that is
    simultaneously from an unapproved supplier and priced out of band cannot tell
    you which rule found it.

    Each category is deliberately represented in the holdout as well as the train
    set — a category the holdout does not contain is a rule the holdout cannot
    measure.
    """
    pools: dict[Split, list[int]] = {
        "train": [index for index, split in enumerate(splits) if split == "train"],
        "holdout": [index for index, split in enumerate(splits) if split == "holdout"],
    }
    for pool in pools.values():
        rng.shuffle(pool)

    assignment: dict[int, AnomalyKind] = {}
    for kind, count in ANOMALY_PLAN.items():
        in_holdout = max(1, count * HOLDOUT_SIZE // CORPUS_SIZE)
        shares: tuple[tuple[Split, int], ...] = (
            ("holdout", in_holdout),
            ("train", count - in_holdout),
        )
        for split, share in shares:
            for _ in range(share):
                assignment[pools[split].pop()] = kind
    return assignment


def _build_line(
    *,
    line_no: int,
    row: CatalogueRow | None,
    off_catalogue: tuple[str, str, str, str] | None,
    currency: str | None,
    incoterm: str | None,
    kind: AnomalyKind | None,
    targeted: bool,
    rng: random.Random,
    anomalies: list[PlantedAnomaly],
) -> GroundTruthLine:
    """One line item, with ``kind`` applied only when ``targeted``.

    A quote carrying an anomaly plants it on one line, not on all of them: a
    document where every line is priced out of band is a pricing error, whereas
    one bad line among five is the case the risk engine exists to catch.
    """
    omitted: list[str] = []
    naming: NamingStyle
    strength_value: Decimal | None
    strength_unit: str | None
    dosage_form: str | None
    catalogue_inn: str | None
    inn_normalised: str | None
    catalogue_key: str | None
    unit_price: Decimal | None
    pack_size: int | None
    quantity: int | None
    shelf_life: int | None
    lead_time: int | None

    if off_catalogue is not None:
        name, strength_text, unit, form = off_catalogue
        naming = "inn"
        product_text = name
        strength_value = Decimal(strength_text)
        strength_unit = unit
        dosage_form = form
        catalogue_inn = None
        inn_normalised = None
        catalogue_key = None
        low, high = _OFF_CATALOGUE_PRICE_RANGE
        base_price = Decimal(repr(math.exp(rng.uniform(math.log(low), math.log(high)))))
        deviation = base_price * Decimal("0.18")
    elif row is None:  # pragma: no cover - the caller always supplies one or the other
        raise ValueError("_build_line needs either a catalogue row or an off-catalogue product")
    else:
        naming = _NAMING_STYLES[rng.randrange(len(_NAMING_STYLES))]
        product_text = _product_text(row, naming, rng)
        strength_value = row.strength_value
        strength_unit = row.strength_unit
        dosage_form = row.dosage_form
        catalogue_inn = row.inn
        inn_normalised = row.inn_normalised
        catalogue_key = catalogue_identity(row)
        base_price, deviation = _price_moments(row)

    if targeted and kind is AnomalyKind.PRICE_OUTSIDE_BAND:
        # Alternate sides. A band is two bounds and a corpus that only ever
        # breaches the upper one lets a rule that forgot the lower bound pass.
        direction = Decimal(1) if rng.random() < 0.5 else Decimal(-1)
        unit_price = _quantise_price(base_price + direction * _OUTLIER_SIGMA * deviation)
        centre = format(base_price.quantize(_BAND_EXPONENT), "f")
        spread = format((PRICE_BAND_SIGMA * deviation).quantize(_BAND_EXPONENT), "f")
        anomalies.append(
            PlantedAnomaly(
                kind=kind,
                line_no=line_no,
                field="unit_price",
                detail=f"{format(unit_price, 'f')} vs mean {centre} +/- {spread}",
            )
        )
    else:
        offset = Decimal(repr(rng.uniform(-1.0, 1.0)))
        unit_price = _quantise_price(base_price + offset * deviation)

    if targeted and kind is AnomalyKind.SHELF_LIFE_BELOW_MIN:
        shelf_life = rng.randrange(4, MIN_SHELF_LIFE_MONTHS)
        anomalies.append(
            PlantedAnomaly(
                kind=kind,
                line_no=line_no,
                field="shelf_life_months",
                detail=f"{shelf_life} months, minimum {MIN_SHELF_LIFE_MONTHS}",
            )
        )
    else:
        shelf_life = rng.choice((24, 24, 30, 36, 36, 42, 48, 60))

    if targeted and kind is AnomalyKind.LEAD_TIME_EXCESSIVE:
        lead_time = rng.randrange(MAX_LEAD_TIME_DAYS + 20, 420)
        anomalies.append(
            PlantedAnomaly(
                kind=kind,
                line_no=line_no,
                field="lead_time_days",
                detail=f"{lead_time} days, advisory above {MAX_LEAD_TIME_DAYS}",
            )
        )
    else:
        lead_time = rng.choice((14, 21, 28, 30, 45, 60, 75, 90, 120))

    if off_catalogue is not None and targeted:
        anomalies.append(
            PlantedAnomaly(
                kind=AnomalyKind.PRODUCT_NOT_IN_CATALOGUE,
                line_no=line_no,
                field="inn",
                detail=f"{product_text} is not in the WHO EML catalogue",
            )
        )

    pack_size = _pack_size(dosage_form, rng)
    quantity = _quantity(pack_size, rng)

    if targeted and kind is AnomalyKind.MISSING_REQUIRED_FIELD:
        for field in rng.sample(_LINE_OMISSIONS, rng.randint(1, 2)):
            match field:
                case "strength":
                    strength_value, strength_unit = None, None
                    omitted.extend(("strength_value", "strength_unit"))
                case "dosage_form":
                    dosage_form = None
                    omitted.append("dosage_form")
                case "pack_size":
                    pack_size = None
                    omitted.append("pack_size")
                case "quantity":
                    quantity = None
                    omitted.append("quantity")
                case "unit_price":
                    unit_price = None
                    omitted.append("unit_price")
                case _:
                    shelf_life = None
                    omitted.append("shelf_life_months")
        for field_name in omitted:
            anomalies.append(
                PlantedAnomaly(
                    kind=kind,
                    line_no=line_no,
                    field=field_name,
                    detail=f"{field_name} is absent from the document",
                )
            )

    return GroundTruthLine(
        line_no=line_no,
        product_text=product_text,
        naming_style=naming,
        catalogue_inn=catalogue_inn,
        inn_normalised=inn_normalised,
        catalogue_key=catalogue_key,
        strength_value=strength_value,
        strength_unit=strength_unit,
        dosage_form=dosage_form,
        pack_size=pack_size,
        quantity=quantity,
        unit_price=unit_price,
        currency=currency,
        incoterm=incoterm,
        lead_time_days=lead_time,
        shelf_life_months=shelf_life,
        omitted_fields=tuple(omitted),
    )


def _build_quote(
    index: int,
    *,
    split: Split,
    kind: AnomalyKind | None,
    source_type: SourceType,
    catalogue: Sequence[CatalogueRow],
    approved: Sequence[SupplierSpec],
    unapproved: Sequence[SupplierSpec],
    unapproved_slot: int,
    seed: int,
) -> GroundTruthQuote:
    rng = _stream(seed, "quote", index)
    anomalies: list[PlantedAnomaly] = []

    if kind is AnomalyKind.UNAPPROVED_SUPPLIER:
        # Cycled by slot, not by quote index: the three unapproved suppliers fail
        # the spec §8.1 check in two different ways (two never approved, one
        # lapsed), and a random draw could easily miss the lapsed one entirely —
        # which is exactly the limb a rule that ignores `approved_until` passes.
        spec = unapproved[unapproved_slot % len(unapproved)]
        anomalies.append(
            PlantedAnomaly(
                kind=kind,
                line_no=None,
                field="supplier",
                detail=(
                    f"{spec.name} is "
                    + ("not approved" if not spec.is_approved else "approved but lapsed")
                ),
            )
        )
    else:
        spec = rng.choice(list(approved))

    currency: str | None = _currency_for(spec, rng)
    incoterm: str | None = rng.choice(_INCOTERMS).value
    quote_omissions: list[str] = []

    line_count = rng.randint(1, 6)
    # One line of the quote carries the defect; the rest are clean.
    target_line = rng.randint(1, line_count)

    if kind is AnomalyKind.MISSING_REQUIRED_FIELD and rng.random() < 0.34:
        # A third of the missing-field quotes drop a document-level term instead
        # of a line-level one. `currency` and `incoterm` are stated once in a
        # header on a real quote, so they go missing for the whole document or
        # not at all — and a corpus that only ever dropped line fields would let
        # a completeness check that ignored the header pass.
        dropped = rng.choice(_QUOTE_OMISSIONS)
        quote_omissions.append(dropped)
        if dropped == "currency":
            currency = None
        else:
            incoterm = None
        anomalies.append(
            PlantedAnomaly(
                kind=kind,
                line_no=None,
                field=dropped,
                detail=f"{dropped} is stated nowhere in the document",
            )
        )
        line_kind: AnomalyKind | None = None
    else:
        line_kind = kind

    off_catalogue_line = target_line if kind is AnomalyKind.PRODUCT_NOT_IN_CATALOGUE else None
    picks = rng.sample(range(len(catalogue)), line_count)

    lines = tuple(
        _build_line(
            line_no=line_no,
            row=None if line_no == off_catalogue_line else catalogue[picks[line_no - 1]],
            off_catalogue=(
                OFF_CATALOGUE_PRODUCTS[(index + line_no) % len(OFF_CATALOGUE_PRODUCTS)]
                if line_no == off_catalogue_line
                else None
            ),
            currency=currency,
            incoterm=incoterm,
            kind=line_kind,
            targeted=line_no == target_line and line_kind is not None,
            rng=rng,
            anomalies=anomalies,
        )
        for line_no in range(1, line_count + 1)
    )

    return GroundTruthQuote(
        quote_id=uuid5(QUOTE_NAMESPACE, f"{seed}:{index:03d}"),
        index=index,
        quote_ref=_quote_ref(spec, rng),
        supplier_name=spec.name,
        supplier_email=spec.email,
        supplier_country=spec.country,
        supplier_is_approved=spec.is_approved and not spec.approval_lapsed,
        supplier_persona=spec.persona.value,
        source_type=source_type,
        layout=(Layout.TABULAR, Layout.PROSE, Layout.MIXED)[index % 3],
        style=rng.randrange(12),
        issued_at=CORPUS_ANCHOR
        - timedelta(days=rng.randrange(ISSUE_WINDOW_DAYS), hours=rng.randrange(9)),
        currency=currency,
        incoterm=incoterm,
        split=split,
        lines=lines,
        anomalies=tuple(anomalies),
        omitted_fields=tuple(quote_omissions),
    )


def plan_corpus(
    *, seed: int = MASTER_SEED, catalogue: Sequence[CatalogueRow] | None = None
) -> tuple[GroundTruthQuote, ...]:
    """The whole corpus as ground truth, before any document exists.

    Pure and free: no database, no clock, no model. Everything the manifest
    records — ids, splits, anomalies — is decided here, which is what lets the
    documents be re-rendered later without moving the labels.
    """
    rows = list(catalogue) if catalogue is not None else load_rows()
    # Products with no strength or no classified form are dropped from the pool.
    # They are real EML entries but they cannot carry the spec §3.5 required
    # fields, so a quote built on them would look like a missing-field anomaly
    # that nobody planted.
    usable = [
        row
        for row in rows
        if row.dosage_form is not None
        and row.strength_value is not None
        and row.strength_unit is not None
    ]
    if len(usable) < 20:
        raise ValueError(f"catalogue has too few usable products for a corpus: {len(usable)}")

    approved = [spec for spec in SUPPLIER_SPECS if spec.is_approved and not spec.approval_lapsed]
    unapproved = [spec for spec in SUPPLIER_SPECS if not spec.is_approved or spec.approval_lapsed]
    if not approved or not unapproved:
        raise ValueError("the supplier seed must contain both approved and unapproved suppliers")

    layout_rng = _stream(seed, "layout")
    splits = _split_assignment(_stream(seed, "split"))
    assignment = _anomaly_assignment(splits, _stream(seed, "anomalies"))

    sources = [SourceType.PDF] * PDF_COUNT + [SourceType.EMAIL] * (CORPUS_SIZE - PDF_COUNT)
    layout_rng.shuffle(sources)

    unapproved_slots = {
        index: slot
        for slot, index in enumerate(
            sorted(
                index
                for index, kind in assignment.items()
                if kind is AnomalyKind.UNAPPROVED_SUPPLIER
            )
        )
    }

    return tuple(
        _build_quote(
            index,
            split=splits[index],
            kind=assignment.get(index),
            source_type=sources[index],
            catalogue=usable,
            approved=approved,
            unapproved=unapproved,
            unapproved_slot=unapproved_slots.get(index, 0),
            seed=seed,
        )
        for index in range(CORPUS_SIZE)
    )


# ------------------------------------------------------------------ rendering


async def build_corpus(
    *,
    seed: int = MASTER_SEED,
    renderer: QuoteRenderer | None = None,
    catalogue: Sequence[CatalogueRow] | None = None,
) -> tuple[CorpusEntry, ...]:
    """Plan the corpus, render every document, and return the bytes.

    ``renderer`` defaults to :class:`~titrate.simulation.rendering.TemplateRenderer`
    — free, offline and deterministic, which is what the committed corpus was
    built with. Passing an
    :class:`~titrate.simulation.rendering.LLMRenderer` re-renders the *same* plan
    as model-written prose; the manifest that comes out still carries the same
    ids, anomalies and split.
    """
    backend: QuoteRenderer = renderer if renderer is not None else TemplateRenderer()
    quotes = plan_corpus(seed=seed, catalogue=catalogue)
    entries: list[CorpusEntry] = []
    for truth in quotes:
        document = await backend.render(truth)
        payload = (
            to_pdf_bytes(truth, document.text)
            if truth.source_type is SourceType.PDF
            else to_email_bytes(truth, document.text)
        )
        entries.append(CorpusEntry(truth=truth, payload=payload))
    return tuple(entries)


def holdout_checksum(quotes: Sequence[GroundTruthQuote]) -> str:
    """SHA-256 over the sorted holdout quote ids.

    Sorted, so the digest states *which* quotes are held out and not the order a
    particular run happened to emit them in. Committed to
    ``fixtures/quotes/holdout.sha256`` and pinned as a literal in the test suite:
    the holdout is frozen from Wave 2 onward, and an accidental regeneration that
    reshuffles it must fail the build rather than quietly move the goalposts.
    """
    ids = sorted(str(quote.quote_id) for quote in quotes if quote.split == "holdout")
    return hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()


def manifest_document(entries: Sequence[CorpusEntry], *, seed: int = MASTER_SEED) -> dict[str, Any]:
    """The manifest, as a plain dict ready for :func:`json.dumps`."""
    quotes = [entry.truth for entry in entries]
    return {
        "master_seed": seed,
        "corpus_size": len(entries),
        "anchor": CORPUS_ANCHOR.isoformat(),
        "split_sizes": {
            "train": sum(1 for quote in quotes if quote.split == "train"),
            "holdout": sum(1 for quote in quotes if quote.split == "holdout"),
        },
        "holdout_sha256": holdout_checksum(quotes),
        "quotes": [
            {
                "quote_id": str(entry.truth.quote_id),
                "path": entry.truth.relative_path,
                "sha256": entry.sha256,
                "source_type": entry.truth.source_type.value,
                "layout": entry.truth.layout.value,
                "split": entry.truth.split,
                "planted_anomalies": [anomaly.to_dict() for anomaly in entry.truth.anomalies],
                "ground_truth": entry.truth.to_dict(),
            }
            for entry in entries
        ],
    }


def write_corpus(
    entries: Sequence[CorpusEntry], root: Path = CORPUS_ROOT, *, seed: int = MASTER_SEED
) -> Path:
    """Write the documents, the manifest and the frozen holdout digest under ``root``.

    Documents live under ``train/`` and ``holdout/``. Physically separating them
    is the cheap half of "never inspected during tuning" (spec §5.4): a tuning
    script that globs ``train/`` cannot reach the holdout by accident.
    """
    root.mkdir(parents=True, exist_ok=True)
    for split in ("train", "holdout"):
        (root / split).mkdir(exist_ok=True)

    for entry in entries:
        (root / entry.truth.relative_path).write_bytes(entry.payload)

    manifest = manifest_document(entries, seed=seed)
    manifest_path = root / MANIFEST_FILENAME
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False, sort_keys=False) + "\n",
        encoding="utf-8",
    )
    (root / HOLDOUT_CHECKSUM_FILENAME).write_text(
        manifest["holdout_sha256"] + "\n", encoding="utf-8"
    )
    return manifest_path


def main(root: Path = CORPUS_ROOT, *, seed: int = MASTER_SEED) -> None:
    """Regenerate the committed corpus. ``python -m titrate.simulation.generator``."""
    entries = asyncio.run(build_corpus(seed=seed))
    manifest_path = write_corpus(entries, root, seed=seed)
    print(f"wrote {len(entries)} quotes and {manifest_path}")


if __name__ == "__main__":  # pragma: no cover - operator entrypoint
    main()

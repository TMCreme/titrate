"""Cascade tier 1 — exact equality on the normalised matching key (spec §7.2).

The key is the tuple ``(inn_normalised, strength_value, strength_unit,
dosage_form)`` that :class:`titrate.domain.models.CatalogueProduct` documents as
its identity. Both sides of the comparison are produced by
:mod:`titrate.domain.normalise` — the catalogue was seeded through those same
functions — so "500 MG" on a supplier's PDF and ``Decimal("500")``/``"mg"`` in
the catalogue are the same key by construction rather than by coincidence. No
normaliser is written here.

Four decisions worth stating, because the first three are places where being
lenient would look like a better match rate and be a worse system:

**Equality is NULL-safe, not NULL-tolerant.** A component the line does not state
matches a component the catalogue does not have (``isoflurane`` carries no
strength, and neither does a line quoting it), and matches nothing else. It is
``IS NOT DISTINCT FROM``, not "skip this component if it is missing" — the latter
would let a line naming only "paracetamol" match the 500 mg tablet, the 120 mg/5
ml suspension and the 100 mg suppository indiscriminately, and then claim tier
EXACT and similarity 1.0 for the arbitrary one it picked first.

**Synonyms are normalised in Python, not in SQL.** The catalogue's ``synonyms``
column holds supplier-facing text — brand names, BAN/USAN variants, the planted
misspellings — exactly as written: ``co-amoxiclav``, ``Vitamin C``,
``L-thyroxine``. Comparing those against a line requires
:func:`~titrate.domain.normalise.normalise_inn`, and re-implementing its accent
folding, punctuation handling and salt splitting as a SQL expression would create
a second normaliser free to drift from the one the catalogue was seeded with.
The rows it runs over are already narrowed by the strength and dosage form, which
on the seeded WHO catalogue is at most 14 products.

**A line with no name is not matched.** ``inn`` is null on roughly half of the
extracted lines (WAVE_3_REPORT §8(d)), so ``product_text`` is tried as well; if
neither yields a normalised name, the tier declines rather than matching on
strength and form alone.

**The salt is kept for tie-breaking.** ``normalise_inn`` returns the salt rather
than discarding it, and this tier keeps it: "iron sulphate" and "iron fumarate"
are synonyms of two different 200 mg ferrous tablets and share the base "iron",
so the base alone picks one of them alphabetically. It ranks rather than filters,
because a line naming a salt the catalogue's synonym omits must still match. See
:func:`_name_agreement`.
"""

from __future__ import annotations

from collections.abc import Sequence

from sqlalchemy import ColumnElement, Select, and_, func, select
from sqlalchemy.orm import Session

from titrate.domain.models import CatalogueProduct
from titrate.domain.normalise import normalise_inn
from titrate.domain.schemas import DosageForm, ExtractedLine
from titrate.enrichment.matching.types import MatchCandidate, MatchResult, MatchTier

__all__ = [
    "ExactMatcher",
    "candidate_name_forms",
    "candidate_names",
    "line_dosage_form",
    "states_strength",
    "strength_agreement",
]

# An exact match is exact: nothing is inferred, so the score is not a measurement
# and there is nothing for it to vary with.
EXACT_SIMILARITY = 1.0


def candidate_name_forms(line: ExtractedLine) -> tuple[tuple[str, str | None], ...]:
    """The ``(base, salt)`` forms this line could be known by, most reliable first.

    ``inn`` before ``product_text``: the first is the molecule the extractor
    identified, the second is whatever the supplier printed, which on this corpus
    routinely carries the strength and dosage form as well ("prednislone 5 mg
    tablet"). Both are split by :func:`normalise_inn`, which is also what seeded
    ``inn_normalised``, so a name that survives to here is comparable to the
    catalogue by construction.

    The salt is carried rather than dropped because it is occasionally the only
    thing that distinguishes two products: "iron sulphate" and "iron fumarate"
    are synonyms of two different 200 mg tablets and both normalise to the base
    "iron". See :func:`_name_agreement`.
    """
    forms: list[tuple[str, str | None]] = []
    for text in (line.inn, line.product_text):
        base, salt = normalise_inn(text)
        if base and (base, salt) not in forms:
            forms.append((base, salt))
    return tuple(forms)


def candidate_names(line: ExtractedLine) -> tuple[str, ...]:
    """Just the base names, in the same order. Tier 2 scores against these.

    One derivation for both tiers, so they cannot come to disagree about what a
    line is called.
    """
    names: list[str] = []
    for base, _salt in candidate_name_forms(line):
        if base not in names:
            names.append(base)
    return tuple(names)


def line_dosage_form(line: ExtractedLine) -> str | None:
    """The line's dosage form as the catalogue stores it, or ``None``.

    ``DosageForm.UNKNOWN`` becomes ``None`` because that is what the seeder did
    with it (``domain/seed/catalogue.py``): "text was present and could not be
    classified" and "no dosage form" are the same fact for a matching key, and
    the catalogue holds NULL for both.
    """
    if line.dosage_form is None or line.dosage_form is DosageForm.UNKNOWN:
        return None
    return line.dosage_form.value


class ExactMatcher:
    """Tier 1. One narrow query on the key, then an equality test on names."""

    tier = MatchTier.EXACT

    __slots__ = ()

    def candidates(self, session: Session, line: ExtractedLine) -> list[MatchCandidate]:
        """Every product sharing this line's strength and dosage form, scored 1.0 or 0.0.

        The rejected rows are returned too, so ``candidates_considered`` reports
        what the tier weighed rather than what it accepted.
        """
        forms = candidate_name_forms(line)
        if not forms:
            return []

        rows = session.execute(self.statement(line)).scalars().all()
        agreements = [(row, _name_agreement(row, forms)) for row in rows]
        # Stable, so the query's ORDER BY still decides between rows that agree
        # equally well; all this moves is a salt-exact match ahead of a
        # base-only one.
        agreements.sort(key=lambda pair: -pair[1])
        return [
            MatchCandidate(
                product_id=row.id,
                similarity=EXACT_SIMILARITY if agreement else 0.0,
                tier=MatchTier.EXACT,
            )
            for row, agreement in agreements
        ]

    def select(self, candidates: Sequence[MatchCandidate]) -> MatchResult | None:
        """The first candidate whose name agreed, or ``None``.

        First, so the order :meth:`candidates` produced is the tie-break: a
        salt-exact name ahead of a base-only one, and within those the query's
        ``ORDER BY inn, id``. Several rows can carry an identical key — the WHO
        list holds genuine duplicates — and choosing between them by physical row
        order would make the same quote match differently after a ``VACUUM FULL``.
        """
        for candidate in candidates:
            if candidate.similarity == EXACT_SIMILARITY:
                return MatchResult(
                    product_id=candidate.product_id,
                    tier=MatchTier.EXACT,
                    similarity=EXACT_SIMILARITY,
                    candidates_considered=len(candidates),
                )
        return None

    def match(self, session: Session, line: ExtractedLine) -> MatchResult | None:
        """A tier-EXACT result at similarity 1.0, or ``None`` if nothing matched."""
        return self.select(self.candidates(session, line))

    def statement(self, line: ExtractedLine) -> Select[tuple[CatalogueProduct]]:
        """The key query, exposed so a test can assert on the SQL rather than the result."""
        return (
            select(CatalogueProduct)
            .where(
                strength_agreement(line),
                CatalogueProduct.dosage_form.is_not_distinct_from(line_dosage_form(line)),
            )
            .order_by(CatalogueProduct.inn, CatalogueProduct.id)
        )


def strength_agreement(line: ExtractedLine) -> ColumnElement[bool]:
    """True of the catalogue rows carrying exactly this line's strength.

    NULL-safe on both components, so a line that states no strength selects the
    products that have none — ``isoflurane`` and the fixed-dose combinations —
    and nothing else. Tier 1 uses it as a filter; tier 2 uses the same expression
    as a tie-break, so the two tiers cannot come to disagree about what "the same
    strength" means.
    """
    return and_(
        CatalogueProduct.strength_value.is_not_distinct_from(line.strength_value),
        func.lower(CatalogueProduct.strength_unit).is_not_distinct_from(_strength_unit(line)),
    )


def states_strength(line: ExtractedLine) -> bool:
    """Whether the line says anything about strength at all."""
    return line.strength_value is not None or _strength_unit(line) is not None


def _name_agreement(product: CatalogueProduct, forms: Sequence[tuple[str, str | None]]) -> int:
    """How well this product's names match the line's: 2 salt-exact, 1 base, 0 none.

    The catalogue column holds the base alone — that is the matching key — so a
    match on it can only ever be a base match. A *synonym* is normalised here and
    still carries its salt, and that is where the distinction earns its keep:
    "iron sulphate" and "iron fumarate" are synonyms of two different 200 mg
    ferrous tablets and share the base "iron". Ranking rather than filtering,
    because a line naming a salt the catalogue's synonym omits
    ("amoxicillin trihydrate" against "amoxycillin") must still match.
    """
    bases = {base for base, _salt in forms}
    best = 1 if product.inn_normalised in bases else 0
    for synonym in product.synonyms:
        form = normalise_inn(synonym)
        if form in forms:
            return 2
        if form[0] in bases:
            best = max(best, 1)
    return best


def _strength_unit(line: ExtractedLine) -> str | None:
    """The unit, folded to lower case — as is the column it is compared against.

    ``parse_strength`` canonicalises the units it recognises, and both the
    catalogue and extraction run through it, so "IU" meets "IU". A unit it
    declined is stored as whoever wrote it wrote it, on both sides; folding
    settles that without either side having to win.
    """
    unit = line.strength_unit
    return None if unit is None else unit.strip().lower() or None

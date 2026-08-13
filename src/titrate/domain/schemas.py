"""Seam I3 — the single structured representation of a supplier quote.

``QuoteDocument`` is what the extractor produces, what the matcher enriches, what
the risk rules read, and what the drafter cites. Nothing downstream of ingestion
speaks any other shape.

Two properties are load-bearing:

*   **Every extracted field is optional.** Absence is a first-class signal in this
    system (spec §3.3, §3.5): a missing ``shelf_life_months`` is what makes a line
    non-actionable and what the agent chases for. A schema that defaulted the
    field to zero would erase the very thing the agent loop exists to notice.
*   **The module is pure.** No imports from ``infra/``, from ``domain/models.py``,
    or from anything holding a session or a clock — ``scripts/check_layering.py``
    enforces it. ``decision/`` is allowed to import exactly this module and
    ``domain/normalise.py``, which is what lets the policy layer be tested with
    hand-built objects and no database.

``None`` and ``UNKNOWN`` are different states and both are kept. ``None`` means the
field was never extracted; ``DosageForm.UNKNOWN`` means text was present, was read,
and could not be classified. The first is chased for, the second is a normalisation
gap worth measuring.
"""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal, InvalidOperation
from enum import StrEnum
from typing import Any, Final

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "ISO_4217_CODES",
    "PRICE_EXPONENT",
    "DosageForm",
    "ExtractedLine",
    "Incoterm",
    "QuoteDocument",
]


class Incoterm(StrEnum):
    """Incoterms 2020, plus ``UNKNOWN``.

    Only the eleven current terms are members. Retired terms (``DAT``, ``DDU``)
    parse to ``UNKNOWN`` rather than to their nearest modern equivalent: mapping
    ``DAT`` onto ``DPU`` would silently assert who unloads the goods, which is a
    commercial term nobody asked us to invent.
    """

    EXW = "EXW"
    FCA = "FCA"
    FAS = "FAS"
    FOB = "FOB"
    CFR = "CFR"
    CIF = "CIF"
    CPT = "CPT"
    CIP = "CIP"
    DAP = "DAP"
    DPU = "DPU"
    DDP = "DDP"
    UNKNOWN = "UNKNOWN"


class DosageForm(StrEnum):
    """Dosage-form families, coarse enough that a supplier's wording lands in one.

    Values are the lowercase strings persisted in ``quote_line.dosage_form`` and
    ``catalogue_product.dosage_form`` (spec §3.1, §3.3), so the matching key
    ``(inn_normalised, strength_value, strength_unit, dosage_form)`` compares
    equal across catalogue and quote.

    ``DROPS`` is deliberately route-agnostic: eye, ear, nasal and paediatric oral
    drops share a presentation, and a quote line rarely states the route. Splitting
    it would force a guess.
    """

    TABLET = "tablet"
    CAPSULE = "capsule"
    INJECTION = "injection"
    INFUSION = "infusion"
    ORAL_SOLUTION = "oral_solution"
    SUSPENSION = "suspension"
    SYRUP = "syrup"
    POWDER = "powder"
    CREAM = "cream"
    OINTMENT = "ointment"
    GEL = "gel"
    SUPPOSITORY = "suppository"
    DROPS = "drops"
    INHALER = "inhaler"
    PATCH = "patch"
    UNKNOWN = "unknown"


# spec §3.3: unit_price is numeric(14,4). The scale lives here so the schema and
# the column cannot drift apart.
PRICE_EXPONENT: Final = Decimal("0.0001")

# ISO 4217 active alphabetic codes. Membership is checked rather than just the
# shape: "EU" and "USDD" are obvious rejects, but so is "EURO", and a three-letter
# reject such as "PCS" (a unit-of-measure column misread as a currency column) is
# exactly the failure this list catches.
ISO_4217_CODES: Final[frozenset[str]] = frozenset(
    {
        "AED", "AFN", "ALL", "AMD", "ANG", "AOA", "ARS", "AUD", "AWG", "AZN",
        "BAM", "BBD", "BDT", "BGN", "BHD", "BIF", "BMD", "BND", "BOB", "BOV",
        "BRL", "BSD", "BTN", "BWP", "BYN", "BZD", "CAD", "CDF", "CHE", "CHF",
        "CHW", "CLF", "CLP", "CNY", "COP", "COU", "CRC", "CUP", "CVE", "CZK",
        "DJF", "DKK", "DOP", "DZD", "EGP", "ERN", "ETB", "EUR", "FJD", "FKP",
        "GBP", "GEL", "GHS", "GIP", "GMD", "GNF", "GTQ", "GYD", "HKD", "HNL",
        "HTG", "HUF", "IDR", "ILS", "INR", "IQD", "IRR", "ISK", "JMD", "JOD",
        "JPY", "KES", "KGS", "KHR", "KMF", "KPW", "KRW", "KWD", "KYD", "KZT",
        "LAK", "LBP", "LKR", "LRD", "LSL", "LYD", "MAD", "MDL", "MGA", "MKD",
        "MMK", "MNT", "MOP", "MRU", "MUR", "MVR", "MWK", "MXN", "MXV", "MYR",
        "MZN", "NAD", "NGN", "NIO", "NOK", "NPR", "NZD", "OMR", "PAB", "PEN",
        "PGK", "PHP", "PKR", "PLN", "PYG", "QAR", "RON", "RSD", "RUB", "RWF",
        "SAR", "SBD", "SCR", "SDG", "SEK", "SGD", "SHP", "SLE", "SOS", "SRD",
        "SSP", "STN", "SVC", "SYP", "SZL", "THB", "TJS", "TMT", "TND", "TOP",
        "TRY", "TTD", "TWD", "TZS", "UAH", "UGX", "USD", "USN", "UYI", "UYU",
        "UYW", "UZS", "VED", "VES", "VND", "VUV", "WST", "XAF", "XCD", "XCG",
        "XDR", "XOF", "XPF", "XSU", "XUA", "YER", "ZAR", "ZMW", "ZWG",
    }
)  # fmt: skip


def _coerce_decimal(value: Any, *, label: str) -> Any:
    """Turn whatever the extractor produced into an exact ``Decimal``.

    A JSON number arrives as a ``float``, so ``Decimal(value)`` would bake in the
    binary representation error and persist ``12.3399999999999998578915`` into a
    ``numeric(14,4)`` column. Going through ``str`` keeps the decimal digits the
    supplier actually wrote. AGENT_CONTRACT §8: money is ``Decimal``, never
    ``float`` — this is the boundary where that becomes true.
    """
    if value is None or isinstance(value, Decimal):
        parsed = value
    elif isinstance(value, bool):  # bool is an int; a boolean price is a bug upstream
        raise ValueError(f"{label} must be a number, got a boolean")
    elif isinstance(value, int | float | str):
        try:
            parsed = Decimal(str(value).strip())
        except InvalidOperation:
            raise ValueError(f"{label} is not a number: {value!r}") from None
    else:
        return value
    if parsed is not None and not parsed.is_finite():
        raise ValueError(f"{label} must be finite, got {parsed}")
    return parsed


class ExtractedLine(BaseModel):
    """One quotable line, as read out of a supplier document.

    Every field is optional because every field is genuinely missable in the wild:
    the extracted set is spec §3.3's, and spec §3.5's required set is a *policy*
    question answered in ``decision/``, not a schema constraint. Validators here
    reject values that are impossible (a negative price, a zero pack size), never
    values that are merely absent.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
        use_enum_values=False,
    )

    line_no: int | None = None
    product_text: str | None = None
    inn: str | None = None
    strength_value: Decimal | None = None
    strength_unit: str | None = None
    dosage_form: DosageForm | None = None
    pack_size: int | None = None
    quantity: int | None = None
    unit_price: Decimal | None = None
    currency: str | None = None
    incoterm: Incoterm | None = None
    lead_time_days: int | None = None
    shelf_life_months: int | None = None

    source_spans: dict[str, tuple[int, int]] = Field(
        default_factory=dict,
        description=(
            "field name -> (start, end) character offsets into the source text, "
            "for the fields whose value could be located. Absent keys mean the "
            "value was inferred or the span was not recoverable, not that the "
            "value is wrong."
        ),
    )

    @classmethod
    def extracted_field_names(cls) -> frozenset[str]:
        """The fields a span may point at — everything except bookkeeping."""
        return frozenset(cls.model_fields) - {"source_spans", "line_no"}

    def present_fields(self) -> frozenset[str]:
        """Extracted fields that actually carry a value. Drives outstanding-field logic."""
        return frozenset(
            name for name in self.extracted_field_names() if getattr(self, name) is not None
        )

    @field_validator("strength_value", "unit_price", mode="before")
    @classmethod
    def _as_decimal(cls, value: Any) -> Any:
        return _coerce_decimal(value, label="numeric field")

    @field_validator("unit_price")
    @classmethod
    def _price_non_negative_4dp(cls, value: Decimal | None) -> Decimal | None:
        if value is None:
            return None
        if value < 0:
            raise ValueError(f"unit_price must be non-negative, got {value}")
        return value.quantize(PRICE_EXPONENT, rounding=ROUND_HALF_UP)

    @field_validator("strength_value")
    @classmethod
    def _strength_positive(cls, value: Decimal | None) -> Decimal | None:
        if value is not None and value <= 0:
            raise ValueError(f"strength_value must be positive, got {value}")
        return value

    @field_validator("quantity", "pack_size", "shelf_life_months")
    @classmethod
    def _positive_int(cls, value: int | None) -> int | None:
        if value is not None and value <= 0:
            raise ValueError(f"value must be positive, got {value}")
        return value

    @field_validator("lead_time_days")
    @classmethod
    def _non_negative_int(cls, value: int | None) -> int | None:
        if value is not None and value < 0:
            raise ValueError(f"lead_time_days must be non-negative, got {value}")
        return value

    @field_validator("currency", mode="before")
    @classmethod
    def _iso_4217(cls, value: Any) -> Any:
        return _validate_currency(value)

    @field_validator("strength_unit", "product_text", "inn")
    @classmethod
    def _blank_is_absent(cls, value: str | None) -> str | None:
        """An empty string is not a value. Collapse it to ``None`` so that
        "present but blank" cannot masquerade as extracted data downstream."""
        if value is None:
            return None
        collapsed = " ".join(value.split())
        return collapsed or None

    @model_validator(mode="after")
    def _spans_are_well_formed(self) -> ExtractedLine:
        allowed = self.extracted_field_names()
        for name, span in self.source_spans.items():
            if name not in allowed:
                raise ValueError(
                    f"source_spans key {name!r} is not an extracted field; "
                    f"expected one of {sorted(allowed)}"
                )
            start, end = span
            if start < 0 or end < start:
                raise ValueError(
                    f"source_spans[{name!r}] = {span} is not a valid (start, end) span"
                )
        return self


def _validate_currency(value: Any) -> Any:
    if value is None:
        return None
    if not isinstance(value, str):
        return value
    code = value.strip().upper()
    if not code:
        return None
    if len(code) != 3 or not code.isascii() or not code.isalpha():
        raise ValueError(f"currency must be a 3-letter ISO-4217 code, got {value!r}")
    if code not in ISO_4217_CODES:
        raise ValueError(f"currency {code!r} is not an active ISO-4217 code")
    return code


class QuoteDocument(BaseModel):
    """A whole supplier document, structured.

    ``currency`` is a *hint*: many quotes state the currency once in a header and
    never again on the line items. It is not authoritative for a line that carries
    its own — resolving the two is the merge layer's job (spec §7), not the
    schema's, which is why both are kept.
    """

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        str_strip_whitespace=True,
    )

    supplier_ref: str | None = None
    quote_ref: str | None = None
    currency: str | None = Field(
        default=None,
        description="Document-level currency hint; a line's own currency wins over it.",
    )
    lines: list[ExtractedLine] = Field(default_factory=list)

    @field_validator("currency", mode="before")
    @classmethod
    def _iso_4217(cls, value: Any) -> Any:
        return _validate_currency(value)

    @field_validator("supplier_ref", "quote_ref")
    @classmethod
    def _blank_is_absent(cls, value: str | None) -> str | None:
        if value is None:
            return None
        collapsed = " ".join(value.split())
        return collapsed or None

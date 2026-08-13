"""Seed the twelve simulated suppliers, personas and all.

The supplier table carries two columns that exist only for the simulation
(spec §3.2): ``persona`` and ``persona_seed``. They live on the production-shaped
table because a run has to be reproducible from the seeded database alone — the
seed is what makes "supplier 7 went silent for sixty hours" replayable rather
than merely likely.

Three facts about this set are load-bearing and are asserted by the tests:

* **All seven personas of spec §5.2 appear.** A persona with no supplier is a
  branch of the agent loop the demo never exercises.
* **Exactly three suppliers fail an approval check**, and they fail it in two
  different ways: two are simply not approved, one is approved but with a lapsed
  ``approved_until``. ``SUPPLIER_NOT_APPROVED`` (spec §8.1) is an ``or`` of two
  conditions, and a seed that only ever exercised the first would let a rule that
  ignored the date pass every test.
* **Countries vary**, because ``CURRENCY_UNEXPECTED`` and lead-time plausibility
  only become interesting across a spread of origins.

``approved_until`` is derived from the injected clock, never from wall time, so a
demo that fast-forwards the virtual clock can push a currently-valid supplier out
of approval (spec §6).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

from sqlalchemy import select
from sqlalchemy.orm import Session

from titrate.domain.enums import PersonaName
from titrate.domain.models import Supplier
from titrate.infra.clock import Clock, SystemClock

__all__ = [
    "SUPPLIER_SPECS",
    "SupplierSpec",
    "approval_is_current",
    "persona_seed_for",
    "seed_suppliers",
]

# Two years forward for a live approval, forty-five days back for the lapsed one.
# Both are relative to the clock so the invariant "exactly one supplier's
# approval has lapsed" holds whenever the seeder runs.
APPROVAL_VALID_DAYS: Final = 730
APPROVAL_LAPSED_DAYS: Final = 45


@dataclass(frozen=True)
class SupplierSpec:
    """A supplier as the seed file describes it, before dates are resolved."""

    name: str
    email: str
    country: str
    persona: PersonaName
    is_approved: bool = True
    approval_lapsed: bool = False


# Twelve invented companies on the reserved ``.example`` TLD, so nothing here can
# reach a real mailbox even if the mail adapter is misconfigured. All seven
# personas appear; the five repeats are the ones a chase loop meets most often.
SUPPLIER_SPECS: Final[tuple[SupplierSpec, ...]] = (
    SupplierSpec(
        name="Meridian Generics Private Limited",
        email="quotes@meridian-generics.example",
        country="India",
        persona=PersonaName.COOPERATIVE,
    ),
    SupplierSpec(
        name="Nordwind Arzneimittel GmbH",
        email="export@nordwind-arzneimittel.example",
        country="Germany",
        persona=PersonaName.PARTIAL,
    ),
    SupplierSpec(
        name="Blue Nile Pharmaceutical Industries",
        email="sales@bluenile-pharma.example",
        country="Egypt",
        persona=PersonaName.SILENT,
    ),
    SupplierSpec(
        name="Zhenhai Sunrise Pharmaceutical Company",
        email="intl@zhenhai-sunrise.example",
        country="China",
        persona=PersonaName.EVASIVE_ON_PRICE,
    ),
    SupplierSpec(
        name="Rift Valley Medical Supplies Limited",
        email="tenders@riftvalley-medical.example",
        country="Kenya",
        persona=PersonaName.MISUNDERSTANDS,
    ),
    SupplierSpec(
        name="Amazonia Farmaceutica Ltda",
        email="comercial@amazonia-farma.example",
        country="Brazil",
        persona=PersonaName.CONTRADICTORY,
    ),
    SupplierSpec(
        name="Anatolia Ilac Sanayi AS",
        email="ihracat@anatolia-ilac.example",
        country="Turkiye",
        persona=PersonaName.VERBOSE,
    ),
    SupplierSpec(
        name="Padma Laboratories Limited",
        email="export@padma-labs.example",
        country="Bangladesh",
        persona=PersonaName.COOPERATIVE,
    ),
    SupplierSpec(
        name="Cape Point Pharmaceuticals Pty Limited",
        email="quotes@capepoint-pharma.example",
        country="South Africa",
        persona=PersonaName.PARTIAL,
    ),
    SupplierSpec(
        name="Deltahaven Pharma BV",
        email="orders@deltahaven-pharma.example",
        country="Netherlands",
        persona=PersonaName.EVASIVE_ON_PRICE,
        # Not approved: the supplier has never cleared qualification.
        is_approved=False,
    ),
    SupplierSpec(
        name="Selat Jaya Pharmaceutical",
        email="ekspor@selatjaya-pharma.example",
        country="Indonesia",
        persona=PersonaName.SILENT,
        # Not approved, and a silent one: the demo needs a case where the
        # blocking risk finding lands before any reply could have arrived.
        is_approved=False,
    ),
    SupplierSpec(
        name="Levant Medical Trading Company",
        email="info@levant-medical.example",
        country="Jordan",
        persona=PersonaName.VERBOSE,
        # Approved once, but the certificate expired. This is the second limb of
        # SUPPLIER_NOT_APPROVED and the one a naive implementation forgets.
        approval_lapsed=True,
    ),
)


def persona_seed_for(name: str) -> int:
    """A fixed persona seed for ``name``.

    Derived from the name with blake2b rather than :func:`hash`, which is salted
    per process: a persona seed that changed between runs would make every
    recorded conversation unreplayable.
    """
    digest = hashlib.blake2b(name.encode(), digest_size=4).digest()
    return int.from_bytes(digest, "big") % (2**31 - 1) + 1


def approval_is_current(supplier: Supplier, on_date: date) -> bool:
    """Whether ``supplier`` passes the spec §8.1 approval check on ``on_date``.

    Two limbs, matching the rule text exactly: the flag must be set, and
    ``approved_until`` — when present — must not be in the past. A ``NULL``
    ``approved_until`` means "no expiry recorded", which is not the same as
    expired.

    This helper lives here rather than in ``decision/risk/`` because it takes an
    ORM object, and the risk layer is forbidden from importing one. Wave 3's rule
    reads the same two fields off the pure state instead; this is the seeder's
    statement of the invariant it maintains.
    """
    if not supplier.is_approved:
        return False
    return supplier.approved_until is None or supplier.approved_until >= on_date


def seed_suppliers(session: Session, *, clock: Clock | None = None) -> int:
    """Insert any of the twelve suppliers that are missing. Idempotent.

    Keyed on email, which is the identifier the inbound mail adapter will match
    replies against. Returns the number of rows written.
    """
    today = (clock or SystemClock()).now().date()
    valid_until = today + timedelta(days=APPROVAL_VALID_DAYS)
    lapsed_on = today - timedelta(days=APPROVAL_LAPSED_DAYS)

    existing = set(session.execute(select(Supplier.email)).scalars())

    inserted = 0
    for spec in SUPPLIER_SPECS:
        if spec.email in existing:
            continue
        existing.add(spec.email)
        session.add(
            Supplier(
                name=spec.name,
                email=spec.email,
                country=spec.country,
                is_approved=spec.is_approved,
                approved_until=lapsed_on if spec.approval_lapsed else valid_until,
                persona=spec.persona.value,
                persona_seed=persona_seed_for(spec.name),
            )
        )
        inserted += 1

    session.flush()
    return inserted

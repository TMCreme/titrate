"""``python -m titrate.domain.seed`` — the entrypoint ``make seed`` invokes.

One transaction for the whole pass. A half-seeded catalogue with no price history
would leave the risk engine quietly unable to fire, which is worse than a
database that is obviously empty, so the three steps commit together or not at
all.

Wall time is correct here: this is production seeding, and ``approved_until``
should be measured from the real calendar. Demo runs that need virtual approval
dates call :func:`titrate.domain.seed.seed_all` with a ``VirtualClock`` instead.
"""

from __future__ import annotations

import sys

from titrate.domain.seed import seed_all
from titrate.infra.clock import SystemClock
from titrate.infra.config import get_settings
from titrate.infra.db import redact_url, session_scope


def main() -> int:
    settings = get_settings()
    print(f"seed: {redact_url(settings.database.url)}")

    with session_scope() as session:
        outcome = seed_all(session, clock=SystemClock())

    print(
        f"seed: catalogue     {outcome.products_inserted} inserted, "
        f"{outcome.products_skipped} already present"
    )
    print(f"seed: price history {outcome.price_observations_inserted} observations inserted")
    print(f"seed: suppliers     {outcome.suppliers_inserted} inserted")
    if outcome.changed_nothing:
        print("seed: nothing to do — the database was already seeded")
    return 0


if __name__ == "__main__":
    sys.exit(main())

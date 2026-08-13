"""baseline: empty schema with the pg_trgm extension

No tables. This revision exists so every later migration has a stable root, and
so the one thing that must exist *before* any table does — the ``pg_trgm``
extension — is installed on a fresh database.

``pg_trgm`` backs the trigram GIN index on ``catalogue_product.inn_normalised``
that the fuzzy tier of the matching cascade (spec §7.2) searches. Creating an
extension is a database-level privilege, so it belongs in the baseline rather
than in whichever later migration first happens to need an index.

Revision ID: 0001_baseline
Revises:
Create Date: 2026-08-13

"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "0001_baseline"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS pg_trgm")


def downgrade() -> None:
    op.execute("DROP EXTENSION IF EXISTS pg_trgm")

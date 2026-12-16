"""Ingest/review: remember the status before unlist and the curator decision.

Revision ID: 0002
Revises: 0001
Create Date: 2026-12-10 23:00:00
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002"
down_revision: str | None = "0001"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    """Add review and unlist bookkeeping columns to ``adapters``."""
    op.add_column("adapters", sa.Column("pre_unlist_status", sa.Text(), nullable=True))
    op.add_column("adapters", sa.Column("reviewed_by", sa.Uuid(), nullable=True))
    op.add_column("adapters", sa.Column("reviewed_at", sa.DateTime(timezone=True), nullable=True))
    op.add_column("adapters", sa.Column("review_note", sa.String(length=500), nullable=True))
    op.create_foreign_key(op.f("fk_adapters_reviewed_by_users"), "adapters", "users", ["reviewed_by"], ["id"])


def downgrade() -> None:
    """Drop the columns added in :func:`upgrade`."""
    op.drop_constraint(op.f("fk_adapters_reviewed_by_users"), "adapters", type_="foreignkey")
    op.drop_column("adapters", "review_note")
    op.drop_column("adapters", "reviewed_at")
    op.drop_column("adapters", "reviewed_by")
    op.drop_column("adapters", "pre_unlist_status")

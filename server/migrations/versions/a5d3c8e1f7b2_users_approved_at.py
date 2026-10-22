"""users approved_at

A self-service sign-up now waits for an admin to approve it before it can log in.
``approved_at`` records when that happened, and NULL means still waiting. Every account that
exists already is approved as of when it was created, so nobody is locked out by the upgrade.

Revision ID: a5d3c8e1f7b2
Revises: 4d2e8f1a6b30
Create Date: 2026-10-22
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "a5d3c8e1f7b2"
down_revision: str | None = "4d2e8f1a6b30"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("users", sa.Column("approved_at", sa.DateTime(timezone=True), nullable=True))
    op.execute("UPDATE users SET approved_at = created_at")


def downgrade() -> None:
    op.drop_column("users", "approved_at")

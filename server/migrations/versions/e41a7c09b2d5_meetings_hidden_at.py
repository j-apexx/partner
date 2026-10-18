"""meetings hidden_at

When a user deletes a session from the desktop client, the meeting is hidden from them rather
than destroyed, so an admin can still read it in the dashboard. ``hidden_at`` records when.
Only an admin's delete removes the row.

Revision ID: e41a7c09b2d5
Revises: 5c822920171e
Create Date: 2026-10-18
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "e41a7c09b2d5"
down_revision: str | None = "5c822920171e"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("meetings", sa.Column("hidden_at", sa.DateTime(timezone=True), nullable=True))


def downgrade() -> None:
    op.drop_column("meetings", "hidden_at")

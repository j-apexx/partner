"""asks question

The candidate can type a question in the session window, sent in place of "What should I
say?". ``question`` records it; null means the ask key was pressed.

Revision ID: 7a3f2c1d9e40
Revises: e41a7c09b2d5
Create Date: 2026-10-19
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "7a3f2c1d9e40"
down_revision: str | None = "e41a7c09b2d5"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column("asks", sa.Column("question", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("asks", "question")

"""users plan

Every account has a plan -- free, pro or max -- and starts on free, existing accounts included.
Only an admin changes it.

Revision ID: b8e4f2a19c57
Revises: a5d3c8e1f7b2
Create Date: 2026-10-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "b8e4f2a19c57"
down_revision: str | None = "a5d3c8e1f7b2"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.add_column(
        "users",
        sa.Column("plan", sa.Text(), server_default=sa.text("'free'"), nullable=False),
    )
    op.create_check_constraint(op.f("users_plan_check"), "users", "plan IN ('free', 'pro', 'max')")


def downgrade() -> None:
    op.drop_constraint(op.f("users_plan_check"), "users", type_="check")
    op.drop_column("users", "plan")

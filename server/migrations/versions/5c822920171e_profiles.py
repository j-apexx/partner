"""profiles

Saved role prompts for the desktop client, one set per account, and a copy on each meeting of
the profile it was started with. The copy is what a past session shows: a profile edited or
deleted later must not change what the session was run with, so ``meetings.profile_id`` is SET
NULL and the title and content are stored alongside it.

Revision ID: 5c822920171e
Revises: c3d91f4a7e22
Create Date: 2026-10-18
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "5c822920171e"
down_revision: str | None = "c3d91f4a7e22"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "profiles",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column(
            "created_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column(
            "updated_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.CheckConstraint(
            "char_length(content) BETWEEN 1 AND 20000", name=op.f("profiles_content_len_check")
        ),
        sa.CheckConstraint(
            "char_length(title) BETWEEN 1 AND 120", name=op.f("profiles_title_len_check")
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("profiles_user_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("profiles_pkey")),
    )
    op.create_index(
        "profiles_user_id_updated_at_idx",
        "profiles",
        ["user_id", sa.literal_column("updated_at DESC")],
        unique=False,
    )
    op.add_column("meetings", sa.Column("profile_id", sa.UUID(), nullable=True))
    op.add_column("meetings", sa.Column("profile_title", sa.Text(), nullable=True))
    op.add_column("meetings", sa.Column("profile_content", sa.Text(), nullable=True))
    op.create_foreign_key(
        op.f("meetings_profile_id_fkey"),
        "meetings",
        "profiles",
        ["profile_id"],
        ["id"],
        ondelete="SET NULL",
    )


def downgrade() -> None:
    op.drop_constraint(op.f("meetings_profile_id_fkey"), "meetings", type_="foreignkey")
    op.drop_column("meetings", "profile_content")
    op.drop_column("meetings", "profile_title")
    op.drop_column("meetings", "profile_id")
    op.drop_index("profiles_user_id_updated_at_idx", table_name="profiles")
    op.drop_table("profiles")

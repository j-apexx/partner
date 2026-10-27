"""prompt sets

A Pro or Max account's own output contracts: a tag name and the two prompts that replace the
server's ``answer_output_contract`` and ``answer_quick_output_contract`` for a session started
with the set. Per account, CASCADE on the user, like profiles.

Revision ID: d2a7c4e9f031
Revises: b8e4f2a19c57
Create Date: 2026-10-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "d2a7c4e9f031"
down_revision: str | None = "b8e4f2a19c57"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "prompt_sets",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("tag", sa.Text(), nullable=False),
        sa.Column("answer_contract", sa.Text(), nullable=False),
        sa.Column("quick_contract", sa.Text(), nullable=False),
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
            "char_length(tag) BETWEEN 1 AND 80", name=op.f("prompt_sets_tag_len_check")
        ),
        sa.CheckConstraint(
            "char_length(answer_contract) BETWEEN 1 AND 20000",
            name=op.f("prompt_sets_answer_contract_len_check"),
        ),
        sa.CheckConstraint(
            "char_length(quick_contract) BETWEEN 1 AND 20000",
            name=op.f("prompt_sets_quick_contract_len_check"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("prompt_sets_user_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("prompt_sets_pkey")),
    )
    op.create_index(
        "prompt_sets_user_id_updated_at_idx",
        "prompt_sets",
        ["user_id", sa.literal_column("updated_at DESC")],
        unique=False,
    )


def downgrade() -> None:
    op.drop_index("prompt_sets_user_id_updated_at_idx", table_name="prompt_sets")
    op.drop_table("prompt_sets")

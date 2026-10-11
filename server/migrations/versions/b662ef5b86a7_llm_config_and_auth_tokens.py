"""llm config and auth tokens

Two tables and one column, for configuration that can change without a restart.

``llm_config`` is a single row (``CHECK (id = 1)``) holding an *override map* over the
environment: a field absent from ``overrides`` inherits whatever ``MS_*`` or the code default
said. ``api_keys`` is separate and plaintext, so exactly one column in this schema is a
credential -- see ``store/models.py`` for what that costs and why it is still the shape chosen.

``auth_tokens`` is the login flow's half: opaque bearer tokens, only their SHA-256 stored,
CASCADE from ``users`` because a token with no user authenticates nobody.

``answer_stages.key_fingerprint`` records *which* of a provider's keys answered, now that there
can be several in rotation (see ``keypool.py``). A fingerprint, never a key.

Revision ID: b662ef5b86a7
Revises: ffd57fb52398
Create Date: 2026-10-11
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "b662ef5b86a7"
down_revision: str | None = "ffd57fb52398"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "auth_tokens",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("token_hash", sa.Text(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("expires_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("last_used_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "expires_at > created_at", name=op.f("auth_tokens_expiry_after_creation_check")
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("auth_tokens_user_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("auth_tokens_pkey")),
        sa.UniqueConstraint("token_hash", name=op.f("auth_tokens_token_hash_key")),
    )
    op.create_index("auth_tokens_user_id_idx", "auth_tokens", ["user_id"], unique=False)
    op.create_table(
        "llm_config",
        sa.Column("id", sa.SmallInteger(), server_default=sa.text("1"), nullable=False),
        sa.Column(
            "overrides",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column(
            "api_keys",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_by", sa.UUID(), nullable=True),
        sa.CheckConstraint(
            "jsonb_typeof(api_keys) = 'object'", name=op.f("llm_config_api_keys_object_check")
        ),
        sa.CheckConstraint(
            "jsonb_typeof(overrides) = 'object'", name=op.f("llm_config_overrides_object_check")
        ),
        sa.CheckConstraint("id = 1", name=op.f("llm_config_singleton_check")),
        sa.ForeignKeyConstraint(
            ["updated_by"],
            ["users.id"],
            name=op.f("llm_config_updated_by_fkey"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("llm_config_pkey")),
    )
    op.add_column("answer_stages", sa.Column("key_fingerprint", sa.Text(), nullable=True))


def downgrade() -> None:
    op.drop_column("answer_stages", "key_fingerprint")
    op.drop_table("llm_config")
    op.drop_index("auth_tokens_user_id_idx", table_name="auth_tokens")
    op.drop_table("auth_tokens")

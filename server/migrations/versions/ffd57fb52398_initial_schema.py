"""initial schema

The durable half of persistence: users, meetings and their connections, the transcript
snapshot, the lines the pipeline discarded, and asks with their two answer stages.

Note the two identities. ``meetings`` is keyed by the ``session_id`` the *client* mints once per
process and re-sends on every reconnect, so a meeting spans many WebSockets; ``connections`` is
one socket. ``transcript_turns`` is ordered by ``turn_no``, a monotonic per-meeting append
counter allocated by Redis -- never by ``start_s``, which is an offset into one source's own
audio timeline and collides after a ``source_restart``. See ``store/models.py`` for the full
reasoning; this file is generated from it.

Requires PostgreSQL 13+ for ``gen_random_uuid()`` in core.

Revision ID: ffd57fb52398
Revises:
Create Date: 2026-10-11
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "ffd57fb52398"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "users",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("email", sa.Text(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("password_hash", sa.Text(), nullable=False),
        sa.Column("role", sa.Text(), server_default=sa.text("'user'"), nullable=False),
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
        sa.CheckConstraint("role IN ('admin', 'user')", name=op.f("users_role_check")),
        sa.CheckConstraint("email = lower(email)", name=op.f("users_email_lower_check")),
        sa.PrimaryKeyConstraint("id", name=op.f("users_pkey")),
        sa.UniqueConstraint("email", name=op.f("users_email_key")),
    )
    op.create_table(
        "meetings",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("client_session_id", sa.String(length=200), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=True),
        sa.Column("turn_count", sa.BigInteger(), server_default=sa.text("0"), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "char_length(client_session_id) BETWEEN 1 AND 200",
            name=op.f("meetings_client_session_id_len_check"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("meetings_user_id_fkey"), ondelete="SET NULL"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("meetings_pkey")),
        sa.UniqueConstraint("client_session_id", name=op.f("meetings_client_session_id_key")),
    )
    op.create_index(
        "meetings_user_id_started_at_idx",
        "meetings",
        ["user_id", sa.literal_column("started_at DESC")],
        unique=False,
    )
    op.create_table(
        "connections",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("meeting_id", sa.UUID(), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("t0_epoch_ms", sa.BigInteger(), nullable=True),
        sa.Column("client", sa.Text(), nullable=True),
        sa.Column("language", sa.Text(), nullable=True),
        sa.Column(
            "sources",
            postgresql.ARRAY(sa.SmallInteger()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("whisper_model", sa.Text(), nullable=True),
        sa.Column("whisper_device", sa.Text(), nullable=True),
        sa.Column("whisper_compute_type", sa.Text(), nullable=True),
        sa.Column("close_reason", sa.Text(), nullable=True),
        sa.CheckConstraint("seq >= 1", name=op.f("connections_seq_positive_check")),
        sa.ForeignKeyConstraint(
            ["meeting_id"],
            ["meetings.id"],
            name=op.f("connections_meeting_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("connections_pkey")),
        sa.UniqueConstraint("meeting_id", "seq", name=op.f("connections_meeting_id_seq_key")),
    )
    op.create_index(
        "connections_meeting_id_started_at_idx",
        "connections",
        ["meeting_id", "started_at"],
        unique=False,
    )
    op.create_table(
        "asks",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("meeting_id", sa.UUID(), nullable=False),
        sa.Column("connection_id", sa.UUID(), nullable=True),
        sa.Column("client_ask_id", sa.Text(), nullable=False),
        sa.Column("role_prompt", sa.Text(), nullable=False),
        sa.Column("transcript", sa.Text(), nullable=False),
        sa.Column("transcript_source", sa.Text(), nullable=False),
        sa.Column("transcript_turns", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("transcript_first_turn_no", sa.BigInteger(), nullable=True),
        sa.Column("transcript_last_turn_no", sa.BigInteger(), nullable=True),
        sa.Column(
            "transcript_omitted", sa.Boolean(), server_default=sa.text("false"), nullable=False
        ),
        sa.Column(
            "partials",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'[]'::jsonb"),
            nullable=False,
        ),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("end_reason", sa.Text(), nullable=False),
        sa.Column("quick_only", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.CheckConstraint(
            "transcript_source IN ('server', 'client', 'empty')",
            name=op.f("asks_transcript_source_check"),
        ),
        sa.CheckConstraint(
            "transcript_first_turn_no IS NULL OR transcript_last_turn_no >= transcript_first_turn_no",
            name=op.f("asks_turn_range_check"),
        ),
        sa.ForeignKeyConstraint(
            ["connection_id"],
            ["connections.id"],
            name=op.f("asks_connection_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["meeting_id"], ["meetings.id"], name=op.f("asks_meeting_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("asks_pkey")),
    )
    op.create_index("asks_client_ask_id_idx", "asks", ["client_ask_id"], unique=False)
    op.create_index(
        "asks_meeting_id_started_at_idx",
        "asks",
        ["meeting_id", sa.literal_column("started_at DESC")],
        unique=False,
    )
    op.create_table(
        "discarded_turns",
        sa.Column("id", sa.BigInteger(), autoincrement=True, nullable=False),
        sa.Column("meeting_id", sa.UUID(), nullable=False),
        sa.Column("connection_id", sa.UUID(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("source", sa.SmallInteger(), nullable=False),
        sa.Column("text", sa.Text(), nullable=True),
        sa.Column("start_s", sa.Double(), nullable=True),
        sa.Column("end_s", sa.Double(), nullable=True),
        sa.Column(
            "detail",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'::jsonb"),
            nullable=False,
        ),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "kind IN ('echo', 'hallucination', 'prompt_echo', 'overload')",
            name=op.f("discarded_turns_kind_check"),
        ),
        sa.ForeignKeyConstraint(
            ["connection_id"],
            ["connections.id"],
            name=op.f("discarded_turns_connection_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["meeting_id"],
            ["meetings.id"],
            name=op.f("discarded_turns_meeting_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("discarded_turns_pkey")),
    )
    op.create_index(
        "discarded_turns_meeting_id_at_idx", "discarded_turns", ["meeting_id", "at"], unique=False
    )
    op.create_table(
        "transcript_turns",
        sa.Column("meeting_id", sa.UUID(), nullable=False),
        sa.Column("turn_no", sa.BigInteger(), nullable=False),
        sa.Column("connection_id", sa.UUID(), nullable=True),
        sa.Column("source", sa.SmallInteger(), nullable=False),
        sa.Column("text", sa.Text(), nullable=False),
        sa.Column("start_s", sa.Double(), nullable=True),
        sa.Column("end_s", sa.Double(), nullable=True),
        sa.Column("seq", sa.Integer(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint(
            "char_length(text) > 0", name=op.f("transcript_turns_text_not_empty_check")
        ),
        sa.ForeignKeyConstraint(
            ["connection_id"],
            ["connections.id"],
            name=op.f("transcript_turns_connection_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.ForeignKeyConstraint(
            ["meeting_id"],
            ["meetings.id"],
            name=op.f("transcript_turns_meeting_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("meeting_id", "turn_no", name=op.f("transcript_turns_pkey")),
    )
    op.create_index(
        "transcript_turns_connection_id_idx", "transcript_turns", ["connection_id"], unique=False
    )
    op.create_table(
        "answer_stages",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("ask_id", sa.UUID(), nullable=False),
        sa.Column("stage", sa.Text(), nullable=False),
        sa.Column("provider", sa.Text(), nullable=True),
        sa.Column("model", sa.Text(), nullable=True),
        sa.Column("system_prompt", sa.Text(), nullable=False),
        sa.Column("context_chars", sa.Integer(), nullable=True),
        sa.Column("text", sa.Text(), server_default=sa.text("''"), nullable=False),
        sa.Column("produced_chars", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("received_chars", sa.Integer(), nullable=True),
        sa.Column("finish_reason", sa.Text(), nullable=True),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("verdict", sa.Boolean(), nullable=True),
        sa.Column("clean", sa.Boolean(), nullable=True),
        sa.Column("shown", sa.Boolean(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("first_token_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("ended_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "stage = 'quick' OR (verdict IS NULL AND clean IS NULL AND received_chars IS NULL AND context_chars IS NULL)",
            name=op.f("answer_stages_quick_only_columns_check"),
        ),
        sa.CheckConstraint("stage IN ('quick', 'primary')", name=op.f("answer_stages_stage_check")),
        sa.ForeignKeyConstraint(
            ["ask_id"], ["asks.id"], name=op.f("answer_stages_ask_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("answer_stages_pkey")),
        sa.UniqueConstraint("ask_id", "stage", name=op.f("answer_stages_ask_id_stage_key")),
    )


def downgrade() -> None:
    op.drop_table("answer_stages")
    op.drop_index("transcript_turns_connection_id_idx", table_name="transcript_turns")
    op.drop_table("transcript_turns")
    op.drop_index("discarded_turns_meeting_id_at_idx", table_name="discarded_turns")
    op.drop_table("discarded_turns")
    op.drop_index("asks_meeting_id_started_at_idx", table_name="asks")
    op.drop_index("asks_client_ask_id_idx", table_name="asks")
    op.drop_table("asks")
    op.drop_index("connections_meeting_id_started_at_idx", table_name="connections")
    op.drop_table("connections")
    op.drop_index("meetings_user_id_started_at_idx", table_name="meetings")
    op.drop_table("meetings")
    op.drop_table("users")

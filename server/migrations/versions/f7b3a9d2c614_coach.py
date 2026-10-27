"""interview coach and prompt set history

Three tables:
- ``coach_runs``: one Interview Coach run, with everything it was given copied in and everything
  it produced in one JSONB document.
- ``coach_events``: a run's activity log, in order, for the live view and for reconnects.
- ``prompt_set_versions``: every saved state of a prompt set, so any change can be rolled back.

Revision ID: f7b3a9d2c614
Revises: d2a7c4e9f031
Create Date: 2026-10-27
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "f7b3a9d2c614"
down_revision: str | None = "d2a7c4e9f031"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

STATUSES = (
    "queued",
    "running",
    "waiting",
    "paused",
    "completed",
    "failed",
    "cancelled",
    "interrupted",
)


def _now() -> sa.TextClause:
    return sa.text("now()")


def upgrade() -> None:
    op.create_table(
        "coach_runs",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("prompt_set_id", sa.UUID(), nullable=True),
        sa.Column("prompt_set_tag", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'queued'"), nullable=False),
        sa.Column("phase", sa.Text(), server_default=sa.text("'intake'"), nullable=False),
        sa.Column("profile_title", sa.Text(), nullable=False),
        sa.Column("profile_content", sa.Text(), nullable=False),
        sa.Column("transcript", sa.Text(), nullable=False),
        sa.Column("baseline_answer_contract", sa.Text(), nullable=False),
        sa.Column("baseline_quick_contract", sa.Text(), nullable=False),
        sa.Column(
            "options",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "state",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column(
            "usage",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("error", sa.Text(), nullable=True),
        sa.Column("applied_version_id", sa.UUID(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=_now(), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), server_default=_now(), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=True),
        sa.CheckConstraint(
            "status IN (" + ", ".join(f"'{s}'" for s in STATUSES) + ")",
            name=op.f("coach_runs_status_check"),
        ),
        sa.ForeignKeyConstraint(
            ["user_id"], ["users.id"], name=op.f("coach_runs_user_id_fkey"), ondelete="CASCADE"
        ),
        sa.ForeignKeyConstraint(
            ["prompt_set_id"],
            ["prompt_sets.id"],
            name=op.f("coach_runs_prompt_set_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("coach_runs_pkey")),
    )
    op.create_index(
        "coach_runs_user_id_created_at_idx",
        "coach_runs",
        ["user_id", sa.literal_column("created_at DESC")],
        unique=False,
    )

    op.create_table(
        "coach_events",
        sa.Column("run_id", sa.UUID(), nullable=False),
        sa.Column("seq", sa.Integer(), nullable=False),
        sa.Column("type", sa.Text(), nullable=False),
        sa.Column(
            "payload",
            postgresql.JSONB(astext_type=sa.Text()),
            server_default=sa.text("'{}'"),
            nullable=False,
        ),
        sa.Column("at", sa.DateTime(timezone=True), server_default=_now(), nullable=False),
        sa.ForeignKeyConstraint(
            ["run_id"], ["coach_runs.id"], name=op.f("coach_events_run_id_fkey"), ondelete="CASCADE"
        ),
        sa.PrimaryKeyConstraint("run_id", "seq", name=op.f("coach_events_pkey")),
    )

    op.create_table(
        "prompt_set_versions",
        sa.Column("id", sa.UUID(), server_default=sa.text("gen_random_uuid()"), nullable=False),
        sa.Column("prompt_set_id", sa.UUID(), nullable=False),
        sa.Column("user_id", sa.UUID(), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("tag", sa.Text(), nullable=False),
        sa.Column("answer_contract", sa.Text(), nullable=False),
        sa.Column("quick_contract", sa.Text(), nullable=False),
        sa.Column("source", sa.Text(), nullable=False),
        sa.Column("coach_run_id", sa.UUID(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=_now(), nullable=False),
        sa.CheckConstraint(
            "source IN ('initial', 'manual', 'coach', 'restore')",
            name=op.f("prompt_set_versions_source_check"),
        ),
        sa.ForeignKeyConstraint(
            ["prompt_set_id"],
            ["prompt_sets.id"],
            name=op.f("prompt_set_versions_prompt_set_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["user_id"],
            ["users.id"],
            name=op.f("prompt_set_versions_user_id_fkey"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["coach_run_id"],
            ["coach_runs.id"],
            name=op.f("prompt_set_versions_coach_run_id_fkey"),
            ondelete="SET NULL",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("prompt_set_versions_pkey")),
        sa.UniqueConstraint(
            "prompt_set_id",
            "version_no",
            name=op.f("prompt_set_versions_prompt_set_id_version_no_key"),
        ),
    )


def downgrade() -> None:
    op.drop_table("prompt_set_versions")
    op.drop_table("coach_events")
    op.drop_index("coach_runs_user_id_created_at_idx", table_name="coach_runs")
    op.drop_table("coach_runs")

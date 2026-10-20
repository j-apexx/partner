"""fallback answers, error messages, audio health

Three additions from a real interview where the answer provider was slow and then failing,
and the client was losing audio, with nothing on record to say either:

* ``answer_stages.stage`` admits ``fallback``, the fallback answer's request, with
  ``fallback_why`` saying why it was started;
* ``answer_stages.error_message`` keeps the provider's own words next to ``error_code``;
* ``connections.audio`` keeps, per source, how much audio arrived against wall time.

Revision ID: 4d2e8f1a6b30
Revises: 9c4e1b7d2a63
Create Date: 2026-10-20
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "4d2e8f1a6b30"
down_revision: str | None = "9c4e1b7d2a63"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STAGE = "answer_stages_stage_check"


def upgrade() -> None:
    op.add_column("answer_stages", sa.Column("error_message", sa.Text(), nullable=True))
    op.add_column("answer_stages", sa.Column("fallback_why", sa.Text(), nullable=True))
    op.add_column(
        "connections",
        sa.Column("audio", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
    )
    op.drop_constraint(op.f(_STAGE), "answer_stages", type_="check")
    op.create_check_constraint(
        op.f(_STAGE), "answer_stages", "stage IN ('quick', 'primary', 'screen', 'fallback')"
    )


def downgrade() -> None:
    op.execute("DELETE FROM answer_stages WHERE stage = 'fallback'")
    op.drop_constraint(op.f(_STAGE), "answer_stages", type_="check")
    op.create_check_constraint(
        op.f(_STAGE), "answer_stages", "stage IN ('quick', 'primary', 'screen')"
    )
    op.drop_column("connections", "audio")
    op.drop_column("answer_stages", "fallback_why")
    op.drop_column("answer_stages", "error_message")

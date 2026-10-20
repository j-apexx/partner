"""answer stages screen

Every ask from the desktop client can come with a screenshot, which a vision model reads into
text for the answer proper. That reading is recorded as a third stage, ``screen``, so both
stage checks have to admit it -- and it may carry ``context_chars``, as the pre-answer does,
when it is sent the end of the transcript along with the image.

Revision ID: 9c4e1b7d2a63
Revises: 7a3f2c1d9e40
Create Date: 2026-10-20
"""

from __future__ import annotations

from collections.abc import Sequence

from alembic import op

revision: str = "9c4e1b7d2a63"
down_revision: str | None = "7a3f2c1d9e40"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_STAGE = "answer_stages_stage_check"
_QUICK_ONLY = "answer_stages_quick_only_columns_check"


def upgrade() -> None:
    op.drop_constraint(op.f(_STAGE), "answer_stages", type_="check")
    op.create_check_constraint(
        op.f(_STAGE), "answer_stages", "stage IN ('quick', 'primary', 'screen')"
    )
    op.drop_constraint(op.f(_QUICK_ONLY), "answer_stages", type_="check")
    op.create_check_constraint(
        op.f(_QUICK_ONLY),
        "answer_stages",
        "stage = 'quick' OR (verdict IS NULL AND clean IS NULL "
        "AND received_chars IS NULL AND (context_chars IS NULL OR stage = 'screen'))",
    )


def downgrade() -> None:
    op.execute("DELETE FROM answer_stages WHERE stage = 'screen'")
    op.drop_constraint(op.f(_QUICK_ONLY), "answer_stages", type_="check")
    op.create_check_constraint(
        op.f(_QUICK_ONLY),
        "answer_stages",
        "stage = 'quick' OR (verdict IS NULL AND clean IS NULL "
        "AND received_chars IS NULL AND context_chars IS NULL)",
    )
    op.drop_constraint(op.f(_STAGE), "answer_stages", type_="check")
    op.create_check_constraint(op.f(_STAGE), "answer_stages", "stage IN ('quick', 'primary')")

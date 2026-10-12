"""meetings started_at index

One index, for the dashboard's sessions list: every meeting, newest first, one page at a time.

``meetings_user_id_started_at_idx`` cannot serve that query -- a composite leading with
``user_id`` is no use to a scan that does not filter on one -- so without this, paging sorts the
whole table once per page. DESC to match the ordering, which is also what makes the keyset
cursor (``(started_at, id) < (...)``) an index condition rather than a filter.

Revision ID: c3d91f4a7e22
Revises: b662ef5b86a7
Create Date: 2026-10-12
"""

from __future__ import annotations

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "c3d91f4a7e22"
down_revision: str | None = "b662ef5b86a7"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_index(
        "meetings_started_at_idx", "meetings", [sa.text("started_at DESC")], unique=False
    )


def downgrade() -> None:
    op.drop_index("meetings_started_at_idx", table_name="meetings")

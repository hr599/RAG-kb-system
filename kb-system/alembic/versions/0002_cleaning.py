"""cleaning（数据清洗环节）

Revision ID: 0002
Revises: 0001
Create Date: 2026-07-09

数据清洗环节（插入 M2 解析管线 B 点）：
    - documents 加 cleaning_flags（位标记清洗动作）
    - chunks 加 dedup_key / is_duplicate（chunk 级 MinHash 近似去重）
    - 新建 cleaning_discards 表（清洗丢弃件，与 parse_failures 解耦）
"""

from __future__ import annotations

import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

from alembic import op

# revision identifiers, used by Alembic.
revision = "0002"
down_revision = "0001"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── documents 加清洗标志位 ──────────────────────────────────────
    op.add_column(
        "documents",
        sa.Column("cleaning_flags", sa.SmallInteger(), server_default=sa.text("0"), nullable=False),
    )

    # ── chunks 加近似去重字段 ────────────────────────────────────────
    op.add_column("chunks", sa.Column("dedup_key", sa.String(length=32), nullable=True))
    op.add_column(
        "chunks",
        sa.Column("is_duplicate", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )

    # ── cleaning_discards 表（清洗丢弃件，与 parse_failures 解耦）────
    op.create_table(
        "cleaning_discards",
        sa.Column("doc_id", postgresql.UUID(as_uuid=True), nullable=False),
        sa.Column("discard_reason", sa.Text(), nullable=False),
        sa.Column("detail", sa.Text(), nullable=True),
        sa.Column(
            "detected_at",
            sa.DateTime(timezone=True),
            server_default=sa.text("now()"),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(["doc_id"], ["documents.doc_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("doc_id"),
    )


def downgrade() -> None:
    op.drop_table("cleaning_discards")
    op.drop_column("chunks", "is_duplicate")
    op.drop_column("chunks", "dedup_key")
    op.drop_column("documents", "cleaning_flags")

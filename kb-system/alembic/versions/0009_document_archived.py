"""documents.archived_at（软删除/下架标记）

Revision ID: 0009
Revises: 0008
Create Date: 2026-07-15

软删除文档的时间戳标记。区分 is_current=false 的两种来源：
  - 版本候选（先索引后切 §6.5.5）：archived_at IS NULL，管线中或刚完成
  - 软删除/已下架：archived_at IS NOT NULL，用户主动下架（可恢复）

软删除只翻 is_current=False + 置 archived_at，不下架向量（查询期 L3 的 is_current
检查会让其从检索消失）。恢复只翻回 is_current=True + 清 archived_at，向量一直在，
无需重新索引。硬删除才彻底清 PG + 向量 + MinIO。

archived_at nullable：存量文档（包括版本候选）全为 NULL（未下架）。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0009"
down_revision = "0008"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("archived_at", sa.DateTime(timezone=True), nullable=True),
    )


def downgrade() -> None:
    op.drop_column("documents", "archived_at")

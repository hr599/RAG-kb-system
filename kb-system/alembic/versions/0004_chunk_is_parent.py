"""chunk is_parent（索引口径物化）

Revision ID: 0004
Revises: 0003
Create Date: 2026-07-10

给 chunks 加 is_parent 布尔列（progress.md §7.5 H2）。

背景：parent-child 设计里「命中 child、回填 parent」，故 section parent 只回填、不进索引。
区分方式原可查询时算（chunk_id NOT IN (SELECT parent_chunk_id ...)），但索引写入 / 夜间
对账 / M4 检索都要反复算这个反连接子查询。切分时其实已知哪些 seq 被引为 parent，直接
物化成列，chunk_one 写入时标记。

索引口径：indexable = NOT is_parent AND NOT is_duplicate AND chunk_type != 'figure'
（叠加 doc.is_current、indexed_at IS NULL）。

backfill：存量 chunks 按 parent_chunk_id 自引用回填——被任一行指为 parent 的 chunk 标 true。
（本迁移后仍会全量重切，backfill 主要保证迁移自洽、可独立回滚。）
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0004"
down_revision = "0003"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "chunks",
        sa.Column("is_parent", sa.Boolean(), server_default=sa.text("false"), nullable=False),
    )
    # backfill：被任一 child 的 parent_chunk_id 指向的 chunk 即 parent
    op.execute(
        """
        UPDATE chunks SET is_parent = true
        WHERE chunk_id IN (
            SELECT DISTINCT parent_chunk_id FROM chunks WHERE parent_chunk_id IS NOT NULL
        )
        """
    )
    # 索引扫描口径高频过滤 is_parent / is_duplicate，加部分索引加速可索引集拉取
    op.create_index(
        "ix_chunks_indexable",
        "chunks",
        ["doc_id"],
        postgresql_where=sa.text("is_parent = false AND is_duplicate = false"),
    )


def downgrade() -> None:
    op.drop_index("ix_chunks_indexable", table_name="chunks")
    op.drop_column("chunks", "is_parent")

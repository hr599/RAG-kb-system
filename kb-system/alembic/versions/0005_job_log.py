"""job_log（对账/运维 job 历史记录）

Revision ID: 0005
Revises: 0004
Create Date: 2026-07-12

建 job_log 表（progress §5.24 对账 job 化）。

背景：reconcile 是纯函数，原先只在 CLI 打印后丢弃，无历史/无可观测性。M3 DoD
要求"连续 3 天零差异"，但没有任何状态机/历史记录支撑这个判据。job_log 持久化
每次对账的三方计数 + 一致性 + detail，供：
  - 运维查历史趋势（Milvus compaction 滞后是否收敛）
  - "连续 N 天零差异" 的状态机判定（future：查最近 N 行 consistent=true）
  - 审计（谁/何时跑、结果如何）

不与 audit_log 合并：audit_log 是查询审计（query_text/answer_sha256/latency_ms），
字段语义完全不同；job_log 是运维 job 专用。两张表各自只追加、各自按生命周期归档。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "job_log",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        # reconcile / index_batch / acl_refresh / eval_gate（当前只 reconcile 写入）
        sa.Column("job_type", sa.Text(), nullable=False),
        sa.Column("started_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("finished_at", sa.DateTime(timezone=True), nullable=False),
        # ok / mismatch / error（对账专用三态；其他 job 类型可扩展）
        sa.Column("status", sa.Text(), nullable=False),
        # 对账三方计数（非对账 job 可留 0/NULL）
        sa.Column("pg_count", sa.Integer()),
        sa.Column("milvus_count", sa.Integer()),
        sa.Column("es_count", sa.Integer()),
        sa.Column("consistent", sa.Boolean()),
        sa.Column("milvus_tolerance", sa.Integer()),
        # 人类可读细节（不一致原因 / 错误信息摘要）
        sa.Column("detail", sa.Text()),
    )
    # 查历史趋势：按类型 + 时间倒序扫
    op.create_index(
        "ix_job_log_type_started",
        "job_log",
        ["job_type", "started_at"],
    )


def downgrade() -> None:
    op.drop_index("ix_job_log_type_started", table_name="job_log")
    op.drop_table("job_log")

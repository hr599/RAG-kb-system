"""feedback（用户反馈）+ audit_log.request_id 关联

Revision ID: 0006
Revises: 0005
Create Date: 2026-07-15

M9 §10.2 反馈闭环：
  - 给 audit_log 加 `request_id`（每请求唯一 uuid），使反馈能回链到该请求的全链路快照
    （query_text / retrieved_chunk_ids / answer_sha256），反馈本身不重复落 prompt/答案全文。
  - 建 `feedback` 表（👍/👎 + 差评根因 + 纠错 [n] + 备注），只追加（与 audit_log 一致）。

不与 audit_log 合并：audit_log 是"系统记录的请求审计"，feedback 是"用户主动给的评价"，
语义不同、生命周期不同（audit 合规留证 6 个月+，feedback 进月度评审→补 golden）。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0006"
down_revision = "0005"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # audit_log 加 request_id（nullable：存量行无此值）
    op.add_column("audit_log", sa.Column("request_id", sa.Uuid(), nullable=True))
    op.create_index("ix_audit_log_request_id", "audit_log", ["request_id"])

    op.create_table(
        "feedback",
        sa.Column("id", sa.BigInteger(), primary_key=True, autoincrement=True),
        # 回链 audit_log.request_id（同一请求的快照）
        sa.Column("request_id", sa.Uuid(), nullable=True),
        sa.Column("user_id", sa.Text()),
        # +1 👍 / -1 👎
        sa.Column("rating", sa.SmallInteger(), nullable=False),
        # 差评根因：wrong_citation / missing_info / hallucination / off_topic / other
        sa.Column("bad_reason", sa.Text()),
        # 纠错：哪个 [n] 引用错
        sa.Column("wrong_ref_n", sa.Integer()),
        sa.Column("note", sa.Text()),
        sa.Column("ts", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )
    op.create_index("ix_feedback_request_id", "feedback", ["request_id"])


def downgrade() -> None:
    op.drop_index("ix_feedback_request_id", table_name="feedback")
    op.drop_table("feedback")
    op.drop_index("ix_audit_log_request_id", table_name="audit_log")
    op.drop_column("audit_log", "request_id")

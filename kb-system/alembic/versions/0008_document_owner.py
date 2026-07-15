"""documents.owner_id（自服务与管理层 模块 C 上传）

Revision ID: 0008
Revises: 0007
Create Date: 2026-07-15

自服务与管理层-设计草图 §5.1：上传端点 POST /documents 需记录"谁上传的"，供
GET /documents?mine=true 列出"我的文档"。documents 表原本只有 tenant_id（租户隔离）
与 acl_groups（权限），缺"上传者"维度——连接器文档靠 source+acl_groups 不需要 owner，
但用户上传必须可按归属人查询与展示。

owner_id 与 users.user_id 对齐（上传即 current_user.user_id）。存量连接器文档 owner
留 NULL（不 backfill——连接器文档靠 source/acl_groups，无"上传者"概念）。索引
ix_documents_owner 支撑"我的文档"列表查询。

未加 FK → users.user_id：与 0007 的 user_groups/doc_acl 一致（暂不加 FK，避免存量
脏值与 backfill 顺序冲突；FK 留后续统一迁移）。

模块 D 版本治理（reingest_doc）的 schema 已在 0003 就绪（logical_key/version/is_current
三元组 + 部分唯一索引），本迁移只补 owner 维度，不碰版本三元组。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0008"
down_revision = "0007"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "documents",
        sa.Column("owner_id", sa.Text(), nullable=True),
    )
    op.create_index("ix_documents_owner", "documents", ["owner_id"])


def downgrade() -> None:
    op.drop_index("ix_documents_owner", table_name="documents")
    op.drop_column("documents", "owner_id")

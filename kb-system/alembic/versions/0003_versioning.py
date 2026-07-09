"""versioning（版本治理）

Revision ID: 0003
Revises: 0002
Create Date: 2026-07-09

解决 documents.sha256 UNIQUE 与版本治理设计的冲突（progress.md §7 row 8）。

根因：sha256 同时承担"内容指纹"和"行身份键"两种职责。内容变 → sha256 变 →
必落新 doc_id 新行，version 无从 bump（无法单行 UPDATE），与 §5.5"原子切换"互斥。

解法：把"身份"从 sha256 解耦出来，采用"逻辑文档键 + 多行版本 + is_current 指针"模型：
    - logical_key：业务身份键，同一业务文档所有版本共享。
      开发期兜底取 sha256（退化为现状：每行独占一逻辑文档，version=1 永不 bump）；
      私有化由连接器提供真实业务键（文件路径 / SEC accession / arxiv ID）时版本治理激活。
    - version：行内版本号，每版本一行（不再单行 UPDATE）。
    - is_current：当前生效版本指针，原子切换对象。旧行 is_current=false 保留为历史（血缘/审计）。
    - UNIQUE(logical_key, version)：同逻辑文档版本号不冲突。
    - 部分唯一索引 ON (logical_key) WHERE is_current：同一逻辑文档同时只有一个当前版。

去重逻辑不动：sha256 UNIQUE 保留，ingest_one 的 dedup 分支一字不改。
版本更新（reingest_doc：logical_key 命中但 sha256 不同 → 新版本插入 + 指针切换）是
M3 / 私有化阶段的独立代码路径，本迁移仅落地 schema。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0003"
down_revision = "0002"
branch_labels = None
depends_on = None


def upgrade() -> None:
    # ── documents 加 logical_key ─────────────────────────────────────
    # NOT NULL 列加到存量行：临时空串 server_default 走通加列，随即 backfill，
    # 再 alter_column 撤掉 default——logical_key 必须由入库方显式提供，不靠 DB 默认值。
    op.add_column(
        "documents",
        sa.Column("logical_key", sa.Text(), server_default="", nullable=False),
    )
    # backfill：存量 1239 行各自一逻辑文档（logical_key ← sha256）
    op.execute("UPDATE documents SET logical_key = sha256")
    op.alter_column("documents", "logical_key", server_default=None)

    # ── documents 加 is_current ──────────────────────────────────────
    # 存量全部 is_current=true（开发期每行即当前版）
    op.add_column(
        "documents",
        sa.Column(
            "is_current", sa.Boolean(), server_default=sa.text("true"), nullable=False
        ),
    )

    # ── 复合唯一约束：(logical_key, version) ─────────────────────────
    # version 列本身已由 M1（migration 0001）建立，此处仅加约束，不动列定义。
    op.create_unique_constraint(
        "uq_documents_logical_key_version",
        "documents",
        ["logical_key", "version"],
    )

    # ── 部分唯一索引：同一逻辑文档同时只有一个 is_current=true ──────────
    # PG 原生支持部分索引；sqlite 无部分索引，SQLAlchemy 回退为普通 unique index
    # （与 models.py 顶部注释"单测仅验 ORM 逻辑，不验 PG 方言严格性"口径一致）。
    op.create_index(
        "ix_documents_logical_key_current",
        "documents",
        ["logical_key"],
        unique=True,
        postgresql_where=sa.text("is_current"),
        sqlite_where=sa.text("is_current"),
    )


def downgrade() -> None:
    op.drop_index("ix_documents_logical_key_current", table_name="documents")
    op.drop_constraint("uq_documents_logical_key_version", "documents", type_="unique")
    op.drop_column("documents", "is_current")
    op.drop_column("documents", "logical_key")

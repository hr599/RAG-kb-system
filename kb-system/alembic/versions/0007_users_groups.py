"""users + groups 表（自服务与管理层 模块 A/B）

Revision ID: 0007
Revises: 0006
Create Date: 2026-07-15

自服务与管理层-设计草图 §3.3 / §4.1：
  - `users` 表：IdP 身份投影（dev 期含 password_hash 作轻量自建认证，草图 §3.4；
    生产换 Keycloak/IdP 时 password_hash 列废弃，只留投影）。clearance 从代码常量
    (acl_seed.TEST_USERS) 迁到此处持久化（load_user 改源）。
  - `groups` 表：把 user_groups/doc_acl 里的自由 group_id 字符串实体化（暂不加 FK，
    避免 backfill 顺序与存量脏组名冲突；FK 留后续迁移）。
  - backfill：5 个 TEST_USERS（占位邮箱 + argon2id 哈希 demo 密码）+ 现有 6 组。

迁移号 0007（草图设想的 0006_users 与现实的 0006_feedback 撞号，顺延）。
"""

from __future__ import annotations

import sqlalchemy as sa

from alembic import op

# revision identifiers, used by Alembic.
revision = "0007"
down_revision = "0006"
branch_labels = None
depends_on = None

# dev 演示统一密码（argon2id 哈希在 upgrade 时生成，含随机盐——不在迁移里硬编码哈希串）
_DEV_PASSWORD = "demo1234"


def upgrade() -> None:
    # ── users 表（草图 §3.3） ──
    op.create_table(
        "users",
        sa.Column("user_id", sa.Text(), primary_key=True),
        sa.Column("email", sa.Text(), nullable=False, unique=True),
        sa.Column("display_name", sa.Text()),
        # dev 轻量自建认证用；生产换 IdP 后此列废弃（密码归 IdP）
        sa.Column("password_hash", sa.Text()),
        sa.Column("clearance", sa.SmallInteger(), nullable=False, server_default="0"),
        sa.Column("is_admin", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("can_upload", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="default"),
        sa.Column("disabled", sa.Boolean(), nullable=False, server_default=sa.false()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── groups 表（草图 §4.1） ──
    op.create_table(
        "groups",
        sa.Column("group_id", sa.Text(), primary_key=True),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("description", sa.Text()),
        sa.Column("created_at", sa.DateTime(timezone=True), server_default=sa.func.now()),
    )

    # ── backfill：5 个 TEST_USERS（clearance/is_admin/can_upload 按角色设定） ──
    # clearance 来自 acl_seed.TEST_USERS；is_admin/can_upload 按草图设定：
    #   u_admin is_admin；u_finance_mgr can_upload（财务主管可上传年报）。
    from argon2 import PasswordHasher

    ph = PasswordHasher()
    pw_hash = ph.hash(_DEV_PASSWORD)
    users = [
        {
            "user_id": "u_finance_mgr",
            "email": "u_finance_mgr@demo.local",
            "display_name": "财务主管",
            "password_hash": pw_hash,
            "clearance": 2,
            "is_admin": False,
            "can_upload": True,
        },
        {
            "user_id": "u_legal",
            "email": "u_legal@demo.local",
            "display_name": "法务",
            "password_hash": pw_hash,
            "clearance": 1,
            "is_admin": False,
            "can_upload": False,
        },
        {
            "user_id": "u_rd",
            "email": "u_rd@demo.local",
            "display_name": "研发工程师",
            "password_hash": pw_hash,
            "clearance": 1,
            "is_admin": False,
            "can_upload": True,
        },
        {
            "user_id": "u_hr",
            "email": "u_hr@demo.local",
            "display_name": "人事",
            "password_hash": pw_hash,
            "clearance": 1,
            "is_admin": False,
            "can_upload": False,
        },
        {
            "user_id": "u_admin",
            "email": "u_admin@demo.local",
            "display_name": "管理员",
            "password_hash": pw_hash,
            "clearance": 2,
            "is_admin": True,
            "can_upload": True,
        },
    ]
    op.bulk_insert(
        sa.table(
            "users",
            sa.column("user_id", sa.Text),
            sa.column("email", sa.Text),
            sa.column("display_name", sa.Text),
            sa.column("password_hash", sa.Text),
            sa.column("clearance", sa.SmallInteger),
            sa.column("is_admin", sa.Boolean),
            sa.column("can_upload", sa.Boolean),
            sa.column("tenant_id", sa.Text),
            sa.column("disabled", sa.Boolean),
            sa.column("created_at", sa.DateTime(timezone=True)),
        ),
        [{**u, "tenant_id": "default", "disabled": False} for u in users],
    )

    # ── backfill：6 组 ──
    groups = [
        {"group_id": "grp_finance", "name": "财务", "description": "年报/公告/财报"},
        {"group_id": "grp_legal", "name": "法务", "description": "国标/法规"},
        {"group_id": "grp_rd", "name": "研发", "description": "arXiv 论文/代码仓库"},
        {"group_id": "grp_hr", "name": "人事", "description": "邮件/人事文档"},
        {"group_id": "grp_admin", "name": "管理", "description": "管理员组（无直接语料映射）"},
        {"group_id": "grp_general", "name": "通用", "description": "合成 Office 通用文档"},
    ]
    op.bulk_insert(
        sa.table("groups", sa.column("group_id", sa.Text), sa.column("name", sa.Text), sa.column("description", sa.Text)),
        groups,
    )


def downgrade() -> None:
    op.drop_table("groups")
    op.drop_table("users")

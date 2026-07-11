"""三层 ACL 的检索期部分（设计 §6.1 / v2 §6.1）。

M4 只落检索所必需的两件：
    - coarse_scope(user)  → 第 1 层粗过滤范围（tenant_id + classification<=clearance），
      供 Milvus/ES 结构化过滤（dept 设计预留，acl_seed 未产出，本轮不含）。
    - check(session, user, doc_id) → 第 3 层兜底真值校验（PG doc_acl × user.groups），
      结果按 (doc_id, acl_version) 缓存，version bump 即失效（撤销即时生效，红线2）。

第 2 层（ES acl_groups terms 过滤）在 es_store.search_bm25 里就近做（快路径）。
PII 脱敏 / 注入防御 / 审计日志 / ACL 变更传播（webhook + update_by_query）留 M5。

clearance 来源：本轮从 acl_seed.TEST_USERS 取（**dev 模拟用户专用**）——生产需
users/clearance 持久化表，留 M5。load_user 已注明。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.models import DocAcl, Document, UserGroup

logger = logging.getLogger(__name__)


@dataclass
class User:
    """检索主体。groups 决定文档级可见性；clearance 决定可见密级上限；tenant_id 租户隔离。"""

    user_id: str
    groups: list[str] = field(default_factory=list)
    clearance: int = 0
    tenant_id: str = "default"


@dataclass
class Scope:
    """第 1 层粗过滤范围（稳定字段）。max_classification = 用户 clearance。"""

    tenant_id: str
    max_classification: int


def coarse_scope(user: User) -> Scope:
    """用户 → 粗过滤范围（设计 §6.1 第 1 层）。"""
    return Scope(tenant_id=user.tenant_id, max_classification=user.clearance)


def load_user(session: Session, user_id: str) -> User:
    """从 PG 组装 User：groups 查 user_groups；clearance 取模拟用户映射。

    ⚠ clearance 无持久化列（user_groups 仅 user_id/group_id）。本轮从 acl_seed.TEST_USERS
    的模拟 clearance 取值——**仅 dev/评估用**。生产接入真实身份源时需 users 表持久化，留 M5。
    未知用户 clearance=0（最保守）、无组（看不到任何受控文档）。
    """
    from ingest.acl_seed import TEST_USERS

    groups = list(session.scalars(select(UserGroup.group_id).where(UserGroup.user_id == user_id)))
    clearance = next((int(u["clearance"]) for u in TEST_USERS if u["user_id"] == user_id), 0)  # type: ignore[call-overload]
    return User(user_id=user_id, groups=groups, clearance=clearance)


class AclChecker:
    """第 3 层兜底校验，带 (doc_id, acl_version) 缓存。

    权威真值 = PG doc_acl。缓存命中键含 acl_version：撤销/变更时 acl_version bump（M5），
    旧键自然失效 → 撤销即时生效（红线2 <5s）。本轮 acl_version 由 Document 行携带，
    检查时随 doc 一并读，无需额外失效逻辑。
    """

    def __init__(self) -> None:
        # key=(doc_id, acl_version) → 该 doc 的授权组集合（None 表示 doc 不存在/非当前）
        self._cache: dict[tuple[str, int], frozenset[str] | None] = {}

    def _doc_groups(self, session: Session, doc_id: str) -> frozenset[str] | None:
        pk = UUID(doc_id) if isinstance(doc_id, str) else doc_id
        doc = session.get(Document, pk)
        if doc is None or not doc.is_current:
            return None
        key = (doc_id, int(doc.acl_version))
        cached = self._cache.get(key)
        if cached is not None or key in self._cache:
            return cached
        groups = frozenset(
            session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
        )
        self._cache[key] = groups
        return groups

    def check(self, session: Session, user: User, doc_id: str) -> bool:
        """user 是否可读 doc：doc 授权组与 user.groups 有交集（perm=1 读）。"""
        doc_groups = self._doc_groups(session, doc_id)
        if doc_groups is None:
            return False
        return bool(doc_groups & frozenset(user.groups))


# 模块级默认 checker（进程内缓存复用）；测试可自造实例避免串缓存。
_default_checker = AclChecker()


def check(session: Session, user: User, doc_id: str) -> bool:
    """便捷入口：走进程级默认 AclChecker。"""
    return _default_checker.check(session, user, doc_id)


__all__ = ["AclChecker", "Scope", "User", "check", "coarse_scope", "load_user"]

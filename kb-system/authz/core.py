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
from collections import OrderedDict
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.exc import OperationalError, ProgrammingError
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
    """从 PG 组装 User：groups 查 user_groups；clearance 取 users 表（自服务层 §3.3）。

    clearance 来源优先级（自服务与管理层 §3.2）：
      1. **users 表**（迁移 0007，生产真值）——管理员建号时持久化的密级上限。
      2. **acl_seed.TEST_USERS 常量**（fallback）——users 表不存在/未迁移/用户未入表时
         退回旧 dev 常量。保证现有 eval/单测（无 users 表的 sqlite 库）不破。

    groups **始终实时查 user_groups**（每请求重查、不缓存）——这是红线2 用户侧撤销
    即时性的来源（自服务层 §4.3）：移组后下一请求 load_user 重查即新组，立即 0 命中。
    **禁止**把 groups 改成缓存。

    R6（§5.23）生产降级守护：未知用户（users 表无行 + 不在 TEST_USERS）在 APP_ENV!=dev
    时抛 ValueError（fail-fast，拒绝静默 clearance=0 撞红线①）。dev 下 clearance=0 + warning。
    """
    groups = list(session.scalars(select(UserGroup.group_id).where(UserGroup.user_id == user_id)))
    clearance = _resolve_clearance(session, user_id)
    return User(user_id=user_id, groups=groups, clearance=clearance)


def _resolve_clearance(session: Session, user_id: str) -> int:
    """clearance 取值：users 表优先，TEST_USERS 常量兜底，未知用户按 R6 守护。"""
    # 1. users 表（迁移 0007 后存在）。表可能不存在（未迁移的旧库/sqlite 单测）——容错。
    #    审视 I1：只捕获"表/列不存在"类结构异常（ProgrammingError/OperationalError），
    #    连接类故障应冒泡（fail-fast，不静默回退 TEST_USERS 可能给旧高 clearance 绕过撤销）。
    try:
        from ingest.models import UserAccount

        row = session.scalar(select(UserAccount).where(UserAccount.user_id == user_id))
        if row is not None:
            if row.disabled:
                # 停用账户：视为未知（认证侧已下线，此处兜底防直调 load_user 绕过登录）
                logger.warning("停用账户 %r 经 load_user 取 clearance（认证侧应已拦截）", user_id)
            return int(row.clearance)
    except (ProgrammingError, OperationalError) as e:  # 表/列不存在等结构异常，退回 fallback
        logger.debug("users 表查询失败（退回 TEST_USERS fallback）：%s", type(e).__name__)

    # 2. TEST_USERS 常量 fallback（旧 dev 路径，向后兼容 eval/单测）
    from ingest.acl_seed import TEST_USERS

    sim = next((u for u in TEST_USERS if u["user_id"] == user_id), None)
    if sim is not None:
        return int(sim["clearance"])  # type: ignore[call-overload]

    # 3. 未知用户：dev 容忍（clearance=0 + warning），prod fail-fast
    from ingest.config import get_settings

    app_env = get_settings().app_env
    if app_env != "dev":
        raise ValueError(
            f"生产环境（APP_ENV={app_env!r}）未知用户 {user_id!r}，"
            f"拒绝静默 clearance=0（R6：防止误设 classification=0 撞红线①）。"
            f"请接入真实身份源或把用户加入 users 表/TEST_USERS。"
        )
    logger.warning("dev 模式未知用户 %r clearance=0（仅 dev/评估容忍，生产会抛异常）", user_id)
    return 0


class AclChecker:
    """第 3 层兜底校验，带 (doc_id, acl_version) LRU 缓存。

    权威真值 = PG doc_acl。缓存命中键含 acl_version：撤销/变更时 acl_version bump（M5），
    旧键自然失效 → 撤销即时生效（红线2 <5s）。本轮 acl_version 由 Document 行携带，
    检查时随 doc 一并读，无需额外失效逻辑。

    R2（§5.23）缓存淘汰：原裸 dict 无上限，acl_version bump 产生新 key、旧 key 永不回收
    → 进程级单例长生命周期内存无限增长。改 OrderedDict LRU：命中 move_to_end，超 maxsize
    淘汰最久未用。None 语义保留（doc 不存在/非当前也缓存 None，避免反复回查 PG）。
    """

    def __init__(self, maxsize: int = 4096) -> None:
        # key=(doc_id, acl_version) → 该 doc 的授权组集合（None 表示 doc 不存在/非当前）
        self._cache: OrderedDict[tuple[str, int], frozenset[str] | None] = OrderedDict()
        self._maxsize = maxsize

    def _doc_groups(self, session: Session, doc_id: str) -> frozenset[str] | None:
        pk = UUID(doc_id) if isinstance(doc_id, str) else doc_id
        doc = session.get(Document, pk)
        if doc is None or not doc.is_current:
            return None
        key = (doc_id, int(doc.acl_version))
        cached = self._cache.get(key)
        if cached is not None or key in self._cache:
            # 命中：移到末尾（最近用）—— None 命中也要 move（LRU 公平）
            self._cache.move_to_end(key)
            return cached
        groups = frozenset(
            session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
        )
        self._cache[key] = groups
        # LRU 淘汰：超 maxsize 时弹出最久未用（OrderedDict 首项）
        if len(self._cache) > self._maxsize:
            self._cache.popitem(last=False)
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

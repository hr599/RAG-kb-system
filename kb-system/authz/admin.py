"""M5 ACL 变更原语：撤销 / 赋权的单事务原子入口（设计 §6.1 / v2 §6.1）。

背景（progress.md §5.27/5.28/5.31 反复列为 M5 主体待办）：
    refresh_acl_one（index/core.py）只覆盖"同步列 + bump acl_version + 写 ES"的后半段
    传播，但它假设 doc_acl 表已经被改过。"删/加 doc_acl 行"这一步在代码里没有封装——
    调用方必须手写 SQL `delete from doc_acl where ...`，再单独调 refresh_acl_one，两步
    不在同一事务里 → 中途崩溃会留下"doc_acl 改了但 acl_version 没 bump / ES 没刷"的
    不一致态，撞红线②（撤销 <5s）。

    本模块把"改 doc_acl 行 + refresh_acl_one（bump + ES update_by_query）"串成一个
    原子事务：调 revoke / grant 后由调用方 commit，refresh_acl_one 内部已完成 bump +
    ES 写。失败抛异常 → 调用方 rollback 回滚 doc_acl 改动，三者保持一致。

不变量（沿用 refresh_acl_one 已有的 N2/R1/C3，此处不重复实现，只组合）：
    - N2：先 bump PG acl_version，后写 ES（ES 失败时 rollback 回滚 PG，两者都不变）
    - R1：从 doc_acl 表派生 acl_groups（不信任 Document.acl_groups 列）
    - C3：bump acl_version → AclChecker 缓存 (doc_id, acl_version) 旧 key 失效

不做的事（边界，留后续）：
    - HTTP admin 端点（鉴权未就绪，扩大攻击面）
    - webhook / Celery worker 异步传播（同步事务已满足 <5s，异步是 M7 运维态）
    - 用户侧撤销（改 user_groups 表，把用户移出组）——本次只做文档侧（doc_acl）
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from uuid import UUID

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from index.core import refresh_acl_one
from ingest.models import DocAcl, Document

logger = logging.getLogger(__name__)


def _audit_acl_change(
    audit_session_factory: Callable[[], Session] | None,
    *,
    actor_user_id: str | None,
    doc_id: UUID,
    group_id: str,
    op: str,
) -> None:
    """记 acl_change 审计（§6.4）——可选：仅当调用方提供 audit_session_factory 时写。

    保持 revoke/grant 原语在不接审计时纯净（无副作用）。query_text 复用记 op 摘要
    （revoke/grant + doc/group），独立 session、best-effort（log_audit 内部吞异常告警）。
    """
    if audit_session_factory is None:
        return
    from authz.audit import log_audit

    log_audit(
        audit_session_factory,
        user_id=actor_user_id,
        action="acl_change",
        query_text=f"{op} doc={doc_id} group={group_id}",
    )


def _to_uuid(doc_id: UUID | str) -> UUID:
    """doc_id 统一成 UUID（Document 主键是 UUID；API 层可能传 str）。"""
    return UUID(str(doc_id)) if isinstance(doc_id, str) else doc_id


def revoke_doc_acl(
    *,
    session: Session,
    doc_id: UUID | str,
    group_id: str,
    fulltext_store,  # FullTextStore（Protocol），避免硬 import 循环
    actor_user_id: str | None = None,
    audit_session_factory: Callable[[], Session] | None = None,
) -> bool:
    """撤销某 group 对某 doc 的读权限（删 doc_acl 行 + 同步传播）。

    单事务原子：删 doc_acl 行 → refresh_acl_one（bump acl_version + ES update_by_query）。
    调用方负责 commit / rollback：refresh_acl_one 已在 session 上改了 doc.acl_version、
    写了 ES（ES 不可回滚，但 conflicts=proceed + N2 顺序保证 PG 失败时 ES 也没写）。

    返回是否执行了传播（doc 存在且 is_current）。doc 不存在 / 非当前 → no-op 返回 False
    （不抛异常，幂等：撤销一个不存在的 doc 是安全空操作）。

    幂等性：若 (doc_id, group_id) 行本就不存在，视为"已撤销"，直接返回 True 不再 bump
    version / 刷 ES（避免重复撤销触发对 25 万 chunk 索引的无谓 update_by_query）。这是
    审视 R1（§5.33 第1轮 I4）的修复：原实现无条件 delete + refresh，重复撤销会单调
    增 acl_version 且对全索引刷 ES，虽不破坏正确性但浪费资源。
    """
    did = _to_uuid(doc_id)
    doc = session.get(Document, did)
    if doc is None or not doc.is_current:
        return False

    # 幂等：行已不存在 → 已撤销，不再传播（避免无谓 bump + ES 刷）
    existing = session.scalar(
        select(DocAcl).where(DocAcl.doc_id == did, DocAcl.group_id == group_id)
    )
    if existing is None:
        logger.info("revoke_doc_acl: doc=%s group=%s 已无授权行（幂等 no-op）", did, group_id)
        return True

    # 删 doc_acl 行（CASCADE 由 FK 保证，但 doc_acl 是叶子表，无下游引用）
    session.execute(
        delete(DocAcl).where(DocAcl.doc_id == did, DocAcl.group_id == group_id)
    )
    # 传播：bump acl_version + 写 ES（refresh_acl_one 内部 R1 从表派生、N2 先 PG 后 ES）
    refreshed = refresh_acl_one(session=session, fulltext_store=fulltext_store, doc_id=did)
    # refresh_acl_one 对 is_current=False 返回 False，但前面已挡；此处 refreshed 应为 True
    logger.info(
        "revoke_doc_acl: doc=%s group=%s refreshed=%s（acl_version=%s）",
        did, group_id, refreshed, doc.acl_version,
    )
    _audit_acl_change(
        audit_session_factory, actor_user_id=actor_user_id, doc_id=did, group_id=group_id,
        op="revoke",
    )
    return True


def grant_doc_acl(
    *,
    session: Session,
    doc_id: UUID | str,
    group_id: str,
    fulltext_store,
    perm: int = 1,
    actor_user_id: str | None = None,
    audit_session_factory: Callable[[], Session] | None = None,
) -> bool:
    """赋权（加 doc_acl 行 + 同步传播）——revoke 的逆操作，便于测试 setup / 恢复基线。

    幂等：若 (doc_id, group_id) 行已存在，不重复加（SELECT 查重），但仍调 refresh_acl_one
    保证列/ES 与表一致（若之前有漂移，顺手纠正）。这与 seed_acls 的"已有行就跳过"不同——
    seed_acls 是初始化批量赋权、不改 acl_version；本函数是运行时变更、走完整传播。

    perm 默认 1（读）。设计 §6.1 目前只用了读权限位，perm 留扩展位。
    返回语义同 revoke：doc 存在且 is_current → True。
    """
    did = _to_uuid(doc_id)
    doc = session.get(Document, did)
    if doc is None or not doc.is_current:
        return False

    existing = session.scalar(
        select(DocAcl).where(DocAcl.doc_id == did, DocAcl.group_id == group_id)
    )
    if existing is None:
        session.add(DocAcl(doc_id=did, group_id=group_id, perm=perm))
    else:
        # 已存在：仅 perm 变更时更新（perm 相同则无操作，但仍 refresh 纠正潜在漂移）
        if existing.perm != perm:
            existing.perm = perm

    refreshed = refresh_acl_one(session=session, fulltext_store=fulltext_store, doc_id=did)
    logger.info(
        "grant_doc_acl: doc=%s group=%s perm=%s refreshed=%s（acl_version=%s）",
        did, group_id, perm, refreshed, doc.acl_version,
    )
    _audit_acl_change(
        audit_session_factory, actor_user_id=actor_user_id, doc_id=did, group_id=group_id,
        op="grant",
    )
    return True


__all__ = ["grant_doc_acl", "revoke_doc_acl"]

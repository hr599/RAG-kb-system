"""审计日志写入原语（M5 §6.4 / 设计 §3.3.4）。

`audit_log` 表在 M1 已建（[ingest/models.py](../ingest/models.py) `AuditLog`），本模块补写入。

设计约束（§6.4）：
- **只追加**：审计行只 INSERT，从不 UPDATE/DELETE。
- **6 类 action**：query / view_doc / export / acl_change / admin_op / denied。
- **写入失败即告警**：审计写失败 >0 要能被监控发现（本轮以 logger.error 作告警钩子，
  Prometheus 计数器留 M9 监控阶段接）。

关键设计决策（append-only 解耦）：`log_audit` 用**自己的独立 session**（从 session_factory
新建 + commit + close），**不复用业务 session**。理由：
- 审计持久性不应被业务事务回滚牵连（query 读路径本就无 commit；若共享 session 提交会误提交
  业务改动）；acl_change 场景由调用方在业务 commit 后再记审计（见 authz/admin.py 埋点）。
- 审计写失败也绝不能反噬业务请求——best-effort：吞异常 + error 日志（告警）+ 返回 False。

非法 action 是**编程 bug**（调用点写错动作名），抛 ValueError 冒泡（不降级、不静默），
与 §5.23 load_user 的 fail-fast 哲学一致。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING
from uuid import UUID

from ingest.models import AuditLog

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# 设计 §6.4 六类 action（DoD：审计覆盖全部 6 类）
AUDIT_ACTIONS: frozenset[str] = frozenset(
    {"query", "view_doc", "export", "acl_change", "admin_op", "denied"}
)


def answer_digest(answer: str | None) -> str | None:
    """答案 sha256 十六进制摘要（审计留证不落全文，隐私 + 存储友好）。None/空 → None。"""
    if not answer:
        return None
    return hashlib.sha256(answer.encode("utf-8")).hexdigest()


def log_audit(
    session_factory: Callable[[], Session],
    *,
    user_id: str | None,
    action: str,
    query_text: str | None = None,
    retrieved_chunk_ids: Sequence[str] | None = None,
    answer_sha256: str | None = None,
    model: str | None = None,
    latency_ms: int | None = None,
    client_ip: str | None = None,
    denied: bool = False,
    request_id: str | UUID | None = None,
) -> bool:
    """追加一条审计行。用独立 session（新建→INSERT→commit→close），best-effort。

    Args:
        session_factory: sessionmaker（如 _components.session_local）——每次新建独立 session。
        action: 必须 ∈ AUDIT_ACTIONS，否则 ValueError（编程 bug，冒泡）。
        retrieved_chunk_ids: chunk_id 字符串序列（PG uuid[] / sqlite JSON 皆兼容 str）。

    Returns:
        写入成功 True；失败 False（已 logger.error 告警，不抛——审计失败不反噬业务）。
    """
    if action not in AUDIT_ACTIONS:
        # 非法 action = 调用点 bug，fail-fast（不静默吞成"未审计"）
        raise ValueError(f"未知审计 action={action!r}，须 ∈ {sorted(AUDIT_ACTIONS)}")

    chunk_ids = [str(c) for c in retrieved_chunk_ids] if retrieved_chunk_ids else None
    try:
        # 脏 str request_id 的 UUID 强转也放进 try——审计 best-effort，不反噬业务（审视 M9 nit）
        rid = UUID(request_id) if isinstance(request_id, str) else request_id
        session = session_factory()
        try:
            session.add(
                AuditLog(
                    user_id=user_id,
                    action=action,
                    query_text=query_text,
                    retrieved_chunk_ids=chunk_ids,
                    answer_sha256=answer_sha256,
                    model=model,
                    latency_ms=latency_ms,
                    client_ip=client_ip,
                    denied=denied,
                    request_id=rid,
                )
            )
            session.commit()
            return True
        finally:
            session.close()
    except Exception:  # noqa: BLE001 — 审计写失败告警但不反噬业务（§6.4"写入失败即告警"）
        logger.error(
            "审计写入失败（告警）: action=%s user=%s denied=%s",
            action,
            user_id,
            denied,
            exc_info=True,
        )
        return False


__all__ = ["AUDIT_ACTIONS", "answer_digest", "log_audit"]

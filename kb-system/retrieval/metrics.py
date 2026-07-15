"""Prometheus 指标（M9 §10.1）：应用内埋点 + /metrics 抓取源。

设计原则：
- **复用已算出的值**（latency / refused / n_acl_filtered / denied_reason），不重算。
- **埋点绝不能吞异常或拖慢请求**：所有 record_* 是纯内存计数（无 IO），middleware 记延迟。
- reconcile 差异不在应用进程内产生（对账是独立 job），故在 /metrics 抓取时**惰性**从
  job_log 读最近一条（best-effort，读失败不影响 /metrics）。

指标对应设计 §10.1（v2.md §10.1 告警阈值表）：
    kb_request_latency_seconds{endpoint}  → p50/p95/p99 端到端延迟
    kb_requests_total{endpoint,outcome}   → QPS
    kb_first_token_seconds                → 流式首 token 延迟
    kb_denied_total{reason}               → 拒答/越权/注入拦截（reason 区分）
    kb_acl_filtered_total                 → 第 3 层越权剔除候选数（累计）
    kb_audit_write_fail_total             → 审计写失败（>0 立即告警）
    kb_reconcile_diff                     → 最近一次对账 |PG-Milvus| 差值
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import TYPE_CHECKING

from prometheus_client import Counter, Gauge, Histogram

if TYPE_CHECKING:
    from sqlalchemy.orm import Session

logger = logging.getLogger(__name__)

# 延迟：middleware 统一记，覆盖所有端点（无需逐 handler 埋）
REQUEST_LATENCY = Histogram(
    "kb_request_latency_seconds",
    "请求端到端延迟（秒）",
    ["endpoint"],
    buckets=(0.05, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0),
)
REQUEST_TOTAL = Counter("kb_requests_total", "请求计数（QPS 源）", ["endpoint", "outcome"])
FIRST_TOKEN_LATENCY = Histogram(
    "kb_first_token_seconds",
    "流式 /chat/stream 首 token 延迟（秒）",
    buckets=(0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0),
)
# 拒答/安全：reason ∈ refused / injection_blocked / output_blocked /
# generation_unavailable / retrieval_unavailable（与 ChatResponse.denied_reason 同枚举）
DENIED_TOTAL = Counter("kb_denied_total", "拒答计数（按原因）", ["reason"])
ACL_FILTERED_TOTAL = Counter("kb_acl_filtered_total", "第 3 层越权剔除的候选数（累计）")
AUDIT_WRITE_FAIL_TOTAL = Counter("kb_audit_write_fail_total", "审计写入失败次数（>0 应告警）")
RECONCILE_DIFF = Gauge("kb_reconcile_diff", "最近一次对账 |PG-Milvus| 差值")
# M9 §10.2 反馈闭环：满意度信号（rating=up/down），供看板 + 差评率告警
FEEDBACK_TOTAL = Counter("kb_feedback_total", "用户反馈计数", ["rating"])


def record_denial(reason: str) -> None:
    """拒答计数（reason 空则归 refused）。纯内存，绝不抛。"""
    DENIED_TOTAL.labels(reason=reason or "refused").inc()


def record_acl_filtered(n: int | None) -> None:
    """累计越权剔除候选数。"""
    if n and n > 0:
        ACL_FILTERED_TOTAL.inc(n)


def record_feedback(rating: int) -> None:
    """反馈计数：rating>0 → up，否则 down。"""
    FEEDBACK_TOTAL.labels(rating="up" if rating > 0 else "down").inc()


def note_audit(ok: bool) -> bool:
    """审计写结果计数：失败则 +1。透传 ok 便于 `note_audit(log_audit(...))` 链式调用。"""
    if not ok:
        AUDIT_WRITE_FAIL_TOTAL.inc()
    return ok


def refresh_reconcile_gauge(session_factory: Callable[[], Session]) -> None:
    """从最近一条 reconcile job_log 读 |pg-milvus| 设 gauge。best-effort，绝不抛。

    对账是独立 job（index/reconcile.py 落 job_log），应用进程不产生该数据，
    故在 /metrics 抓取时惰性读一次最新记录。读失败（表空/DB 不可达）静默跳过。
    """
    try:
        from sqlalchemy import select

        from ingest.models import JobLog

        session = session_factory()
        try:
            row = session.execute(
                select(JobLog.pg_count, JobLog.milvus_count)
                .where(JobLog.job_type == "reconcile")
                .order_by(JobLog.started_at.desc())
                .limit(1)
            ).first()
            if row and row[0] is not None and row[1] is not None:
                RECONCILE_DIFF.set(abs(int(row[0]) - int(row[1])))
        finally:
            session.close()
    except Exception:  # noqa: BLE001 — 指标读取失败不能影响 /metrics 可用性
        logger.debug("refresh_reconcile_gauge 跳过（DB 不可达/表空）", exc_info=True)


__all__ = [
    "ACL_FILTERED_TOTAL",
    "AUDIT_WRITE_FAIL_TOTAL",
    "DENIED_TOTAL",
    "FEEDBACK_TOTAL",
    "FIRST_TOKEN_LATENCY",
    "RECONCILE_DIFF",
    "REQUEST_LATENCY",
    "REQUEST_TOTAL",
    "note_audit",
    "record_acl_filtered",
    "record_denial",
    "record_feedback",
    "refresh_reconcile_gauge",
]

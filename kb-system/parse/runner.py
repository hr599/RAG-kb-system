"""批处理解析编排(v2 §3.2/§3.4,设计文档 §4.2/§4.5)。

驱动多文档解析:逐文档调 parse_one,实时统计失败率,
超过阈值(默认 3%)暂停并告警(设计文档 §4.5 硬约束)。

run_parse_batch 是主入口:
    - 接收 doc_ids 列表 + parser_map
    - 逐文档 parse_one(调用方 commit)
    - 失败率 > max_failure_rate → 暂停,返回部分结果 + 暂停标志
    - 返回 ParseBatchStats
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.orm import Session

from parse.core import parse_one
from parse.parsers import Parser
from parse.router import ParseRoute
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)


@dataclass
class ParseBatchStats:
    """批处理统计。"""

    total: int = 0
    parsed: int = 0
    failed: int = 0
    skipped: int = 0
    failure_rate: float = 0.0
    paused: bool = False  # 是否因失败率超阈值暂停
    failed_doc_ids: list[UUID] = field(default_factory=list)
    error_classes: dict[str, int] = field(default_factory=dict)


def run_parse_batch(
    *,
    session: Session,
    storage: ParsedStorage,
    doc_ids: list[UUID],
    parser_map: dict[ParseRoute, Parser],
    max_failure_rate: float = 0.03,
    commit_each: bool = True,
) -> ParseBatchStats:
    """批量解析编排。

    Args:
        session: DB session。
        storage: 解析层存储。
        doc_ids: 待解析文档 ID 列表。
        parser_map: 路由→解析器映射。
        max_failure_rate: 失败率阈值(默认 0.03,即 3%)。超过则暂停。
        commit_each: 是否每个文档后 commit(批处理建议 True,单文档失败不回滚其他)。

    Returns:
        ParseBatchStats:含暂停标志与失败明细。

    失败率计算:failed / (parsed + failed),跳过的不计入分母。
    阈值检查:至少跑过 10 个文档后才开始检查(小样本不触发误暂停)。
    """
    stats = ParseBatchStats(total=len(doc_ids))

    for doc_id in doc_ids:
        result = parse_one(session=session, storage=storage, doc_id=doc_id, parser_map=parser_map)

        if result.skipped:
            stats.skipped += 1
        elif result.parsed:
            stats.parsed += 1
        elif result.failed:
            stats.failed += 1
            stats.failed_doc_ids.append(doc_id)
            ec = result.error_class or "unknown"
            stats.error_classes[ec] = stats.error_classes.get(ec, 0) + 1

        if commit_each:
            session.commit()

        # 失败率监控(至少 10 个已处理(parsed+failed)后检查)
        processed = stats.parsed + stats.failed
        if processed >= 10:
            stats.failure_rate = stats.failed / processed if processed else 0.0
            if stats.failure_rate > max_failure_rate:
                stats.paused = True
                logger.warning(
                    "批处理暂停:失败率 %.1f%% 超过阈值 %.1f%%(%d/%d 失败)",
                    stats.failure_rate * 100,
                    max_failure_rate * 100,
                    stats.failed,
                    processed,
                )
                break

    # 最终失败率
    processed = stats.parsed + stats.failed
    stats.failure_rate = stats.failed / processed if processed else 0.0
    logger.info(
        "批处理完成: total=%d parsed=%d failed=%d skipped=%d failure_rate=%.1f%% paused=%s",
        stats.total,
        stats.parsed,
        stats.failed,
        stats.skipped,
        stats.failure_rate * 100,
        stats.paused,
    )
    return stats


__all__ = ["ParseBatchStats", "run_parse_batch"]

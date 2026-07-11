"""批处理切分编排（镜像 parse/runner.py）。

逐文档调 chunk_one，聚合计数。切分是确定性 CPU 操作，失败通常意味着代码缺陷而非
数据问题，故沿用 parse 的失败率暂停护栏（默认 3%）便于及早发现批量异常。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.orm import Session

from chunk.core import chunk_one
from chunk.splitter import ChunkConfig
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)


@dataclass
class ChunkBatchStats:
    """批处理切分统计。"""

    total: int = 0
    chunked: int = 0
    skipped: int = 0
    failed: int = 0
    failure_rate: float = 0.0
    paused: bool = False
    total_chunks: int = 0
    total_tables: int = 0
    total_figures: int = 0
    total_code: int = 0
    failed_doc_ids: list[UUID] = field(default_factory=list)


def run_chunk_batch(
    *,
    session: Session,
    storage: ParsedStorage,
    doc_ids: list[UUID],
    cfg: ChunkConfig | None = None,
    max_failure_rate: float = 0.03,
    commit_each: bool = True,
) -> ChunkBatchStats:
    """批量切分编排。

    失败率 = failed / (chunked + failed)，跳过不计入分母；至少处理 10 个后才检查阈值。
    """
    stats = ChunkBatchStats(total=len(doc_ids))

    for doc_id in doc_ids:
        try:
            r = chunk_one(session=session, storage=storage, doc_id=doc_id, cfg=cfg)
        except Exception:  # noqa: BLE001 - 单文档异常不炸整批，记 failed
            logger.exception("run_chunk_batch: doc_id=%s 切分异常", doc_id)
            stats.failed += 1
            stats.failed_doc_ids.append(doc_id)
            if commit_each:
                session.rollback()
            continue

        if r.skipped:
            stats.skipped += 1
        elif r.chunked:
            stats.chunked += 1
            stats.total_chunks += r.n_chunks
            stats.total_tables += r.n_tables
            stats.total_figures += r.n_figures
            stats.total_code += r.n_code

        if commit_each:
            session.commit()

        processed = stats.chunked + stats.failed
        if processed >= 10:
            stats.failure_rate = stats.failed / processed if processed else 0.0
            if stats.failure_rate > max_failure_rate:
                stats.paused = True
                logger.warning(
                    "批处理暂停：切分失败率 %.1f%% 超阈值 %.1f%%（%d/%d 失败）",
                    stats.failure_rate * 100,
                    max_failure_rate * 100,
                    stats.failed,
                    processed,
                )
                break

    processed = stats.chunked + stats.failed
    stats.failure_rate = stats.failed / processed if processed else 0.0
    logger.info(
        "切分批处理完成: total=%d chunked=%d skipped=%d failed=%d chunks=%d paused=%s",
        stats.total,
        stats.chunked,
        stats.skipped,
        stats.failed,
        stats.total_chunks,
        stats.paused,
    )
    return stats


__all__ = ["ChunkBatchStats", "run_chunk_batch"]

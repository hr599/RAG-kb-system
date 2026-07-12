"""双索引对账（v2 §4.4 / DoD：连续 3 天零差异）。

对账基数口径（progress §6 M3 / §7.5 R4）：
    indexed = is_current AND indexed_at IS NOT NULL
              AND NOT is_parent AND NOT is_duplicate AND chunk_type != 'figure'
即"该在索引里的、且已标记索引时间的可索引 chunk"。老版本、去重件、回填 parent、figure
都不计入基数——否则对账天天喊不一致。

对账判据（审视 S2 弱化）：
    **硬核**：PG（真值）== ES（精确 count）——两者都是精确源，必须严格相等。
    **弱参考**：|PG - Milvus| <= milvus_tolerance——Milvus 是 ANN 引擎，count() 用 num_entities
    近似统计（删除后可能不即降），强求精确 count 是反模式（曾尝试 query 翻页撞 16384 硬顶，
    见 milvus_store.count docstring）。tolerance 吸收 Milvus compaction 滞后，默认 0 仍严格。

一致性判据：pg == es AND abs(pg - milvus) <= milvus_tolerance。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from index.core import _NON_INDEXABLE_TYPES
from index.es_store import FullTextStore
from index.milvus_store import VectorStore
from ingest.models import Chunk, Document

logger = logging.getLogger(__name__)


@dataclass
class ReconcileResult:
    pg_indexed: int
    milvus: int
    es: int
    consistent: bool
    detail: str = ""


def count_pg_indexed(session: Session) -> int:
    """PG 侧已索引的可索引 chunk 数（对账基数）。"""
    stmt = (
        select(func.count(Chunk.chunk_id))
        .join(Document, Chunk.doc_id == Document.doc_id)
        .where(
            Document.is_current == True,  # noqa: E712
            Chunk.indexed_at.is_not(None),
            Chunk.is_parent == False,  # noqa: E712
            Chunk.is_duplicate == False,  # noqa: E712
            Chunk.chunk_type.notin_(_NON_INDEXABLE_TYPES),  # 复用 core 口径（审视 C2）
        )
    )
    return int(session.scalar(stmt) or 0)


def reconcile(
    session: Session,
    vector_store: VectorStore,
    fulltext_store: FullTextStore,
    *,
    milvus_tolerance: int = 0,
) -> ReconcileResult:
    """对账：PG（真值）× ES（精确）硬核严格相等 + Milvus（近似）弱参考。

    milvus_tolerance：Milvus num_entities 近似值允许的偏差（默认 0 严格）。
    ES 侧无 tolerance（精确 count，必须与 PG 严格相等）。
    """
    pg = count_pg_indexed(session)
    milvus = vector_store.count()
    es = fulltext_store.count()
    # 硬核：PG×ES 严格相等；弱参考：Milvus 近似值在容差内
    es_ok = pg == es
    milvus_ok = abs(pg - milvus) <= milvus_tolerance
    consistent = es_ok and milvus_ok
    if consistent:
        detail = ""
    else:
        parts = []
        if not es_ok:
            parts.append(f"ES 硬核不一致 PG={pg} ES={es}")
        if not milvus_ok:
            parts.append(f"Milvus 弱参考超容差 PG={pg} Milvus={milvus} (tol={milvus_tolerance})")
        detail = "；".join(parts)
    if not consistent:
        logger.warning("对账不一致 %s", detail)
    else:
        logger.info("对账一致：PG=ES=%d，Milvus=%d（近似）", pg, milvus)
    return ReconcileResult(
        pg_indexed=pg, milvus=milvus, es=es, consistent=consistent, detail=detail
    )


__all__ = ["ReconcileResult", "count_pg_indexed", "reconcile"]

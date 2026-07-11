"""双索引对账（v2 §4.4 / DoD：连续 3 天零差异）。

对账基数口径（progress §6 M3 / §7.5 R4）：
    indexed = is_current AND indexed_at IS NOT NULL
              AND NOT is_parent AND NOT is_duplicate AND chunk_type != 'figure'
即"该在索引里的、且已标记索引时间的可索引 chunk"。老版本、去重件、回填 parent、figure
都不计入基数——否则对账天天喊不一致。

一致性判据：pg_indexed == milvus_count == es_count。不一致返回 consistent=False + 明细，
供夜间 job 触发重索引 + 告警。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from sqlalchemy import func, select
from sqlalchemy.orm import Session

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
            Chunk.chunk_type.notin_(("figure",)),
        )
    )
    return int(session.scalar(stmt) or 0)


def reconcile(
    session: Session,
    vector_store: VectorStore,
    fulltext_store: FullTextStore,
) -> ReconcileResult:
    """三方计数对账：PG（真值）vs Milvus vs ES。"""
    pg = count_pg_indexed(session)
    milvus = vector_store.count()
    es = fulltext_store.count()
    consistent = pg == milvus == es
    detail = "" if consistent else f"差异：PG={pg} Milvus={milvus} ES={es}"
    if not consistent:
        logger.warning("对账不一致 %s", detail)
    else:
        logger.info("对账一致：%d", pg)
    return ReconcileResult(
        pg_indexed=pg, milvus=milvus, es=es, consistent=consistent, detail=detail
    )


__all__ = ["ReconcileResult", "count_pg_indexed", "reconcile"]

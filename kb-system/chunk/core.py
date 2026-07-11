"""chunking 核心（设计文档 §4.4 / v2 §3.2）。

chunk_one() = 单文档切片的原子单元（镜像 parse_one / clean_document）：
    1. 查 Document（status 非 parsed 则跳过；chunked/indexed 幂等跳过）
    2. 读已清洗 content.md → split_document 六规则切分
    3. 幂等重建：删除该 doc 现有 chunks 行
    4. 建 Chunk 行（parent-child）+ 写 parsed/{doc_id}/chunks.jsonl（chunk 文本）
    5. status → chunked

调用方负责 commit（对齐 ingest_one / parse_one / clean_document 风格）。

chunk 文本不落 PG（chunks 表无 text 列），存 MinIO parsed/{doc_id}/chunks.jsonl，
md_uri = parsed/{doc_id}/chunks.jsonl#<seq> 定位。dedup 的 text_provider 亦从此取。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID, uuid4

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from chunk.splitter import ChunkConfig, split_document
from ingest.models import Chunk, Document
from parse.core import _ext_from_mime
from parse.storage import ParsedStorage, parsed_object_key

logger = logging.getLogger(__name__)


@dataclass
class ChunkResult:
    """chunk_one 的返回。"""

    doc_id: UUID
    chunked: bool = False
    skipped: bool = False
    reason: str | None = None  # 跳过/未切分原因：not_parsed / already / empty / missing
    n_chunks: int = 0
    n_parents: int = 0  # 顶层块（section parent / 叶子 / 代码 / 顶层图，parent_chunk_id 为空）
    n_children: int = 0  # 挂在 parent 下的子块
    n_tables: int = 0
    n_figures: int = 0
    n_code: int = 0


def chunk_one(
    *,
    session: Session,
    storage: ParsedStorage,
    doc_id: UUID,
    cfg: ChunkConfig | None = None,
) -> ChunkResult:
    """切分单个已解析文档。

    Args:
        session: DB session（调用方 commit）。
        storage: 解析层存储（读 content.md + 写 chunks.jsonl）。
        doc_id: 文档 ID。
        cfg: 切分参数（None 用默认 3000/512/0.15）。

    Returns:
        ChunkResult：chunked / skipped 两态 + 计数。
    """
    cfg = cfg or ChunkConfig()
    result = ChunkResult(doc_id=doc_id)

    doc = session.get(Document, doc_id)
    if doc is None:
        logger.warning("chunk_one: doc_id=%s 不存在", doc_id)
        result.skipped = True
        result.reason = "missing"
        return result

    # 幂等：已 chunked/indexed 跳过
    if doc.status in ("chunked", "indexed"):
        logger.debug("chunk_one: doc_id=%s status=%s，跳过", doc_id, doc.status)
        result.skipped = True
        result.reason = "already"
        return result

    # 只切已解析文档（ingested 未解析 / failed 不可切）
    if doc.status != "parsed":
        logger.debug("chunk_one: doc_id=%s status=%s 非 parsed，跳过", doc_id, doc.status)
        result.skipped = True
        result.reason = "not_parsed"
        return result

    content = storage.read_content_md(doc_id)
    if not content or not content.strip():
        logger.warning("chunk_one: doc_id=%s content.md 为空，跳过", doc_id)
        result.skipped = True
        result.reason = "empty"
        return result

    ext = _ext_from_mime(doc)
    specs = split_document(content, source=doc.source, ext=ext, cfg=cfg)
    if not specs:
        result.skipped = True
        result.reason = "empty"
        return result

    # 幂等重建：删除该 doc 现有 chunks（支持重切；老 chunk 一并清掉）
    session.execute(delete(Chunk).where(Chunk.doc_id == doc_id))

    # seq → chunk_id 映射（parent 先于 child，故按 seq 建 id 后回填 parent_chunk_id）
    chunk_ids: dict[int, UUID] = {s.seq: uuid4() for s in specs}
    base_key = parsed_object_key(doc_id, "chunks.jsonl")

    # H2：被任一 child 指为 parent 的 seq 集合——这些是"仅回填 parent"，不进索引。
    # 切分时即知，直接标 is_parent，避免索引/对账跑反连接子查询（progress §7.5 H2）。
    parent_seqs: set[int] = {s.parent_seq for s in specs if s.parent_seq is not None}

    records: list[dict] = []
    for s in specs:
        parent_chunk_id = chunk_ids[s.parent_seq] if s.parent_seq is not None else None
        session.add(
            Chunk(
                chunk_id=chunk_ids[s.seq],
                doc_id=doc_id,
                parent_chunk_id=parent_chunk_id,
                seq=s.seq,
                token_count=s.token_count,
                chunk_type=s.chunk_type,
                md_uri=f"{base_key}#{s.seq}",
                is_parent=s.seq in parent_seqs,
            )
        )
        records.append(
            {
                "seq": s.seq,
                "parent_seq": s.parent_seq,
                "type": s.chunk_type,
                "token_count": s.token_count,
                "text": s.text,
            }
        )
        # 计数
        if s.parent_seq is None:
            result.n_parents += 1
        else:
            result.n_children += 1
        if s.chunk_type == "table":
            result.n_tables += 1
        elif s.chunk_type == "figure":
            result.n_figures += 1
        elif s.chunk_type == "code":
            result.n_code += 1

    storage.write_chunks(doc_id, records)
    doc.status = "chunked"

    result.chunked = True
    result.n_chunks = len(specs)
    logger.info(
        "chunk_one: doc_id=%s 切分完成 chunks=%d (parent=%d child=%d table=%d figure=%d code=%d)",
        doc_id,
        result.n_chunks,
        result.n_parents,
        result.n_children,
        result.n_tables,
        result.n_figures,
        result.n_code,
    )
    return result


def get_parsed_doc_ids(
    session: Session, source: str | None = None, limit: int | None = None
) -> list[UUID]:
    """查询待切分文档（status=parsed），供批处理 runner 用（镜像 get_ingested_doc_ids）。"""
    stmt = select(Document.doc_id).where(Document.status == "parsed")
    if source:
        stmt = stmt.where(Document.source == source)
    if limit:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def make_chunk_text_provider(session: Session, storage: ParsedStorage) -> Callable[[UUID], str]:
    """构造 dedup 用的 chunk_id → text 回调（兑现 progress §7.5 R1：dedup 首次真实接线）。

    查 Chunk 得 doc_id/seq → 读该 doc chunks.jsonl（按 doc 缓存）→ 返回对应 seq 的文本。
    未找到返回空串（dedup 会跳过空文本 chunk）。
    """
    cache: dict[UUID, dict[int, str]] = {}

    def provider(chunk_id: UUID) -> str:
        chunk = session.get(Chunk, chunk_id)
        if chunk is None:
            return ""
        doc_id = chunk.doc_id
        if doc_id not in cache:
            cache[doc_id] = {r["seq"]: r.get("text", "") for r in storage.read_chunks(doc_id)}
        return cache[doc_id].get(chunk.seq, "")

    return provider


__all__ = [
    "ChunkResult",
    "chunk_one",
    "get_parsed_doc_ids",
    "make_chunk_text_provider",
]

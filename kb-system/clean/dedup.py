"""chunk 级近似去重（MinHash + LSH）。

在 chunking 之后、索引之前（C 点）。跨文档的重复段落（如多个年报抄同一条法规）去重：
    1. 对每个 chunk 文本算 MinHash 签名（dedup_key）
    2. LSH 聚类，Jaccard 相似度 > 阈值视为近重复
    3. 每个近重复簇保留首个（确定性），其余标记 is_duplicate=true 不入索引

依赖：datasketch（MinHash/LSH，纯 Python）。未安装时 raise 提示安装。
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.models import Chunk

logger = logging.getLogger(__name__)

# 默认参数
DEFAULT_THRESHOLD = 0.85  # Jaccard 相似度阈值，>= 此值视为近重复
DEFAULT_NUM_PERM = 128  # MinHash 置换函数数（精度 vs 性能，128 是常用值）

# 文本提供函数：chunk_id -> text。由调用方注入（M2 后从 content.md 切片读）
TextProvider = Callable[[UUID], str]


@dataclass
class DedupResult:
    """chunk 去重结果统计。"""

    total_chunks: int = 0
    duplicates_marked: int = 0
    clusters: int = 0  # 近重复簇数


def minhash_signature(text: str, num_perm: int = DEFAULT_NUM_PERM) -> str:
    """计算文本的 MinHash 签名（hex 字符串，存 dedup_key）。

    用 datasketch.MinHash，按 3-gram 字符 shingle。
    """
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm)
    for i in range(max(1, len(text) - 2)):
        m.update(text[i : i + 3].encode("utf-8"))
    return m.hashvalues.tobytes().hex()


def _compute_minhash(text: str, num_perm: int):
    """计算 MinHash 对象（内部用）。"""
    from datasketch import MinHash

    m = MinHash(num_perm=num_perm)
    for i in range(max(1, len(text) - 2)):
        m.update(text[i : i + 3].encode("utf-8"))
    return m


def dedup_chunks(
    *,
    session: Session,
    text_provider: TextProvider,
    doc_id_filter: UUID | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    num_perm: int = DEFAULT_NUM_PERM,
) -> DedupResult:
    """对 chunks 表做近似去重，标记 is_duplicate。

    Args:
        session: DB session（调用方负责 commit）
        text_provider: chunk_id -> 文本 的回调（M2 后从 content.md 切片读取）
        doc_id_filter: 限定某文档内去重（None=全库跨文档去重）
        threshold: Jaccard 相似度阈值
        num_perm: MinHash 置换数

    Returns:
        DedupResult
    """
    try:
        from datasketch import MinHashLSH
    except ImportError as e:
        raise ImportError("chunk 去重需要 datasketch：pip install datasketch") from e

    result = DedupResult()

    # 查所有待去重 chunk（未标记且 chunk_type=text；表格/图片/代码不参与文本去重）
    query = select(Chunk).where(Chunk.is_duplicate == False, Chunk.chunk_type == "text")  # noqa: E712
    if doc_id_filter is not None:
        query = query.where(Chunk.doc_id == doc_id_filter)
    chunks = list(session.scalars(query).all())
    result.total_chunks = len(chunks)

    if len(chunks) < 2:
        return result

    # 算 MinHash + 建 LSH 索引
    chunk_map: dict[str, Chunk] = {}
    minhashes: dict[str, object] = {}
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)

    for chunk in chunks:
        text = text_provider(chunk.chunk_id)
        if not text:
            continue
        m = _compute_minhash(text, num_perm)
        chunk.dedup_key = m.hashvalues.tobytes().hex()  # type: ignore[attr-defined]
        cid = str(chunk.chunk_id)
        chunk_map[cid] = chunk
        minhashes[cid] = m
        lsh.insert(cid, m)

    # 查询近重复簇，每簇保留首个（确定性排序），其余标记 is_duplicate
    processed: set[str] = set()
    for cid, mh in minhashes.items():
        if cid in processed:
            continue
        similar = lsh.query(mh)
        if len(similar) <= 1:
            continue

        result.clusters += 1
        similar_sorted = sorted(similar)  # 确定性：保留字典序最小的
        keep = similar_sorted[0]
        processed.add(keep)
        for dup_id in similar_sorted[1:]:
            if dup_id in processed:
                continue
            processed.add(dup_id)
            chunk_obj = chunk_map.get(dup_id)
            if chunk_obj is not None:
                chunk_obj.is_duplicate = True
                result.duplicates_marked += 1

    logger.info(
        "dedup_chunks: total=%d clusters=%d duplicates_marked=%d",
        result.total_chunks,
        result.clusters,
        result.duplicates_marked,
    )
    return result


__all__ = [
    "DEFAULT_NUM_PERM",
    "DEFAULT_THRESHOLD",
    "DedupResult",
    "TextProvider",
    "dedup_chunks",
    "minhash_signature",
]

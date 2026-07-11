"""RRF 融合（设计 §5.4 / v2 §5.1）。

跨引擎二次 RRF：Milvus dense 与 ES BM25 各自独立排序后按名次融合，
    score(d) = Σ_i 1/(k + rank_i(d)),  k=60 起步
rank 从 1 计。k 越大越弱化头部优势（更均衡）；试点期可在 golden set 上调到 30–40。

纯函数、无 IO。库内 dense+sparse RRF（RRFRanker）待 sparse 服务，本轮不涉及。
"""

from __future__ import annotations

from retrieval.types import FusedHit, Hit

DEFAULT_RRF_K = 60


def rrf_fuse(
    rankings: dict[str, list[Hit]], *, k: int = DEFAULT_RRF_K, limit: int | None = None
) -> list[FusedHit]:
    """把多引擎的有序命中列表按 RRF 融合成一个有序列表。

    Args:
        rankings: {引擎名: 该引擎有序命中}（列表顺序即名次，index 0 = rank 1）。
        k: RRF 常数（默认 60）。
        limit: 截断输出前 N（None 不截断）。

    Returns:
        FusedHit 列表，按 rrf_score 降序；同分按 chunk_id 稳定排序。
    """
    scores: dict[str, float] = {}
    doc_of: dict[str, str] = {}
    ranks: dict[str, dict[str, int]] = {}

    for engine, hits in rankings.items():
        for idx, h in enumerate(hits):
            rank = idx + 1
            scores[h.chunk_id] = scores.get(h.chunk_id, 0.0) + 1.0 / (k + rank)
            doc_of[h.chunk_id] = h.doc_id
            ranks.setdefault(h.chunk_id, {})[engine] = rank

    fused = [
        FusedHit(chunk_id=cid, doc_id=doc_of[cid], rrf_score=score, ranks=ranks[cid])
        for cid, score in scores.items()
    ]
    fused.sort(key=lambda f: (-f.rrf_score, f.chunk_id))
    return fused[:limit] if limit is not None else fused


__all__ = ["DEFAULT_RRF_K", "rrf_fuse"]

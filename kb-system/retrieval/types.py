"""检索侧共享类型（跨 store / fusion / rerank / core）。

Hit 是两引擎召回的统一单元（chunk_id + doc_id + 引擎打分）；FusedHit 是 RRF 融合后
带融合分的单元；RetrievedChunk 是最终交付给生成层的富化单元（含文本 + 回填 parent）。
放 retrieval/ 而非 index/：这些是查询期类型，index/ 是写入期。
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class Hit:
    """单引擎召回的一条命中。

    ⚠ score 语义：该引擎的**原生分**（BM25 _score / 向量内积 distance），量纲因引擎而异、
    不可跨引擎比较。RRF（fusion.py）只用 rank 不用此分。仅用于同引擎内排序（审视 C10）。
    """

    chunk_id: str
    doc_id: str
    score: float


@dataclass
class FusedHit:
    """跨引擎 RRF 融合后的一条。rrf_score 为融合分；ranks 记各引擎内名次（调试/可解释）。"""

    chunk_id: str
    doc_id: str
    rrf_score: float
    ranks: dict[str, int] = field(default_factory=dict)


@dataclass
class RetrievedChunk:
    """最终交付单元：命中 child 的文本 + 回填的 parent 上下文（供生成层编号引用）。

    ⚠ score 语义：**rerank 分**（bge-reranker-v2-m3 输出，0–1 范围），与 Hit.score（原生分）
    同名不同义——rerank 分可跨候选比较、可设阈值（rerank_min_score），原生分不可（审视 C10）。
    """

    chunk_id: str
    doc_id: str
    score: float  # rerank 分（非 BM25/内积原生分）
    chunk_type: str
    text: str
    parent_text: str = ""


__all__ = ["FusedHit", "Hit", "RetrievedChunk"]

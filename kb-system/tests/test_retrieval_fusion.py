"""RRF 融合 + rerank 单测（纯函数）。"""

from __future__ import annotations

from retrieval.fusion import rrf_fuse
from retrieval.rerank import FakeReranker
from retrieval.types import Hit


def test_rrf_single_engine_preserves_order() -> None:
    hits = [Hit("a", "d1", 5.0), Hit("b", "d2", 3.0), Hit("c", "d3", 1.0)]
    fused = rrf_fuse({"bm25": hits}, k=60)
    assert [f.chunk_id for f in fused] == ["a", "b", "c"]
    # rank1 分 = 1/(60+1)
    assert abs(fused[0].rrf_score - 1 / 61) < 1e-9


def test_rrf_cross_engine_boosts_agreed_item() -> None:
    # c 在两引擎都靠前 → 融合分应超过各自单榜首
    bm25 = [Hit("a", "d1", 9), Hit("c", "d3", 8)]
    dense = [Hit("c", "d3", 9), Hit("b", "d2", 8)]
    fused = rrf_fuse({"bm25": bm25, "dense": dense}, k=60)
    assert fused[0].chunk_id == "c"  # 双榜命中，RRF 最高
    assert fused[0].ranks == {"bm25": 2, "dense": 1}
    # c 分 = 1/62 + 1/61 > a 的 1/61
    assert fused[0].rrf_score > 1 / 61


def test_rrf_limit_truncates() -> None:
    hits = [Hit(f"c{i}", f"d{i}", float(10 - i)) for i in range(5)]
    fused = rrf_fuse({"e": hits}, k=60, limit=2)
    assert len(fused) == 2


def test_rrf_tie_is_stable_by_chunk_id() -> None:
    # 两项各在一个引擎 rank1，分相同 → 按 chunk_id 稳定排序
    fused = rrf_fuse({"e1": [Hit("b", "d", 1)], "e2": [Hit("a", "d", 1)]}, k=60)
    assert [f.chunk_id for f in fused] == ["a", "b"]


def test_fake_reranker_orders_by_overlap() -> None:
    rr = FakeReranker()
    ranked = rr.rerank("苹果 营收 增长", ["利润 报告", "苹果 营收 大幅 增长", "苹果 产品"])
    # index1 词重叠最高 → 排第一；返回 (idx, score) 降序
    assert ranked[0][0] == 1
    assert ranked[0][1] > ranked[1][1]
    assert len(ranked) == 3


def test_fake_reranker_empty() -> None:
    assert FakeReranker().rerank("q", []) == []

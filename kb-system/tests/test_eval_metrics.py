"""eval 指标单测（纯函数）。"""

from __future__ import annotations

from eval.metrics import mean_recall_at_k, mrr, recall_at_k, reciprocal_rank


def test_recall_at_k() -> None:
    assert recall_at_k(["a", "b"], ["a", "x", "b", "y"], 4) == 1.0
    assert recall_at_k(["a", "b"], ["a", "x", "y"], 2) == 0.5  # 只 a 在 top-2
    assert recall_at_k(["a"], ["x", "y", "a"], 2) == 0.0  # a 在 rank3，top-2 未覆盖
    assert recall_at_k([], ["a"], 5) == 0.0


def test_reciprocal_rank() -> None:
    assert reciprocal_rank(["a"], ["x", "a", "y"]) == 0.5
    assert reciprocal_rank(["a"], ["a"]) == 1.0
    assert reciprocal_rank(["a"], ["x", "y"]) == 0.0
    # 多 gold 取最靠前
    assert reciprocal_rank(["a", "b"], ["x", "b", "a"]) == 0.5


def test_mrr_and_mean_recall() -> None:
    golds = [["a"], ["b"]]
    rankeds = [["a", "z"], ["z", "b"]]  # rr=1.0, rr=0.5
    assert mrr(golds, rankeds) == 0.75
    assert mean_recall_at_k(golds, rankeds, 2) == 1.0
    assert mrr([], []) == 0.0

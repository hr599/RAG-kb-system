"""eval 指标单测（纯函数）。"""

from __future__ import annotations

import math

import pytest

from eval.metrics import (
    answer_coverage,
    mean_ndcg_at_k,
    mean_recall_at_k,
    mrr,
    ndcg_at_k,
    recall_at_k,
    reciprocal_rank,
    refusal_accuracy,
)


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


def test_ndcg_at_k() -> None:
    """A4：nDCG@k 二值相关性。"""
    # 理想排序（gold 在第一位）= 1.0
    assert ndcg_at_k(["a"], ["a", "x"], 2) == pytest.approx(1.0)
    # gold 在第二位：DCG = 1/log2(3) ≈ 0.6309，IDCG = 1.0
    assert ndcg_at_k(["a"], ["x", "a"], 2) == pytest.approx(1.0 / 1.5849625, abs=1e-4)
    # gold 全不在 top-k = 0.0
    assert ndcg_at_k(["a", "b"], ["x", "y"], 2) == 0.0
    # gold 空 = 0.0（无可评项，与 recall 空集一致）
    assert ndcg_at_k([], ["a"], 5) == 0.0
    # 多 gold 理想排序：两 gold 在前两位
    # IDCG = 1/log2(2) + 1/log2(3) = 1 + 0.6309 = 1.6309
    # ranked=[a,b,x]: DCG = 1/log2(2) + 1/log2(3) = 1.6309 → nDCG = 1.0
    assert ndcg_at_k(["a", "b"], ["a", "b", "x"], 3) == pytest.approx(1.0)
    # ranked=[a,x,b]: DCG = 1/log2(2) + 1/log2(4) = 1 + 0.5 = 1.5
    # nDCG = 1.5 / 1.6309 ≈ 0.9196（用全精度表达式，避免截断常数依赖）
    assert ndcg_at_k(["a", "b"], ["a", "x", "b"], 3) == pytest.approx(
        1.5 / (1.0 + 1.0 / math.log2(3)), abs=1e-6
    )


def test_ndcg_at_k_dedup_repeated_ranked() -> None:
    """L2：ranked 含重复 gold 时去重，nDCG 不超过 1.0。

    原 bug：["a","a","x"] 不去重 DCG 会算两次 1/log2(2)，nDCG=1.63 > 1.0。
    """
    # 重复 gold 元素只计一次 → nDCG = 1.0
    assert ndcg_at_k(["a"], ["a", "a", "x"], 3) == pytest.approx(1.0)
    # 重复非 gold 不影响
    assert ndcg_at_k(["a"], ["a", "x", "x", "y"], 4) == pytest.approx(1.0)


def test_mean_ndcg_at_k() -> None:
    golds = [["a"], ["b"]]
    rankeds = [["a", "z"], ["z", "b"]]  # ndcg = 1.0, 1/log2(3)
    mean = mean_ndcg_at_k(golds, rankeds, 2)
    expected = (1.0 + 1.0 / 1.5849625) / 2
    assert mean == pytest.approx(expected, abs=1e-4)
    assert mean_ndcg_at_k([], [], 5) == 0.0


# ── Phase 2b：生成指标（拒答率 + 引用覆盖率，自研纯函数，非 RAGAS）──


def test_refusal_accuracy_all_correct() -> None:
    """拒答正确率：陷阱集（知识库无答案）应全部 denied=True。"""
    # 3 个陷阱查询，全部正确拒答
    denied_flags = [True, True, True]
    assert refusal_accuracy(denied_flags) == 1.0


def test_refusal_accuracy_partial() -> None:
    """部分错误（未拒答=幻觉）：2/3 正确拒答 → 0.667。"""
    denied_flags = [True, False, True]  # 第 2 个本应拒答却没拒
    assert refusal_accuracy(denied_flags) == pytest.approx(2 / 3, abs=1e-4)


def test_refusal_accuracy_empty() -> None:
    """空集返回 0.0（无可评项）。"""
    assert refusal_accuracy([]) == 0.0


def test_answer_coverage_all_citations_passed() -> None:
    """引用覆盖率：所有 citation 都 passed（有来源支撑）→ 1.0。"""
    passed_flags = [True, True, True]
    assert answer_coverage(passed_flags) == 1.0


def test_answer_coverage_partial_degradation() -> None:
    """部分降级：2/3 passed → 0.667（1 条未通过校验降级）。"""
    passed_flags = [True, False, True]
    assert answer_coverage(passed_flags) == pytest.approx(2 / 3, abs=1e-4)


def test_answer_coverage_no_citations() -> None:
    """无 citation（拒答场景）→ 0.0（无引用句可覆盖）。"""
    assert answer_coverage([]) == 0.0


def test_answer_coverage_all_degraded() -> None:
    """全部降级 → 0.0（无来源支撑的引用句）。"""
    passed_flags = [False, False]
    assert answer_coverage(passed_flags) == 0.0

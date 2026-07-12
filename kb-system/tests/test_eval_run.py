"""eval/run_eval 的 compute_metrics 纯函数测试（审视 A2）+ smoke 集质量校验（审视 A3）。

不连外部服务：直接构造 mock hits，验证 doc+chunk 双粒度指标计算正确。
重点验：doc 粒度比 chunk 粒度宽松（同一 doc 多 chunk 命中，doc 算一次，chunk 各算）。
"""

from __future__ import annotations

from pathlib import Path

from eval.run_eval import (
    _load_golden,
    _ranked_from_hits,
    compute_metrics,
    evaluate_gates,
    extract_trap_refused_flags,
)

_SMOKE = Path(__file__).parent.parent / "eval" / "golden" / "smoke.jsonl"


class _MockHit:
    """模拟 RetrievedChunk（只需 doc_id / chunk_id 两个字段）。"""

    def __init__(self, chunk_id: str, doc_id: str) -> None:
        self.chunk_id = chunk_id
        self.doc_id = doc_id


def test_ranked_from_hits_dedup_docs_not_chunks() -> None:
    """doc 去重保序；chunk 不去重保序（审视 A2 核心区分）。"""
    hits = [
        _MockHit("c1", "dA"),
        _MockHit("c2", "dA"),  # 同 doc 不同 chunk
        _MockHit("c3", "dB"),
    ]
    docs, chunks = _ranked_from_hits(hits)
    assert docs == ["dA", "dB"]  # 去重
    assert chunks == ["c1", "c2", "c3"]  # 不去重


def test_compute_metrics_doc_looser_than_chunk() -> None:
    """A2 关键用例：命中同 doc 的另一 chunk，doc 粒度算命中但 chunk 粒度不算。

    场景：gold chunk = c1（doc dA），retrieve 命中 c2（也属 dA 但非 gold chunk）。
    doc 粒度：dA 命中 → recall=1.0；chunk 粒度：c1 未命中 → recall=0.0。
    这正是 doc 粒度过松、需补 chunk 粒度的证据。
    """
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    # retrieve 命中了 dA 的 c2（非 gold 的 c1）
    per_query_hits = [[_MockHit("c2", "dA")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 1.0  # dA 命中
    assert m["recall@10_chunk"] == 0.0  # c1 未命中
    assert m["mrr_doc"] == 1.0
    assert m["mrr_chunk"] == 0.0


def test_compute_metrics_exact_chunk_hit() -> None:
    """精确命中 gold chunk：doc 与 chunk 粒度都命中。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    per_query_hits = [[_MockHit("c1", "dA")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 1.0
    assert m["recall@10_chunk"] == 1.0
    assert m["mrr_doc"] == 1.0
    assert m["mrr_chunk"] == 1.0
    assert m["ndcg@10_doc"] == 1.0
    assert m["ndcg@10_chunk"] == 1.0


def test_compute_metrics_ndcg_reflects_position() -> None:
    """nDCG 反映排序位置：gold 在第二位 < 第一位。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dB"], "gold_chunk_ids": ["c2"]}]
    # gold 在 rank 2
    per_query_hits = [[_MockHit("c1", "dA"), _MockHit("c2", "dB")]]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["ndcg@10_doc"] < 1.0  # 非首位
    assert m["ndcg@10_chunk"] < 1.0
    # recall 仍为 1（都在 top-10）
    assert m["recall@10_doc"] == 1.0


def test_compute_metrics_multi_query_aggregation() -> None:
    """多 query 聚合：均值。"""
    golden = [
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
        {"qid": "q2", "query": "y", "gold_doc_ids": ["dB"], "gold_chunk_ids": ["c3"]},
    ]
    per_query_hits = [
        [_MockHit("c1", "dA")],  # 命中
        [_MockHit("c9", "dZ")],  # 未命中
    ]
    m = compute_metrics(golden, per_query_hits, k=10)
    assert m["recall@10_doc"] == 0.5  # 1/2
    assert m["recall@10_chunk"] == 0.5
    assert m["n"] == 2


def test_smoke_no_duplicate_queries() -> None:
    """A3：已提交 smoke 集不得有重复 query（避免歧义虚高）。

    github 等源文档头部模板相同会抽出相同 query 绑不同 gold，致 doc 粒度虚高。
    _build_smoke 已加去重；此测试守护已提交的 smoke.jsonl 不含重复。
    """
    if not _SMOKE.exists():
        # 审视 I3：文件缺失应显式 skip，而非静默 return（静默会被计为 passed，假绿）
        import pytest

        pytest.skip("smoke.jsonl 不存在（CI 环境可能无）")
    golden = _load_golden(_SMOKE)
    queries = [row["query"] for row in golden]
    dupes = {q for q in queries if queries.count(q) > 1}
    assert not dupes, f"smoke 集含重复 query（应去重）：{dupes}"


def test_smoke_has_chunk_gold_ids() -> None:
    """A2 配套：smoke 集每条须含 gold_chunk_ids（chunk 粒度评估前提）。"""
    if not _SMOKE.exists():
        import pytest

        pytest.skip("smoke.jsonl 不存在（CI 环境可能无）")
    golden = _load_golden(_SMOKE)
    for row in golden:
        assert "gold_chunk_ids" in row and row["gold_chunk_ids"], (
            f"{row.get('qid')} 缺 gold_chunk_ids"
        )


# ── Phase 2b：门禁阈值判定（run_eval 双模式配套）──


def test_evaluate_gates_all_pass() -> None:
    """所有检索指标达标 → overall_passed=True。"""
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.95,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk_passed"] is True  # 0.92 >= 0.90
    assert result["mrr_chunk_passed"] is True  # 0.78 >= 0.75
    assert result["overall_passed"] is True


def test_evaluate_gates_recall_fail() -> None:
    """recall@10 不达标（<0.90）→ overall_passed=False。"""
    metrics = {
        "recall@10_chunk": 0.85,  # 低于 0.90
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.95,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk_passed"] is False
    assert result["overall_passed"] is False


def test_evaluate_gates_refusal_fail() -> None:
    """拒答率不达标（<0.90）→ overall_passed=False。"""
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        "refusal_accuracy": 0.80,  # 低于 0.90
    }
    result = evaluate_gates(metrics)
    assert result["refusal_accuracy_passed"] is False
    assert result["overall_passed"] is False


# ── 审视 B2：拒答率从 golden 陷阱集计算 + 门禁接入 main ──


def test_refusal_accuracy_computed_from_traps() -> None:
    """B2：extract_trap_refused_flags 从 type=refusal-trap 的 golden 行提取 refused 标志。

    审视复审 nit：原测试复制了 run_eval 的提取逻辑（list comprehension），无法防字段名
    拼错。改用真函数 extract_trap_refused_flags 单测。
    """
    from eval.metrics import refusal_accuracy

    golden = [
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
        {
            "qid": "trap1",
            "query": "y",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
        {
            "qid": "trap2",
            "query": "z",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
        {
            "qid": "trap3",
            "query": "w",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "type": "refusal-trap",
        },
    ]
    per_query_refused = [False, True, True, False]  # trap1/trap2 拒答，trap3 未拒（幻觉）
    trap_flags = extract_trap_refused_flags(golden, per_query_refused)
    assert trap_flags == [True, True, False]
    assert refusal_accuracy(trap_flags) == 2 / 3  # 0.667


def test_extract_trap_refused_flags_supports_expected_denied_field() -> None:
    """extract 也认 expected_denied 字段（ANNOTATION_GUIDE 替代标记）。"""
    golden = [
        {
            "qid": "trap1",
            "query": "y",
            "gold_doc_ids": [],
            "gold_chunk_ids": [],
            "expected_denied": True,
        },
        {"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]},
    ]
    per_query_refused = [True, False]
    flags = extract_trap_refused_flags(golden, per_query_refused)
    assert flags == [True]  # 只 trap1 被提取


def test_extract_trap_refused_flags_empty_when_no_traps() -> None:
    """无 trap 集 → 返回空列表（run_eval 据此 N/A 跳过拒答率门禁）。"""
    golden = [{"qid": "q1", "query": "x", "gold_doc_ids": ["dA"], "gold_chunk_ids": ["c1"]}]
    flags = extract_trap_refused_flags(golden, [False])
    assert flags == []


def test_evaluate_gates_missing_key_is_na_not_fail() -> None:
    """审视复审残留：缺失键 = N/A（跳过），不 fail-close 成 0.0。

    场景：smoke 集无 refusal-trap → metrics 无 refusal_accuracy 键。
    --gate 不应因此强制失败（「无数据」≠「指标差」）。
    """
    metrics = {
        "recall@10_chunk": 0.92,
        "mrr_chunk": 0.78,
        "ndcg@10_chunk": 0.85,
        # 故意不传 refusal_accuracy（模拟无 trap 集）
    }
    result = evaluate_gates(metrics)
    assert result["refusal_accuracy"] == "N/A"
    assert result["refusal_accuracy_passed"] is None
    assert result["overall_passed"] is True  # 缺失不导致失败


def test_evaluate_gates_all_missing_fails() -> None:
    """审视第三轮：空 metrics（全 N/A）不应误过门禁。

    第二轮 N/A 修复的副作用：所有键缺失时 overall_passed 保持初始 True。
    修复：n_evaluated==0 时强制 overall_passed=False（至少评估过一项才允许 pass）。
    """
    result = evaluate_gates({})
    assert result["overall_passed"] is False  # 空 metrics 不能过门禁
    # 所有键都是 N/A
    assert result["recall@10_chunk"] == "N/A"
    assert result["refusal_accuracy"] == "N/A"


def test_gates_constant_has_spec_thresholds() -> None:
    """B2：GATES 常量含设计 §8.2 的门禁阈值。"""
    from eval.run_eval import GATES

    assert GATES["recall@10_chunk"] == 0.90
    assert GATES["mrr_chunk"] == 0.75
    assert GATES["refusal_accuracy"] == 0.90


# ── 审视第四轮：k 键漂移假绿 + extract 长度守卫 ──


def test_evaluate_gates_k_mismatch_key_is_na() -> None:
    """审视第四轮 4轮-1：--k != 10 时 compute_metrics 产 recall@{k}_chunk（非 @10），

    GATES 找 recall@10_chunk → 键缺失 → N/A。此测试锁定该行为（main 已加 k==10 守卫
    在 --gate 时报错，但 evaluate_gates 纯函数本身应正确标 N/A 而非崩溃）。
    """
    metrics = {
        "recall@5_chunk": 0.92,  # k=5 的键，GATES 找 recall@10_chunk 找不到
        "mrr_chunk": 0.78,
    }
    result = evaluate_gates(metrics)
    assert result["recall@10_chunk"] == "N/A"  # 键漂移
    assert result["recall@10_chunk_passed"] is None
    # mrr_chunk 仍能评估（键名无 k）
    assert result["mrr_chunk_passed"] is True


def test_extract_trap_refused_flags_raises_on_length_mismatch() -> None:
    """审视第四轮：extract 对长度不一致报 ValueError（防索引越界静默错位）。"""
    golden = [{"qid": "q1"}, {"qid": "q2"}]
    per_query_refused = [True]  # 比 golden 短
    import pytest

    with pytest.raises(ValueError, match="长度不一致"):
        extract_trap_refused_flags(golden, per_query_refused)

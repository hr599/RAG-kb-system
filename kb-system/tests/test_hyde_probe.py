"""HyDE 语义价值 A/B 探针测试（§5.25 D2）。

_run_one_pass 连真栈无法离线测；测 run_ab_comparison 的差值计算逻辑（注入 mock 两次 pass）。
重点验：per_query_diff 正确识别 rescued（baseline miss → hyde hit）和 lost（baseline hit → hyde miss）。
"""

from __future__ import annotations


class _MockHit:
    """模拟 RetrievedChunk（只需 chunk_id）。"""

    def __init__(self, chunk_id: str) -> None:
        self.chunk_id = chunk_id


def test_run_ab_comparison_identifies_rescued(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """baseline 0 命中、hyde 命中 → per_query_diff 标 rescued。"""
    from eval import _hyde_probe

    golden = [
        {"qid": "q1", "query": "语义查询", "gold_chunk_ids": ["c1"]},
        {"qid": "q2", "query": "另一查询", "gold_chunk_ids": ["c2"]},
    ]

    # baseline: q1 miss（c3）、q2 miss（c4）
    baseline_result = {
        "metrics": {"recall@10_chunk": 0.0, "mrr_chunk": 0.0, "n": 2},
        "hits": [[_MockHit("c3")], [_MockHit("c4")]],
        "refused": [True, True],
    }
    # hyde: q1 rescued（c1）、q2 仍 miss
    hyde_result = {
        "metrics": {"recall@10_chunk": 0.5, "mrr_chunk": 0.5, "n": 2},
        "hits": [[_MockHit("c1")], [_MockHit("c5")]],
        "refused": [False, True],
    }

    call_count = {"n": 0}

    def _mock_pass(golden, *, hyde_mode, k):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        return baseline_result if call_count["n"] == 1 else hyde_result

    monkeypatch.setattr(_hyde_probe, "_run_one_pass", _mock_pass)
    result = _hyde_probe.run_ab_comparison(golden, k=10)

    rescued = [d for d in result["per_query_diff"] if d["delta"] == "rescued"]
    assert len(rescued) == 1
    assert rescued[0]["qid"] == "q1"
    assert rescued[0]["baseline_hit"] is False
    assert rescued[0]["hyde_hit"] is True
    # metrics 差值
    assert result["baseline_metrics"]["recall@10_chunk"] == 0.0
    assert result["hyde_metrics"]["recall@10_chunk"] == 0.5


def test_run_ab_comparison_identifies_lost(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """baseline 命中、hyde 丢失 → per_query_diff 标 lost（防 HyDE 反而拉差）。"""
    from eval import _hyde_probe

    golden = [{"qid": "q1", "query": "x", "gold_chunk_ids": ["c1"]}]

    call_count = {"n": 0}

    def _mock_pass(golden, *, hyde_mode, k):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        if call_count["n"] == 1:  # baseline 命中
            return {
                "metrics": {"recall@10_chunk": 1.0, "mrr_chunk": 1.0, "n": 1},
                "hits": [[_MockHit("c1")]],
                "refused": [False],
            }
        else:  # hyde 丢失
            return {
                "metrics": {"recall@10_chunk": 0.0, "mrr_chunk": 0.0, "n": 1},
                "hits": [[_MockHit("c_other")]],
                "refused": [False],
            }

    monkeypatch.setattr(_hyde_probe, "_run_one_pass", _mock_pass)
    result = _hyde_probe.run_ab_comparison(golden, k=10)

    lost = [d for d in result["per_query_diff"] if d["delta"] == "lost"]
    assert len(lost) == 1
    assert lost[0]["qid"] == "q1"


def test_run_ab_comparison_no_diff_when_identical(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """两遍结果相同 → per_query_diff 为空（HyDE 无影响）。"""
    from eval import _hyde_probe

    golden = [{"qid": "q1", "query": "x", "gold_chunk_ids": ["c1"]}]
    same_result = {
        "metrics": {"recall@10_chunk": 1.0, "mrr_chunk": 1.0, "n": 1},
        "hits": [[_MockHit("c1")]],
        "refused": [False],
    }
    monkeypatch.setattr(_hyde_probe, "_run_one_pass", lambda golden, *, hyde_mode, k: same_result)
    result = _hyde_probe.run_ab_comparison(golden, k=10)
    assert result["per_query_diff"] == []


def test_run_ab_comparison_passes_off_then_always(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """§5.35：A/B 应先跑 hyde_mode="off"（baseline）再跑 "always"（treatment）。"""
    from eval import _hyde_probe

    golden = [{"qid": "q1", "query": "x", "gold_chunk_ids": ["c1"]}]
    same_result = {
        "metrics": {"recall@10_chunk": 1.0, "mrr_chunk": 1.0, "n": 1},
        "hits": [[_MockHit("c1")]],
        "refused": [False],
    }
    modes: list[str] = []

    def _capture(golden, *, hyde_mode, k):  # type: ignore[no-untyped-def]
        modes.append(hyde_mode)
        return same_result

    monkeypatch.setattr(_hyde_probe, "_run_one_pass", _capture)
    _hyde_probe.run_ab_comparison(golden, k=10)
    assert modes == ["off", "always"], "A/B 顺序应为 off(baseline) → always(treatment)"

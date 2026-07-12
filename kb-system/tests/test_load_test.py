"""eval/load_test 压测脚本纯函数测试（Phase 2d）。

不打真服务——只测 _load_queries（query 加载）+ percentile（p95 计算逻辑）。
_ramp / _warmup / _run_one 依赖真 HTTP 服务，属真跑范畴不单测。
"""

from __future__ import annotations

from eval.load_test import _load_queries, percentile


def test_load_queries_returns_smoke_queries() -> None:
    """_load_queries 从 smoke.jsonl + grep_smoke.jsonl 加载 query。

    smoke 23 条 + grep_smoke 5 条 = 28 条（若 smoke 存在）。每条非空。
    """
    queries = _load_queries()
    assert len(queries) > 0, "无 query 加载（smoke.jsonl 不存在？）"
    for q in queries:
        assert q.strip(), f"空 query: {q!r}"


def test_percentile_basic() -> None:
    """percentile 对已知数据算 p95（线性插值法）。

    1..100 线性分布，p95 = 1 + 0.95*(100-1) = 95.05（线性插值精确值）。
    """
    latencies = [float(i) for i in range(1, 101)]
    p95 = percentile(latencies, 95)
    assert 94 < p95 < 96, f"p95={p95}，期望约 95.05"


def test_percentile_p50_is_median() -> None:
    """p50 ≈ 中位数（线性插值下 1..100 的 p50 = 50.5）。"""
    latencies = [float(i) for i in range(1, 101)]
    p50 = percentile(latencies, 50)
    assert 49 < p50 < 51


def test_percentile_single_sample() -> None:
    """单样本 → 返回该样本（不崩）。"""
    assert percentile([0.5], 95) == 0.5


def test_percentile_empty() -> None:
    """空列表 → 返回 0（不崩）。"""
    assert percentile([], 95) == 0.0


def test_percentile_outlier_does_not_break_p95() -> None:
    """p95 不被单个极端值拉偏（100 个样本里 1 个极大值，p95 不应是那个极端值）。

    99 个 0.01 + 1 个 10.0，p95 应仍接近 0.01（极端值在 p99 才体现）。
    """
    latencies = [0.01] * 99 + [10.0]
    p95 = percentile(latencies, 95)
    assert p95 < 1.0, f"p95={p95}，被极端值拉偏"


def test_percentile_p95_captures_10pct_tail() -> None:
    """审视复审 I1：p95 能抓到 10% 尾部异常（百分位的正确语义）。

    90 个 0.01 + 10 个 10.0，p95 应落在异常区（≥1.0）——10% 的数据是异常值，p95 明确
    在异常区间内。注意：≤5% 异常率时 p95 在边界插值（不明确落入异常区），1% 异常的 p99
    是 0.11（不抓尾部）——这是百分位的数学本质，故压测脚本加 max 输出兜底尾部可见性。
    """
    latencies = [0.01] * 90 + [10.0] * 10
    p95 = percentile(latencies, 95)
    assert p95 >= 1.0, f"p95={p95}，10% 异常率下应明确落入异常区"


def test_percentile_p100_is_max() -> None:
    """p100 = max（线性插值边界正确）。"""
    latencies = [float(i) for i in range(1, 101)]
    assert percentile(latencies, 100) == 100.0

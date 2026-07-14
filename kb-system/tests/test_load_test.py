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


# ── §5.25 D4：load_test main 退出码 + p95 门禁 ──


def test_main_gate_p95_pass_exits_0(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D4：--gate-p95 指定，所有梯度 p95 ≤ 阈值 → return 0。"""
    import eval.load_test as lt

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        return [{"concurrency": c, "p95": 0.5, "n_success": reqs} for c in concurrencies]

    monkeypatch.setattr(lt, "_run", _mock_run)
    rc = lt.main(["--concurrency", "1,5", "--reqs", "5", "--gate-p95", "1.0"])
    assert rc == 0


def test_main_gate_p95_fail_exits_2(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D4：--gate-p95 指定，某梯度 p95 > 阈值 → return 2（门禁失败）。"""
    import eval.load_test as lt

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        return [
            {"concurrency": 1, "p95": 0.5, "n_success": reqs},  # 通过
            {"concurrency": 5, "p95": 2.0, "n_success": reqs},  # 超阈值
        ]

    monkeypatch.setattr(lt, "_run", _mock_run)
    rc = lt.main(["--concurrency", "1,5", "--reqs", "5", "--gate-p95", "1.5"])
    assert rc == 2


def test_main_no_gate_exits_0(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D4：不指定 --gate-p95 → 不做门禁判定，无论 p95 多少都 return 0。"""
    import eval.load_test as lt

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        return [{"concurrency": c, "p95": 999.0, "n_success": reqs} for c in concurrencies]

    monkeypatch.setattr(lt, "_run", _mock_run)
    rc = lt.main(["--concurrency", "1", "--reqs", "5"])
    assert rc == 0


def test_main_accepts_argv(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """D4：main 接受 argv 参数（可注入单测，原 main() 不接受）。

    返回有 n_success 的结果（非空跑），验 argv 解析正确。
    """
    import eval.load_test as lt

    captured = {}

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        captured["concs"] = concurrencies
        return [{"concurrency": c, "p95": 0.5, "n_success": reqs} for c in concurrencies]

    monkeypatch.setattr(lt, "_run", _mock_run)
    rc = lt.main(["--concurrency", "10,20", "--reqs", "50"])
    assert rc == 0
    assert captured["concs"] == [10, 20]


def test_main_empty_results_exits_3(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """§5.25 D4 第 2 轮：空跑（results=[]，golden 缺失）→ return 3，不能假判门禁通过。

    与 B1 同源：空 results 时 percentile 无意义，门禁若判通过是假绿。
    """
    import eval.load_test as lt

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        return []

    monkeypatch.setattr(lt, "_run", _mock_run)
    rc = lt.main(["--concurrency", "1", "--reqs", "5", "--gate-p95", "1.0"])
    assert rc == 3


def test_main_all_failed_exits_3_not_fake_pass(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """§5.25 D4 自审 B1：服务不可达全失败 → return 3，不能因 p95=0.0 假判门禁通过。

    场景：_run_one 吞异常返回 status=0，所有梯度 latencies=[] → p95=percentile([])=0.0。
    修前：--gate-p95 1.0 下 0.0 > 1.0 = False → 打印"门禁通过"→ return 0（假绿）。
    修后：全失败（n_success=0）先判 return 3。
    """
    import eval.load_test as lt

    async def _mock_run(base_url, concurrencies, reqs, user_id, query_paths=None):
        # 模拟服务不可达：所有请求失败，latencies 空
        return [
            {
                "concurrency": c,
                "p50": 0.0,
                "p95": 0.0,
                "p99": 0.0,
                "max": 0.0,
                "n_success": 0,
                "n_fail": reqs,
            }
            for c in concurrencies
        ]

    monkeypatch.setattr(lt, "_run", _mock_run)
    # 即使指定了 --gate-p95，全失败也应 return 3 而非假判通过
    rc = lt.main(["--concurrency", "1,5", "--reqs", "10", "--gate-p95", "1.0"])
    assert rc == 3, "全失败应 return 3（基础设施），不能因 p95=0.0 假判门禁通过"

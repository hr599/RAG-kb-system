"""轻量压测脚本（M4 p95 baseline，Phase 2d）。

零新依赖（httpx+asyncio+statistics，httpx 已在主 dependencies）。不打 locust——
当前阶段只需出 p95 baseline，locust 留后续峰值 2×10min 阶段（装 [eval] 组）。

压测 /retrieve 端点（同步管线），梯度并发 [1,5,10,20,50]，每档固定请求数，算 p50/p95/p99/mean。
query 集用 smoke.jsonl（23 条抽取式易查询）+ grep_smoke.jsonl（5 条 grep 骨架）共 28 条循环抽样。

⚠ smoke 是抽取式易查询（query=chunk 子串，BM25 一击命中），p95 偏低属预期——这是
**易查询上界**，非 DoD p95<1.5s 达标证据。真实分布 p95 待 300 golden（含改写/多跳）复测。

用法（真跑需 retrieval 服务 + Milvus/ES/TEI/PG 就位）：
    # 启动 retrieval 服务（另一终端）
    uvicorn retrieval.main:app --port 8000

    # 压测（默认梯度 1,5,10,20,50，每档 200 req）
    python -m eval.load_test --base-url http://localhost:8000

    # 自定义梯度 / 请求数
    python -m eval.load_test --base-url http://localhost:8000 --concurrency 1,10 --reqs 100
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import logging
import statistics
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import httpx

from eval.run_eval import _load_golden

logger = logging.getLogger(__name__)

_SMOKE_PATH = Path(__file__).parent / "golden" / "smoke.jsonl"
_GREP_SMOKE_PATH = Path(__file__).parent / "golden" / "grep_smoke.jsonl"


def _load_queries(paths: Sequence[Path] | None = None) -> list[str]:
    """加载压测 query 集（抽 query 字段）。

    默认 smoke 23 条（extracted-phrase，BM25 强信号）+ grep_smoke 5 条（编号/代码标识符，
    触发 grep 路由）共 28 条——**易查询上界，非 DoD 达标证据**。
    传 paths（--queries）可换真实分布 golden（information/semantic/table），得可作 DoD
    证据的 p95。循环抽样。
    """
    src_paths = paths if paths is not None else (_SMOKE_PATH, _GREP_SMOKE_PATH)
    queries: list[str] = []
    for path in src_paths:
        if path.exists():
            for row in _load_golden(path):
                q = row.get("query", "").strip()
                if q:
                    queries.append(q)
    return queries


def percentile(latencies: list[float], pct: float) -> float:
    """算百分位数（p95 等）。pct ∈ (0, 100]。

    用线性插值法（numpy/Excel PERCENTILE 同款，审视复审 I1）：按 pct/100*(n-1) 算
    索引，两端线性插值。

    注意：百分位对单点尾部异常天生不敏感（数学本质）——99×0.01 + 1×10.0 的 p99
    是 0.11（线性插值与 quantiles 都是），1/100 的尾部只在 max 可见。故 _print_stats
    同时输出 max，让偶发尾延迟（如 TEI 卡死 30s）不被统计抹掉。
    """
    if not latencies:
        return 0.0
    if len(latencies) == 1:
        return latencies[0]
    s = sorted(latencies)
    # 线性插值索引：pct=95, n=100 → 索引 94.05 → 在 s[94] 和 s[95] 间插值
    rank = (pct / 100) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] + (s[hi] - s[lo]) * frac


async def _run_one(client: httpx.AsyncClient, url: str, payload: dict) -> tuple[float, int]:
    """单次 POST /retrieve，返回 (elapsed_s, status_code)。异常记 status=0。"""
    t0 = time.perf_counter()
    try:
        resp = await client.post(url, json=payload, timeout=60.0)
        elapsed = time.perf_counter() - t0
        return elapsed, resp.status_code
    except (httpx.HTTPError, OSError):
        return time.perf_counter() - t0, 0


async def _ramp(
    base_url: str,
    queries: list[str],
    user_id: str,
    concurrency: int,
    total_reqs: int,
) -> tuple[list[float], int]:
    """梯度压测：asyncio.Semaphore 限并发，循环抽样 query 发 total_reqs 个请求。

    返回 (成功的延迟列表, 失败数)。失败的请求记 log 不进 latencies（p95 只算成功的）。
    §5.25 D4 自审 B1：返回 fail_count 供 main 判"全失败→return 3"（防服务不可达时
    p95=0.0 被门禁假判通过）。
    """
    url = f"{base_url}/retrieve"
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    fail_count = 0

    async with httpx.AsyncClient() as client:

        async def _task(i: int) -> None:
            nonlocal fail_count
            payload = {
                "query": queries[i % len(queries)],
                "user_id": user_id,
                "top_k": 8,
                "use_grep": "auto",
            }
            async with sem:
                elapsed, status = await _run_one(client, url, payload)
            if status == 200:
                latencies.append(elapsed)
            else:
                fail_count += 1

        await asyncio.gather(*[_task(i) for i in range(total_reqs)])

    if fail_count:
        logger.warning("concurrency=%d: %d 个请求失败（非 200），不进 p95", concurrency, fail_count)
    return latencies, fail_count


async def _warmup(base_url: str, queries: list[str], user_id: str, n: int = 5) -> None:
    """预热：串行打 n 个请求丢弃延迟（触发 _components 懒初始化 + TEI 模型加载 + ACL 缓存）。"""
    url = f"{base_url}/retrieve"
    async with httpx.AsyncClient() as client:
        for i in range(n):
            payload = {
                "query": queries[i % len(queries)],
                "user_id": user_id,
                "top_k": 8,
                "use_grep": "auto",
            }
            with contextlib.suppress(httpx.HTTPError):  # warmup 失败不阻断（正式压测会暴露问题）
                await client.post(url, json=payload, timeout=120.0)
    print(f"预热完成（{n} 请求）\n")


def _print_stats(concurrency: int, latencies: list[float], total_reqs: int) -> None:
    """打印单档统计：p50/p95/p99/mean/max + fail 数。

    审视复审 I1：加 max 输出——p99 即使用线性插值，在极小样本（如 <20）下仍可能
    低估尾部，max 让单点尾延迟（如偶发 TEI 卡死 30s）至少可见，不被统计抹掉。
    """
    if not latencies:
        print(f"  concurrency={concurrency:>3} | 全部失败（0 成功/{total_reqs}）")
        return
    p50 = percentile(latencies, 50)
    p95 = percentile(latencies, 95)
    p99 = percentile(latencies, 99)
    mean = statistics.mean(latencies)
    mx = max(latencies)
    fail = total_reqs - len(latencies)
    print(
        f"  concurrency={concurrency:>3} | n={len(latencies):>4} "
        f"p50={p50 * 1000:>7.0f}ms p95={p95 * 1000:>7.0f}ms p99={p99 * 1000:>7.0f}ms "
        f"mean={mean * 1000:>7.0f}ms max={mx * 1000:>7.0f}ms | fail={fail}"
    )


async def _run(
    base_url: str,
    concurrencies: list[int],
    reqs: int,
    user_id: str,
    query_paths: Sequence[Path] | None = None,
) -> list[dict]:
    """跑全梯度压测。返回每梯度的统计 dict（concurrency/p50/p95/p99/mean/max/fail）。"""
    queries = _load_queries(query_paths)
    if not queries:
        print("错误：无 query 可用（smoke.jsonl 不存在？先跑 python -m eval._build_smoke）")
        return []
    # 标注 query 集来源：默认 smoke（易查询上界，非 DoD 证据）vs 自定义 --queries（真实分布）
    q_label = "默认 smoke+grep（易查询上界，非 DoD 证据）" if query_paths is None else "自定义真实分布 golden"
    print(f"query 集：{len(queries)} 条（{q_label}，循环抽样）")
    print(f"压测目标：{base_url}/retrieve | user={user_id} | 每档 {reqs} req\n")

    await _warmup(base_url, queries, user_id)

    banner = "梯度压测（smoke 易查询上界）" if query_paths is None else "梯度压测（真实分布 golden）"
    print(f"{banner:=^72}")
    results: list[dict] = []
    for c in concurrencies:
        latencies, fail_count = await _ramp(base_url, queries, user_id, c, reqs)
        _print_stats(c, latencies, reqs)
        results.append(
            {
                "concurrency": c,
                "p50": percentile(latencies, 50),
                "p95": percentile(latencies, 95),
                "p99": percentile(latencies, 99),
                "max": max(latencies) if latencies else 0.0,
                "n_success": len(latencies),
                "n_fail": fail_count,
            }
        )
    print()
    return results


def main(argv: Sequence[str] | None = None) -> int:
    """§5.25 D4：main 接受 argv（可注入单测）+ --gate-p95 门禁 + 退出码 3（基础设施）。"""
    parser = argparse.ArgumentParser(description="M4 p95 压测（轻量自写，零新依赖）")
    parser.add_argument("--base-url", default="http://localhost:8000", help="retrieval 服务地址")
    parser.add_argument(
        "--concurrency",
        default="1,5,10,20,50",
        help="并发梯度（逗号分隔，默认 1,5,10,20,50）",
    )
    parser.add_argument("--reqs", type=int, default=200, help="每档请求数（默认 200）")
    parser.add_argument("--user", default="u_admin", help="压测用户（默认 u_admin 全权限）")
    parser.add_argument(
        "--queries",
        default=None,
        help="query 集 golden 路径（逗号分隔）。默认 smoke+grep_smoke（易查询上界）；"
        "传真实分布 golden 得 DoD 级 p95 证据",
    )
    parser.add_argument(
        "--gate-p95",
        type=float,
        default=None,
        help="§5.25 D4：p95 门禁阈值（秒）。指定后，任一梯度 p95 超阈值则 return 2",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    concurrencies = [int(x.strip()) for x in args.concurrency.split(",")]
    query_paths = (
        [Path(p.strip()) for p in args.queries.split(",")] if args.queries else None
    )
    try:
        results = asyncio.run(
            _run(args.base_url, concurrencies, args.reqs, args.user, query_paths)
        )
    except (ConnectionError, OSError) as e:
        print(
            f"基础设施不可达：{type(e).__name__}: {e}。检查 retrieval 服务是否在线。",
            file=sys.stderr,
        )
        return 3

    # §5.25 D4 自审 B1：服务不可达时 _run_one 吞异常返回 status=0，latencies 空 → p95=0.0。
    # 若不判全失败，门禁会把 p95=0.0 假判通过（违背 §5.24 退出码意图）。
    # 第 2 轮：空跑（results=[]，golden 文件缺失）也是假绿——扩展守卫覆盖空列表。
    # 全失败或空跑（无成功请求）→ return 3（基础设施不可达 / 配置错误）。
    if not results or all(r.get("n_success", 0) == 0 for r in results):
        print(
            "压测未产生有效结果（全失败或无 query）。检查 retrieval 服务是否在线、"
            "golden 文件是否存在。",
            file=sys.stderr,
        )
        return 3

    # §5.25 D4：p95 门禁
    if args.gate_p95 is not None:
        failed = [r for r in results if r.get("p95", 0) > args.gate_p95]
        if failed:
            print(
                f"门禁未通过：p95 > {args.gate_p95}s 的梯度："
                + ", ".join(f"c={r['concurrency']}(p95={r['p95']:.3f}s)" for r in failed),
                file=sys.stderr,
            )
            return 2
        print(f"门禁通过：所有梯度 p95 ≤ {args.gate_p95}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

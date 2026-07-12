"""Milvus dense 索引查询 ef 调优探针（progress §5.25 D3）。

§5.20 发现单请求头号瓶颈是 Milvus dense（冷查询 3546ms）。本探针扫一组 efSearch 值，
测各值下的 recall@10 + p95，找 recall/延迟的甜区。

只调查询 ef（运行时 search param，无需重建索引）。建索引参数（M/efConstruction）的调优
需 drop+recreate+reindex 26 万 chunk，成本高，不在本探针范围。

用法（真跑需本机 Milvus + ES + TEI + PG 在线）：
    python -m index._milvus_tune_probe --golden eval/golden/smoke.jsonl
    python -m index._milvus_tune_probe --smoke --ef-values 64,128,256,512
"""

from __future__ import annotations

import argparse
import logging
import statistics
import time
from collections.abc import Sequence
from pathlib import Path

logger = logging.getLogger(__name__)


def _tune_one_ef(golden, *, ef_base: int, k: int, warmup: int = 3) -> dict:  # type: ignore[no-untyped-def]
    """用指定 ef_base 跑一遍 golden，返回 recall@10 + 延迟统计。

    构造一个 MilvusVectorStore（search_ef_base=ef_base），跑 golden，统计每查询延迟。
    warmup 前 N 条丢弃（触发懒加载 + 模型 load）。
    """
    from authz.core import AclChecker
    from eval.run_eval import _admin_user
    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from retrieval.core import RetrieveConfig, retrieve
    from retrieval.rerank import TEIReranker

    settings = get_settings()
    session_local = get_sessionmaker()
    from parse.storage import MinioParsedStorage

    storage = MinioParsedStorage(settings)
    embedder = TEIEmbedder.from_settings(settings)
    # 关键：用指定 ef_base 构造 store
    vector_store = MilvusVectorStore(
        settings.milvus_host,
        settings.milvus_port,
        collection=settings.milvus_collection,
        dim=settings.embed_dim,
        enable_sparse=settings.index_enable_sparse,
        search_ef_base=ef_base,
    )
    vector_store.ensure_collection()
    fulltext_store = ElasticFullTextStore.from_settings(settings)
    reranker = TEIReranker.from_settings(settings)
    checker = AclChecker()
    cfg = RetrieveConfig.from_settings(settings)
    cfg.top_k = max(k, cfg.top_k)
    cfg.use_grep = "auto"
    user = _admin_user()

    latencies: list[float] = []
    hits_per_query: list[list] = []  # type: ignore[type-arg]
    session = session_local()
    try:
        for i, qa in enumerate(golden):
            t0 = time.perf_counter()
            result = retrieve(
                session=session,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                fulltext_store=fulltext_store,
                reranker=reranker,
                checker=checker,
                user=user,
                query=qa["query"],
                cfg=cfg,
            )
            elapsed = time.perf_counter() - t0
            if i >= warmup:
                latencies.append(elapsed)
            hits_per_query.append(result.hits)
    finally:
        session.close()

    # recall@10（chunk 粒度）
    from eval.run_eval import compute_metrics

    metrics = compute_metrics(golden, hits_per_query, k)
    return {
        "ef_base": ef_base,
        "recall@10_chunk": metrics[f"recall@{k}_chunk"],
        "mrr_chunk": metrics["mrr_chunk"],
        "p50": _percentile(latencies, 50),
        "p95": _percentile(latencies, 95),
        "mean": statistics.mean(latencies) if latencies else 0.0,
        "n": len(latencies),
    }


def _percentile(data: list[float], pct: float) -> float:
    """线性插值百分位（对齐 eval/load_test.py 的 percentile 实现）。"""
    if not data:
        return 0.0
    s = sorted(data)
    if len(s) == 1:
        return s[0]
    rank = (pct / 100) * (len(s) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(s) - 1)
    frac = rank - lo
    return s[lo] * (1 - frac) + s[hi] * frac


def main(argv: Sequence[str] | None = None) -> int:  # type: ignore[no-untyped-def]
    parser = argparse.ArgumentParser(description="Milvus dense 查询 ef 调优（§5.25 D3）")
    parser.add_argument("--smoke", action="store_true", help="用内置 smoke 集")
    parser.add_argument("--golden", type=Path, help="golden jsonl 路径")
    parser.add_argument("--k", type=int, default=10, help="recall@k 的 k")
    parser.add_argument(
        "--ef-values",
        default="64,128,256,512",
        help="逗号分隔的 ef_base 值（默认 64,128,256,512）",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.WARNING, format="%(asctime)s %(levelname)s %(message)s")

    smoke_path = Path(__file__).parent.parent / "eval" / "golden" / "smoke.jsonl"
    path = args.golden or (smoke_path if args.smoke else None)
    if path is None or not path.exists():
        print(f"golden 文件不存在：{path}")
        return 1

    from eval.run_eval import _load_golden

    golden = _load_golden(path)
    ef_values = [int(x.strip()) for x in args.ef_values.split(",")]

    print(f"Milvus ef 调优（n={len(golden)}, k={args.k}, ef_values={ef_values}）")
    print(
        f"\n{'ef_base':>8} {'recall@10':>10} {'mrr':>8} {'p50_ms':>8} {'p95_ms':>8} {'mean_ms':>8}"
    )
    results = []
    for ef in ef_values:
        r = _tune_one_ef(golden, ef_base=ef, k=args.k)
        results.append(r)
        print(
            f"{r['ef_base']:>8} {r['recall@10_chunk']:>10.4f} {r['mrr_chunk']:>8.4f} "
            f"{r['p50'] * 1000:>8.0f} {r['p95'] * 1000:>8.0f} {r['mean'] * 1000:>8.0f}"
        )

    # 找甜区（recall 最高且 p95 < 1500ms）
    candidates = [r for r in results if r["p95"] < 1.5]
    if candidates:
        best = max(candidates, key=lambda r: r["recall@10_chunk"])
        print(
            f"\n甜区推荐：ef_base={best['ef_base']}（recall={best['recall@10_chunk']:.4f}, "
            f"p95={best['p95'] * 1000:.0f}ms）"
        )
    else:
        print("\n所有 ef 值 p95 均 >1.5s，需考虑 Milvus 资源/部署调优")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

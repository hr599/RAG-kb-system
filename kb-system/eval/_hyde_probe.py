"""HyDE 语义价值验证 A/B 探针（progress §5.25 D2）。

对比 hyde_mode=off vs always 的 recall@10/MRR 差值，验证 always-on HyDE 融合臂是否真改善语义型查询。

设计意图：HyDE 只对"BM25 必 miss 的语义型查询"有提升空间（首轮 refused 才触发）。
smoke 集是抽取式易查询（BM25 已命中），HyDE 无提升空间——须用语义型 golden 或难例集。
本脚本跑同一批 query 两次（hyde off vs on），输出 per-query 差值 + 汇总。

用法（真跑需本机栈 + LiteLLM 在线）：
    python -m eval._hyde_probe --golden eval/golden/semantic.jsonl --k 10
    python -m eval._hyde_probe --smoke --k 10  # smoke 无提升空间，仅验管线连通
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from eval.run_eval import _admin_user, _load_golden, compute_metrics

logger = logging.getLogger(__name__)


def _run_one_pass(golden, *, hyde_mode: str, k: int) -> dict:  # type: ignore[no-untyped-def]
    """跑一遍 golden（指定 hyde_mode），返回 metrics + per_query_hits。

    复用 run_eval 的组件构造逻辑，但抽出来以便 A/B 两遍用不同 hyde_mode。
    """
    from authz.core import AclChecker
    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage
    from retrieval.core import RetrieveConfig, retrieve
    from retrieval.rerank import TEIReranker

    settings = get_settings()
    session_local = get_sessionmaker()
    storage = MinioParsedStorage(settings)
    embedder = TEIEmbedder.from_settings(settings)
    vector_store = MilvusVectorStore.from_settings(settings)
    fulltext_store = ElasticFullTextStore.from_settings(settings)
    reranker = TEIReranker.from_settings(settings)
    checker = AclChecker()
    cfg = RetrieveConfig.from_settings(settings)
    cfg.top_k = max(k, cfg.top_k)
    cfg.use_grep = "auto"
    cfg.hyde_mode = hyde_mode
    hyde_generator = None
    if hyde_mode != "off":
        from gen.client import LiteLLMGenerator
        from retrieval.hyde import LiteLLMHydeGenerator

        hyde_generator = LiteLLMHydeGenerator(LiteLLMGenerator.from_settings(settings))

    user = _admin_user()
    per_query_hits: list[list] = []  # type: ignore[type-arg]
    per_query_refused: list[bool] = []
    session = session_local()
    try:
        for qa in golden:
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
                hyde_generator=hyde_generator,
            )
            per_query_hits.append(result.hits)
            per_query_refused.append(result.refused)
    finally:
        session.close()
    metrics = compute_metrics(golden, per_query_hits, k)
    return {"metrics": metrics, "hits": per_query_hits, "refused": per_query_refused}


def run_ab_comparison(golden, *, k: int = 10) -> dict:  # type: ignore[no-untyped-def]
    """A/B 对比：hyde_mode=off vs always，返回两套 metrics + per-query 差值。

    纯编排函数（组件构造在 _run_one_pass 内）。供 main 与测试调用。
    """
    logger.info("A/B 对比开始：先跑 hyde_mode=off（baseline）...")
    baseline = _run_one_pass(golden, hyde_mode="off", k=k)
    logger.info("再跑 hyde_mode=always（首轮融合 hypo-dense 臂）...")
    hyde_on = _run_one_pass(golden, hyde_mode="always", k=k)

    # per-query 差值：哪些 query HyDE 救回来了（baseline 0 命中 → hyde 命中）
    per_query_diff = []
    for i, qa in enumerate(golden):
        b_hits = baseline["hits"][i]
        h_hits = hyde_on["hits"][i]
        gold_chunks = set(qa.get("gold_chunk_ids", []))
        b_hit = bool(gold_chunks & {str(h.chunk_id) for h in b_hits}) if gold_chunks else False
        h_hit = bool(gold_chunks & {str(h.chunk_id) for h in h_hits}) if gold_chunks else False
        if b_hit != h_hit:
            per_query_diff.append(
                {
                    "qid": qa.get("qid", f"q{i}"),
                    "query": qa.get("query", ""),
                    "baseline_hit": b_hit,
                    "hyde_hit": h_hit,
                    "delta": "rescued" if h_hit and not b_hit else "lost",
                }
            )
    return {
        "baseline_metrics": baseline["metrics"],
        "hyde_metrics": hyde_on["metrics"],
        "per_query_diff": per_query_diff,
    }


def main(argv: Sequence[str] | None = None) -> int:  # type: ignore[no-untyped-def]
    parser = argparse.ArgumentParser(description="HyDE 语义价值 A/B 验证（§5.25 D2）")
    parser.add_argument(
        "--smoke", action="store_true", help="用内置 smoke 集（无提升空间，仅验连通）"
    )
    parser.add_argument("--golden", type=Path, help="语义型 golden jsonl 路径")
    parser.add_argument("--k", type=int, default=10, help="recall@k 的 k")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    smoke_path = Path(__file__).parent / "golden" / "smoke.jsonl"
    path = args.golden or (smoke_path if args.smoke else None)
    if path is None:
        parser.error("必须指定 --smoke 或 --golden <path>")
    if not path.exists():
        print(f"golden 文件不存在：{path}")
        return 1

    golden = _load_golden(path)
    print(f"A/B 对比（n={len(golden)}, k={args.k}）：")
    try:
        result = run_ab_comparison(golden, k=args.k)
    except Exception as e:  # noqa: BLE001
        # 复用 run_eval 的基础设施异常判定（§5.24 退出码三段）
        from eval.run_eval import _INFRA_EXC

        if isinstance(e, _INFRA_EXC):
            print(f"基础设施不可达：{type(e).__name__}: {e}")
            return 3
        raise

    b = result["baseline_metrics"]
    h = result["hyde_metrics"]
    print("\n=== 汇总 ===")
    print(f"{'指标':<20} {'baseline':>10} {'hyde':>10} {'delta':>10}")
    for key in [f"recall@{args.k}_chunk", "mrr_chunk", f"ndcg@{args.k}_chunk"]:
        bv = b.get(key, "N/A")
        hv = h.get(key, "N/A")
        delta = (
            f"{hv - bv:+.4f}"
            if isinstance(bv, float | int) and isinstance(hv, float | int)
            else "N/A"
        )
        print(f"{key:<20} {bv:>10} {hv:>10} {delta:>10}")

    rescued = [d for d in result["per_query_diff"] if d["delta"] == "rescued"]
    lost = [d for d in result["per_query_diff"] if d["delta"] == "lost"]
    print(f"\nHyDE 救回 {len(rescued)} 条查询，丢失 {len(lost)} 条")
    for d in rescued[:5]:
        print(f"  + rescued: {d['qid']} {d['query'][:50]}")
    for d in lost[:5]:
        print(f"  - lost:    {d['qid']} {d['query'][:50]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

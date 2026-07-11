"""检索评估 runner（M4 Phase 1，sanity 观测非门禁）。

跑 golden 集过 retrieve()，算 recall@10 / MRR（doc 粒度）。作 u_admin（clearance=2、
grp_admin）——本轮 golden 作检索质量 sanity，用高权限用户隔离"检索质量"与"ACL 过滤"
两件事（ACL 隔离另由 越权对照 验证）。

⚠ 300 全量 golden + 专项集 + CI 门禁（recall@10≥0.90 阻断 PR）留后续阶段。smoke 集是
抽取式易查询（验证检索管线连通），非改写/语义难例，指标偏高属预期。

用法（真跑需 Milvus/ES/TEI/PG）：
    python -m eval.run_eval --smoke
    python -m eval.run_eval --golden eval/golden/smoke.jsonl --k 10
"""

from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Sequence
from pathlib import Path

from authz.core import AclChecker, User
from eval.metrics import mean_recall_at_k, mrr
from ingest.config import get_settings
from retrieval.core import RetrieveConfig, retrieve

logger = logging.getLogger(__name__)

_SMOKE_PATH = Path(__file__).parent / "golden" / "smoke.jsonl"


def _load_golden(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _admin_user() -> User:
    """评估主体：全密级、admin 组 + 各来源组（隔离检索质量与 ACL）。"""
    return User(
        user_id="u_admin",
        groups=["grp_admin", "grp_finance", "grp_legal", "grp_rd", "grp_hr", "grp_general"],
        clearance=2,
    )


def run_eval(golden: list[dict], *, k: int = 10) -> dict:
    """跑 golden，返回 {recall@k, mrr, n}。真跑连外部服务。"""
    from index.embedder import TEIEmbedder
    from index.es_store import ElasticFullTextStore
    from index.milvus_store import MilvusVectorStore
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage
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
    cfg.top_k = max(k, cfg.top_k)  # 至少取到 k 条以算 recall@k
    user = _admin_user()

    golds: list[list[str]] = []
    rankeds: list[list[str]] = []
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
            )
            # doc 粒度、保序去重
            seen: set[str] = set()
            ranked_docs: list[str] = []
            for h in result.hits:
                if h.doc_id not in seen:
                    seen.add(h.doc_id)
                    ranked_docs.append(h.doc_id)
            golds.append(qa["gold_doc_ids"])
            rankeds.append(ranked_docs)
    finally:
        session.close()

    return {
        f"recall@{k}": round(mean_recall_at_k(golds, rankeds, k), 4),
        "mrr": round(mrr(golds, rankeds), 4),
        "n": len(golden),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4 检索评估（sanity，非门禁）")
    parser.add_argument("--smoke", action="store_true", help="用内置 smoke 集")
    parser.add_argument("--golden", type=Path, help="golden jsonl 路径")
    parser.add_argument("--k", type=int, default=10, help="recall@k 的 k（默认 10）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    path = args.golden or (_SMOKE_PATH if args.smoke else None)
    if path is None:
        parser.error("必须指定 --smoke 或 --golden <path>")
    if not path.exists():
        print(f"golden 文件不存在：{path}（先跑 python -m eval._build_smoke 生成）")
        return 1

    golden = _load_golden(path)
    metrics = run_eval(golden, k=args.k)
    print(f"评估结果（{path.name}, n={metrics['n']}）: {metrics}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

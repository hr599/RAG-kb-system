"""索引 CLI 入口（镜像 chunk/cli.py 风格）。

用法：
    # 索引单文档
    python -m index.cli --doc-id <UUID>

    # 批量索引某来源已切分文档
    python -m index.cli --batch --source cninfo --limit 20

    # 索引所有已切分文档
    python -m index.cli --batch --limit 2000

    # 双索引对账
    python -m index.cli --reconcile

    # 本地 sqlite + 内存索引（离线冒烟，不连 Milvus/ES/TEI）
    python -m index.cli --batch --sqlite test.db --fake

幂等：status=indexed 自动跳过；重索引先 delete_by_doc 再双写（index_one 内部保证）。
真跑需 Milvus/ES/TEI 就位；--fake 用内存索引 + 哈希 embedder 走通逻辑。
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from index.core import get_chunked_doc_ids, get_indexed_doc_ids
from index.reconcile import reconcile
from index.runner import run_acl_refresh, run_index_batch
from ingest.config import get_settings
from ingest.models import Base

logger = logging.getLogger(__name__)


def _setup(args):  # type: ignore[no-untyped-def]
    """构造 (SessionLocal, storage, embedder, vector_store, fulltext_store)。"""
    settings = get_settings()
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        from parse.storage import InMemoryParsedStorage

        storage = InMemoryParsedStorage()
    else:
        from ingest.db import get_sessionmaker
        from parse.storage import MinioParsedStorage

        SessionLocal = get_sessionmaker()
        storage = MinioParsedStorage(settings)

    if args.fake:
        from index.embedder import FakeEmbedder
        from index.es_store import InMemoryFullTextStore
        from index.milvus_store import InMemoryVectorStore

        embedder = FakeEmbedder(dim=settings.embed_dim, enable_sparse=settings.index_enable_sparse)
        vector_store = InMemoryVectorStore()
        fulltext_store = InMemoryFullTextStore()
    else:
        from index.embedder import TEIEmbedder
        from index.es_store import ElasticFullTextStore
        from index.milvus_store import MilvusVectorStore

        embedder = TEIEmbedder.from_settings(settings)
        vector_store = MilvusVectorStore.from_settings(settings)
        fulltext_store = ElasticFullTextStore.from_settings(settings)

    return SessionLocal, storage, embedder, vector_store, fulltext_store


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3 索引 CLI（embedding + 双写 Milvus/ES + 对账）")
    parser.add_argument("--doc-id", type=UUID, help="索引单个文档")
    parser.add_argument("--batch", action="store_true", help="批量索引所有待索引文档")
    parser.add_argument("--source", type=str, help="按来源过滤")
    parser.add_argument("--limit", type=int, default=2000, help="批量最多处理数（默认 2000）")
    parser.add_argument(
        "--reconcile", action="store_true", help="双索引对账（PG×ES 硬核 + Milvus 弱参考）"
    )
    parser.add_argument(
        "--milvus-tolerance",
        type=int,
        default=0,
        help="对账时 Milvus num_entities 近似值的容差（默认 0 严格；>0 吸收 compaction 滞后）",
    )
    parser.add_argument(
        "--refresh-acl",
        action="store_true",
        help="把 doc.acl_groups 刷进 ES（ACL-only，不重 embed；progress B1）",
    )
    parser.add_argument(
        "--fake", action="store_true", help="用内存索引 + 哈希 embedder（离线冒烟）"
    )
    parser.add_argument("--sqlite", type=Path, help="用 sqlite 文件库（本地调试）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if not args.doc_id and not args.batch and not args.reconcile and not args.refresh_acl:
        parser.error("必须指定 --doc-id 或 --batch 或 --reconcile 或 --refresh-acl")

    SessionLocal, storage, embedder, vector_store, fulltext_store = _setup(args)
    session = SessionLocal()
    try:
        if args.reconcile:
            r = reconcile(
                session, vector_store, fulltext_store, milvus_tolerance=args.milvus_tolerance
            )
            print(
                f"对账: PG={r.pg_indexed} Milvus={r.milvus} ES={r.es} "
                f"consistent={r.consistent} {r.detail}"
            )
            return 0 if r.consistent else 2

        if args.refresh_acl:
            if args.doc_id:
                doc_ids = [args.doc_id]
            else:
                doc_ids = get_indexed_doc_ids(session, source=args.source, limit=args.limit)
            if not doc_ids:
                print("无已索引文档可刷新 ACL")
                return 0
            n = run_acl_refresh(session=session, fulltext_store=fulltext_store, doc_ids=doc_ids)
            print(f"ACL 刷新完成: refreshed={n} / total={len(doc_ids)}")
            return 0

        if args.doc_id:
            doc_ids = [args.doc_id]
        else:
            doc_ids = get_chunked_doc_ids(session, source=args.source, limit=args.limit)

        if not doc_ids:
            print("无待索引文档")
            return 0

        stats = run_index_batch(
            session=session,
            storage=storage,
            embedder=embedder,
            vector_store=vector_store,
            fulltext_store=fulltext_store,
            doc_ids=doc_ids,
        )
        print(
            f"索引完成: total={stats.total} indexed={stats.indexed} "
            f"skipped={stats.skipped} failed={stats.failed} "
            f"chunks={stats.total_indexed_chunks}"
        )
        if stats.paused:
            print(f"⚠ 因失败率 {stats.failure_rate:.1%} 超阈值暂停")
        return 0
    except Exception:
        logger.exception("索引运行失败")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())

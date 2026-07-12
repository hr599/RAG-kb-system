"""检索 CLI（镜像 index/cli.py 风格）——单查询冒烟。

用法：
    # 真跑（需 Milvus/ES/TEI/PG 就位）
    python -m retrieval.cli --query "公司主要控股参股公司" --user u_finance_mgr

    # 越权隔离对照（grp_rd 用户看不到 grp_finance 年报）
    python -m retrieval.cli --query "公司主要控股参股公司" --user u_rd

    # 离线冒烟（内存索引 + 哈希 embedder + 假 rerank，不连外部服务）
    python -m retrieval.cli --query "test" --user u_admin --fake --sqlite t.db

真跑连接串用环境变量覆盖（localhost 映射端口），同 index.cli。
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from authz.core import AclChecker, load_user
from ingest.config import get_settings
from ingest.models import Base
from retrieval.core import RetrieveConfig, retrieve

logger = logging.getLogger(__name__)


def _setup(args):  # type: ignore[no-untyped-def]
    """构造 (SessionLocal, storage, embedder, vector_store, fulltext_store, reranker)。"""
    settings = get_settings()
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        session_local = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        from parse.storage import InMemoryParsedStorage

        storage = InMemoryParsedStorage()
    else:
        from ingest.db import get_sessionmaker
        from parse.storage import MinioParsedStorage

        session_local = get_sessionmaker()
        storage = MinioParsedStorage(settings)

    if args.fake:
        from index.embedder import FakeEmbedder
        from index.es_store import InMemoryFullTextStore
        from index.milvus_store import InMemoryVectorStore
        from retrieval.rerank import FakeReranker

        embedder = FakeEmbedder(dim=settings.embed_dim, enable_sparse=settings.index_enable_sparse)
        vector_store = InMemoryVectorStore()
        fulltext_store = InMemoryFullTextStore()
        reranker = FakeReranker()
    else:
        from index.embedder import TEIEmbedder
        from index.es_store import ElasticFullTextStore
        from index.milvus_store import MilvusVectorStore
        from retrieval.rerank import TEIReranker

        embedder = TEIEmbedder.from_settings(settings)
        vector_store = MilvusVectorStore.from_settings(settings)
        fulltext_store = ElasticFullTextStore.from_settings(settings)
        reranker = TEIReranker.from_settings(settings)

    return session_local, storage, embedder, vector_store, fulltext_store, reranker


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M4 检索 CLI（混合检索 + 三层 ACL + rerank）")
    parser.add_argument("--query", required=True, help="查询串")
    parser.add_argument("--user", required=True, help="用户 ID（如 u_finance_mgr / u_rd）")
    parser.add_argument("--top-k", type=int, default=8, help="返回条数（默认 8）")
    parser.add_argument("--fake", action="store_true", help="内存索引 + 哈希 embedder + 假 rerank")
    parser.add_argument("--sqlite", type=Path, help="用 sqlite 文件库（本地调试）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    settings = get_settings()
    cfg = RetrieveConfig.from_settings(settings)
    cfg.top_k = args.top_k

    session_local, storage, embedder, vector_store, fulltext_store, reranker = _setup(args)
    session = session_local()
    try:
        user = load_user(session, args.user)
        print(f"用户 {user.user_id} groups={user.groups} clearance={user.clearance}")
        result = retrieve(
            session=session,
            storage=storage,
            embedder=embedder,
            vector_store=vector_store,
            fulltext_store=fulltext_store,
            reranker=reranker,
            checker=AclChecker(),
            user=user,
            query=args.query,
            cfg=cfg,
        )
        print(
            f"候选={result.n_candidates} 返回={len(result.hits)} "
            f"acl_filtered={result.n_acl_filtered} "
            f"truncated_by_acl={result.truncated_by_acl} "
            f"truncated_by_fuse_top={result.truncated_by_fuse_top} "
            f"refused={result.refused}"
        )
        for i, h in enumerate(result.hits, 1):
            preview = h.text.replace("\n", " ")[:80]
            print(f"[{i}] score={h.score:.3f} doc={h.doc_id[:8]} type={h.chunk_type} :: {preview}")
        return 0
    except Exception:
        logger.exception("检索运行失败")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())

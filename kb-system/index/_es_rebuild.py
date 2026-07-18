"""ES 全文索引重建（不 embed，只从 PG+MinIO 读文本 → bulk_index 到 ES）。

场景：kb_chunks ES 索引损坏/被删，但 Milvus dense 向量还在。只需补 ES 的 BM25 全文索引，
无需重新 embed（省 ~100 分钟）。从 PG 查可索引 chunk 元数据 + MinIO 读文本 → es_store.bulk_index。

用法：
    python -m index._es_rebuild                 # 全量重建 ES（续传：checkpoint 跳过已完成 doc）
    python -m index._es_rebuild --limit 50      # 只处理 50 篇 doc（验证用）
    python -m index._es_rebuild --batch 100     # 每批 100 doc bulk_index（默认 100）
"""

from __future__ import annotations

import argparse
import logging
import os
import time

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session

from index.es_store import EsChunk

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s: %(message)s")

CHECKPOINT = os.path.join(os.path.dirname(__file__), "..", ".es_rebuild.ckpt")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--batch", type=int, default=100, help="每批 doc 数（bulk_index 粒度）")
    parser.add_argument("--limit", type=int, default=0, help="只处理前 N 篇 doc（0=全量）")
    args = parser.parse_args()

    from ingest.config import get_settings
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    engine = create_engine(settings.database_url)
    storage = MinioParsedStorage(settings)

    # ES store（复用 _components 的已初始化实例，或新建）
    from index.es_store import ElasticFullTextStore

    fts = ElasticFullTextStore.from_settings(settings)
    fts.ensure_index()
    logger.info("ES ensure_index 完成")

    sess = Session(engine)
    # 查所有可索引的 current 文档（status=indexed）
    stmt = select(Document).where(
        Document.is_current.is_(True), Document.status == "indexed"
    ).order_by(Document.doc_id)
    if args.limit:
        stmt = stmt.limit(args.limit)
    docs = sess.scalars(stmt).all()
    logger.info("待重建 ES 文档数: %d", len(docs))

    # 续传：跳过 checkpoint 里已完成的
    done = set()
    if os.path.exists(CHECKPOINT):
        with open(CHECKPOINT) as f:
            done = {line.strip() for line in f if line.strip()}
        logger.info("checkpoint 已完成 %d 篇，续传跳过", len(done))

    total_indexed = 0
    t0 = time.perf_counter()
    batch_esdocs: list[EsChunk] = []
    batch_docs: list[str] = []
    docs_done_this_run = 0

    for doc in docs:
        if str(doc.doc_id) in done:
            continue
        # 从 MinIO 读该 doc 的 chunks.jsonl
        try:
            recs = storage.read_chunks(doc.doc_id)
        except Exception as e:
            logger.warning("doc %s 读 chunks 失败，跳过: %s", doc.doc_id, e)
            continue
        # 可索引 chunk 判定（同 index_one 的 _indexable_chunks）
        # 需查 PG 拿该 doc 的 chunk 元数据（is_parent/is_duplicate/chunk_type）
        # MinIO chunks.jsonl 无 chunk_id（只有 seq），用 seq 关联 PG Chunk
        chunk_by_seq = {
            c.seq: c
            for c in sess.scalars(
                select(Chunk).where(Chunk.doc_id == doc.doc_id)
            ).all()
        }
        acl_groups = list(doc.acl_groups or [])
        for rec in recs:
            seq = rec.get("seq")
            c = chunk_by_seq.get(seq)
            if c is None:
                continue
            if c.is_parent or c.is_duplicate or c.chunk_type in ("figure",):
                continue
            text = rec.get("text", "")
            if not text.strip():
                continue
            batch_esdocs.append(
                EsChunk(
                    chunk_id=str(c.chunk_id),
                    doc_id=str(doc.doc_id),
                    text=text,
                    source=doc.source,
                    chunk_type=c.chunk_type,
                    classification=doc.classification,
                    tenant_id=doc.tenant_id,
                    acl_groups=acl_groups,
                )
            )
        batch_docs.append(str(doc.doc_id))

        # 每 batch 篇 bulk_index 一次
        if len(batch_docs) >= args.batch:
            fts.bulk_index(batch_esdocs)
            total_indexed += len(batch_esdocs)
            for did in batch_docs:
                done.add(did)
            with open(CHECKPOINT, "a") as f:
                for did in batch_docs:
                    f.write(did + "\n")
            elapsed = time.perf_counter() - t0
            logger.info(
                "进度: %d/%d doc, %d chunk, %.0fs, %.0f chunk/s",
                docs_done_this_run + len(batch_docs), len(docs),
                total_indexed, elapsed, total_indexed / elapsed if elapsed > 0 else 0,
            )
            batch_esdocs = []
            batch_docs = []
            docs_done_this_run += args.batch

    # 尾批
    if batch_esdocs:
        fts.bulk_index(batch_esdocs)
        total_indexed += len(batch_esdocs)
        for did in batch_docs:
            done.add(did)
            with open(CHECKPOINT, "a") as f:
                for did in batch_docs:
                    f.write(did + "\n")

    elapsed = time.perf_counter() - t0
    logger.info("=== 完成: %d chunk 入 ES, 耗时 %.0fs = %.1f 分钟", total_indexed, elapsed, elapsed / 60)
    sess.close()


if __name__ == "__main__":
    # 延迟 import（避免顶层触发组件初始化）
    from ingest.models import Chunk, Document

    main()

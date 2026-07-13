"""Milvus 重建脚本单测：sqlite + InMemory 替身，不依赖真实 Milvus/TEI/MinIO。

口径核验重点：重建只写 indexed_at IS NOT NULL AND NOT parent AND NOT dup AND
NOT figure 的 chunk（对齐 reconcile.count_pg_indexed），不碰 ES、不改 PG 状态。
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.orm import Session

from chunk.core import chunk_one
from index._milvus_rebuild import rebuild_milvus
from index.core import index_one
from index.embedder import FakeEmbedder
from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from ingest.models import Chunk, Document
from parse.storage import InMemoryParsedStorage

# 复用 test_index_core 的多类型 md（含 parent/child/table/figure）
_MD = (
    "# 报告\n\n## 第一节 经营分析\n\n"
    + ("这是一段足够长的经营分析正文内容。" * 60)
    + "\n\n## 第二节 财务\n\n| 项 | 值 |\n| --- | --- |\n| 收入 | 100 |\n| 利润 | 20 |\n"
    + "\n\n## 第三节 图示\n\n如图：\n\n![趋势](assets/f1.png)\n\n完。"
)


def _make_indexed_doc(
    session: Session, storage: InMemoryParsedStorage, vs, fts, emb, source="cninfo"
) -> Document:
    """造一个已 index_one 的文档（chunk 有 indexed_at，doc.status=indexed）。"""
    sha = f"rb{uuid4().hex[:59]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        status="parsed",
        acl_groups=["g_public"],
        classification=0,
        tenant_id="default",
    )
    session.add(doc)
    session.flush()
    storage.write_content_md(doc.doc_id, _MD)
    chunk_one(session=session, storage=storage, doc_id=doc.doc_id)
    session.commit()
    index_one(
        session=session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    session.commit()
    return doc


def _stores():
    return FakeEmbedder(dim=64), InMemoryVectorStore(), InMemoryFullTextStore()


def test_rebuild_fresh_drops_then_recreates(db_session: Session) -> None:
    """--fresh 先 drop 再 ensure_collection（验证 drop_collection 被调 + ensured 重置再设）。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb)
    assert vs.count() > 0  # index_one 写过

    # 模拟 Milvus 数据丢失：清空但保留 collection 状态
    vs._rows.clear()

    stats = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=None, fresh=True
    )
    assert vs.dropped is True  # --fresh → drop_collection 被调
    assert vs.ensured is True  # drop 后 ensure_collection 重建
    assert stats.rebuilt_docs == 1
    assert vs.count() > 0  # 重新写入了向量


def test_rebuild_default_does_not_drop(db_session: Session) -> None:
    """默认续传模式不 drop（保护已灌入的向量，热关机后重跑安全）。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb)
    vs._rows.clear()  # 模拟丢失

    rebuild_milvus(session=db_session, storage=st, embedder=emb, vector_store=vs)
    assert vs.dropped is False  # 默认不 drop
    assert vs.count() > 0  # 仍全量灌入（Milvus 为空 → 全部视作缺失）


def test_rebuild_resume_skips_checkpointed_docs(db_session: Session, tmp_path) -> None:
    """续传：checkpoint 里的 doc 整篇跳过、不重复 embed，未记的补齐。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc1 = _make_indexed_doc(db_session, st, vs, fts, emb, source="cninfo")
    doc2 = _make_indexed_doc(db_session, st, vs, fts, emb, source="arxiv")
    vs._rows.clear()  # 模拟丢失
    ckpt = tmp_path / "ckpt"
    ckpt.write_text(str(doc1.doc_id) + "\n", encoding="utf-8")  # 假装 doc1 已完成

    stats = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, checkpoint_path=str(ckpt)
    )
    assert stats.skipped_present_docs == 1  # doc1 在 checkpoint → 跳过
    assert stats.rebuilt_docs == 1  # doc2 补齐
    # 只灌了 doc2 的 chunk
    assert all(r.doc_id == str(doc2.doc_id) for r in vs._rows.values())
    # doc2 完成后也写进 checkpoint 了
    assert str(doc2.doc_id) in ckpt.read_text(encoding="utf-8")


def test_rebuild_writes_checkpoint_and_reruns_skip(db_session: Session, tmp_path) -> None:
    """成功灌入的 doc flush 后写 checkpoint，重跑即整篇跳过、不重复灌。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc = _make_indexed_doc(db_session, st, vs, fts, emb)
    vs._rows.clear()
    ckpt = tmp_path / "ckpt"

    s1 = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, checkpoint_path=str(ckpt)
    )
    assert s1.rebuilt_docs == 1
    assert str(doc.doc_id) in ckpt.read_text(encoding="utf-8")
    n = vs.count()

    s2 = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, checkpoint_path=str(ckpt)
    )
    assert s2.rebuilt_docs == 0
    assert s2.skipped_present_docs == 1
    assert vs.count() == n  # 未重复灌


def test_rebuild_uses_load_false(db_session: Session) -> None:
    """重建走 ensure_collection(load=False)——不 load，规避 Milvus "Loading 50%" 死等坑。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb)
    vs._rows.clear()

    captured = {}
    orig = vs.ensure_collection

    def spy(load: bool = True) -> None:
        captured["load"] = load
        return orig(load=load)

    vs.ensure_collection = spy  # type: ignore[method-assign]
    rebuild_milvus(session=db_session, storage=st, embedder=emb, vector_store=vs)
    assert captured.get("load") is False  # 重建不 load


def test_rebuild_fresh_resets_checkpoint(db_session: Session, tmp_path) -> None:
    """--fresh 清空 checkpoint 并 drop，无视旧进度全量重来。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc = _make_indexed_doc(db_session, st, vs, fts, emb)
    ckpt = tmp_path / "ckpt"
    ckpt.write_text(str(doc.doc_id) + "\n", encoding="utf-8")  # 旧进度
    vs._rows.clear()

    stats = rebuild_milvus(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        checkpoint_path=str(ckpt),
        fresh=True,
    )
    assert vs.dropped is True  # --fresh → drop
    assert stats.rebuilt_docs == 1  # 无视旧 checkpoint → 重灌
    assert stats.skipped_present_docs == 0


def test_rebuild_doc_batch_stops_early(db_session: Session, tmp_path) -> None:
    """--doc-batch N 处理 N 篇未完成的 doc 后停，checkpoint 让下一批续上。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb, source="cninfo")
    _make_indexed_doc(db_session, st, vs, fts, emb, source="arxiv")
    _make_indexed_doc(db_session, st, vs, fts, emb, source="github")
    vs._rows.clear()  # 三篇全缺失
    ckpt = tmp_path / "ckpt"

    s1 = rebuild_milvus(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        doc_batch=2,
        checkpoint_path=str(ckpt),
    )
    assert s1.rebuilt_docs == 2  # 只处理 2 篇
    assert s1.scanned_all is False  # 还有剩
    assert s1.batch_full is True

    # 再跑一批：checkpoint 跳过前 2 篇，补完剩下的，这次扫到底
    s2 = rebuild_milvus(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        doc_batch=2,
        checkpoint_path=str(ckpt),
    )
    assert s2.rebuilt_docs == 1  # 剩 1 篇
    assert s2.skipped_present_docs == 2  # 前两篇在 checkpoint → 跳过
    assert s2.scanned_all is True  # 扫到底了 → 灌完信号


def test_rebuild_stats_tracks_counts(db_session: Session) -> None:
    """重建统计正确：rebuilt_docs/total_chunks 计数。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc1 = _make_indexed_doc(db_session, st, vs, fts, emb, source="cninfo")
    doc2 = _make_indexed_doc(db_session, st, vs, fts, emb, source="arxiv")

    vs._rows.clear()  # 模拟丢失
    stats = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=None
    )
    assert stats.total_docs == 2
    assert stats.rebuilt_docs == 2
    assert stats.skipped_docs == 0
    assert stats.failed_docs == 0
    assert stats.total_chunks > 0
    # 两个文档的 chunk 都写入了
    doc1_chunks = sum(1 for r in vs._rows.values() if r.doc_id == str(doc1.doc_id))
    doc2_chunks = sum(1 for r in vs._rows.values() if r.doc_id == str(doc2.doc_id))
    assert doc1_chunks > 0 and doc2_chunks > 0


def test_rebuild_respects_indexable_filter(db_session: Session) -> None:
    """重建排除 parent/duplicate/figure chunk（对齐 index_one 口径）。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb)

    # 记录 index_one 写的 chunk 数（已排除 parent/dup/figure）
    n_indexed = vs.count()
    assert n_indexed > 0

    vs._rows.clear()  # 模拟丢失
    rebuild_milvus(session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=None)
    # 重建后 chunk 数 == index_one 当初写的数（同一口径）
    assert vs.count() == n_indexed


def test_rebuild_excludes_non_indexed_chunks(db_session: Session) -> None:
    """重建只写 indexed_at IS NOT NULL 的 chunk（对齐 reconcile 口径）。

    若手动造一个 indexed_at=NULL 的可索引 chunk（非 parent/dup/figure），
    重建不应写入它（reconcile 基数也不含它）。
    """
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc = _make_indexed_doc(db_session, st, vs, fts, emb)
    n_before = vs.count()

    # 造一个 indexed_at=NULL 的孤儿 chunk（非 parent/dup/figure，但没被 index_one 标过）
    orphan = Chunk(
        chunk_id=uuid4(),
        doc_id=doc.doc_id,
        seq=9999,
        token_count=10,
        chunk_type="text",
        md_uri=f"kb-parsed/{doc.doc_id}/content.md",
        is_parent=False,
        is_duplicate=False,
        indexed_at=None,  # 关键：未索引
    )
    db_session.add(orphan)
    db_session.commit()

    vs._rows.clear()
    rebuild_milvus(session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=None)
    # 重建数不变——孤儿 chunk（indexed_at=NULL）被排除
    assert vs.count() == n_before
    assert str(orphan.chunk_id) not in vs._rows


def test_rebuild_dry_run_no_write(db_session: Session) -> None:
    """--dry-run 不调 drop/upsert，只统计缺失 chunk 数。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb)
    vs._rows.clear()  # 模拟丢失 → 有缺失 chunk 可统计
    rows_before = len(vs._rows)
    dropped_before = vs.dropped

    stats = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, dry_run=True
    )
    assert stats.total_chunks > 0  # 统计了缺失 chunk 数
    assert vs.dropped == dropped_before  # 没调 drop
    assert len(vs._rows) == rows_before  # 没写


def test_rebuild_doc_limit(db_session: Session) -> None:
    """--limit N 只处理前 N 个文档。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    _make_indexed_doc(db_session, st, vs, fts, emb, source="cninfo")
    _make_indexed_doc(db_session, st, vs, fts, emb, source="arxiv")
    _make_indexed_doc(db_session, st, vs, fts, emb, source="github")

    vs._rows.clear()
    stats = rebuild_milvus(
        session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=2
    )
    assert stats.total_docs == 2  # 只处理 2 个
    assert stats.rebuilt_docs == 2


def test_rebuild_does_not_touch_pg_status(db_session: Session) -> None:
    """重建不改 PG 的 doc.status / chunk.indexed_at（只读元数据）。"""
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()
    doc = _make_indexed_doc(db_session, st, vs, fts, emb)
    status_before = doc.status
    # 记录所有 chunk 的 indexed_at
    indexed_at_before = {
        c.chunk_id: c.indexed_at for c in db_session.query(Chunk).filter(Chunk.doc_id == doc.doc_id)
    }

    vs._rows.clear()
    rebuild_milvus(session=db_session, storage=st, embedder=emb, vector_store=vs, doc_limit=None)

    db_session.refresh(doc)
    assert doc.status == status_before  # 仍是 indexed（未被改）
    for c in db_session.query(Chunk).filter(Chunk.doc_id == doc.doc_id):
        assert c.indexed_at == indexed_at_before[c.chunk_id]  # indexed_at 未被改

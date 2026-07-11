"""index_one 核心单测：sqlite + InMemory 索引 + FakeEmbedder，不依赖 Milvus/ES/TEI。"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.orm import Session

from chunk.core import chunk_one
from index.core import (
    get_chunked_doc_ids,
    get_indexed_doc_ids,
    index_one,
    refresh_acl_one,
)
from index.embedder import FakeEmbedder
from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from index.reconcile import reconcile
from ingest.models import Chunk, Document
from parse.storage import InMemoryParsedStorage

# 含大 section（parent+child）+ 表格 + 图片，覆盖 indexable 过滤各类型
_MD = (
    "# 报告\n\n## 第一节 经营分析\n\n"
    + ("这是一段足够长的经营分析正文内容。" * 60)
    + "\n\n## 第二节 财务\n\n| 项 | 值 |\n| --- | --- |\n| 收入 | 100 |\n| 利润 | 20 |\n"
    + "\n\n## 第三节 图示\n\n如图：\n\n![趋势](assets/f1.png)\n\n完。"
)


def _make_chunked_doc(
    session: Session, storage: InMemoryParsedStorage, md: str = _MD, source="cninfo"
):
    sha = f"idx{uuid4().hex[:59]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        status="parsed",
        acl_groups=["g_public", "g_finance"],
        classification=0,
        tenant_id="default",
    )
    session.add(doc)
    session.flush()
    storage.write_content_md(doc.doc_id, md)
    chunk_one(session=session, storage=storage, doc_id=doc.doc_id)
    session.commit()
    return doc


def _stores():
    return FakeEmbedder(dim=64), InMemoryVectorStore(), InMemoryFullTextStore()


def test_index_one_chunked_to_indexed(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)
    emb, vs, fts = _stores()
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()

    assert r.indexed and r.n_indexed > 0
    assert db_session.get(Document, doc.doc_id).status == "indexed"
    # 双写条数一致
    assert vs.count() == r.n_indexed
    assert fts.count() == r.n_indexed


def test_indexable_filter_excludes_parent_figure_dup(db_session: Session) -> None:
    """parent / figure / is_duplicate 均不进索引（H2/H4 口径）。"""
    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)

    all_chunks = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)))
    # 标一个 text 子块为 dup
    dup = next(c for c in all_chunks if c.chunk_type == "text" and not c.is_parent)
    dup.is_duplicate = True
    db_session.commit()

    expected = [
        c for c in all_chunks if not c.is_parent and not c.is_duplicate and c.chunk_type != "figure"
    ]
    parents = {str(c.chunk_id) for c in all_chunks if c.is_parent}
    figures = {str(c.chunk_id) for c in all_chunks if c.chunk_type == "figure"}
    assert parents and figures, "样例应含 parent 与 figure"

    emb, vs, fts = _stores()
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()

    assert r.n_indexed == len(expected)
    indexed_ids = set(vs._rows.keys())
    assert not (indexed_ids & parents), "parent 不应进索引"
    assert not (indexed_ids & figures), "figure 不应进索引"
    assert str(dup.chunk_id) not in indexed_ids, "dup 不应进索引"
    # 被索引的 chunk 标 indexed_at
    for c in db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)):
        should = not c.is_parent and not c.is_duplicate and c.chunk_type != "figure"
        assert (c.indexed_at is not None) == should


def test_reindex_is_idempotent(db_session: Session) -> None:
    """重索引（复位 chunked）先 delete_by_doc 再双写，计数不翻倍。"""
    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)
    emb, vs, fts = _stores()
    r1 = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()
    n1 = vs.count()

    doc.status = "chunked"  # 复位触发重索引
    db_session.commit()
    r2 = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()
    assert vs.count() == n1 == r1.n_indexed == r2.n_indexed
    assert fts.count() == n1


def test_skip_guards(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    emb, vs, fts = _stores()

    # missing
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=uuid4(),
    )
    assert r.skipped and r.reason == "missing"

    # not_chunked（parsed）
    sha = f"p{uuid4().hex[:62]}"
    d_parsed = Document(sha256=sha, logical_key=sha, source="cninfo", status="parsed")
    db_session.add(d_parsed)
    db_session.commit()
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=d_parsed.doc_id,
    )
    assert r.skipped and r.reason == "not_chunked"

    # already indexed
    doc = _make_chunked_doc(db_session, st)
    doc.status = "indexed"
    db_session.commit()
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    assert r.skipped and r.reason == "already"

    # not_current
    doc2 = _make_chunked_doc(db_session, st)
    doc2.is_current = False
    db_session.commit()
    r = index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc2.doc_id,
    )
    assert r.skipped and r.reason == "not_current"


def test_get_chunked_doc_ids_filters_current(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    d1 = _make_chunked_doc(db_session, st, source="cninfo")
    d2 = _make_chunked_doc(db_session, st, source="github")
    d2.is_current = False  # 老版本不纳入待索引
    db_session.commit()
    ids = get_chunked_doc_ids(db_session)
    assert d1.doc_id in ids and d2.doc_id not in ids
    assert get_chunked_doc_ids(db_session, source="cninfo") == [d1.doc_id]


def test_reconcile_consistent_and_inconsistent(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)
    emb, vs, fts = _stores()
    index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()

    r = reconcile(db_session, vs, fts)
    assert r.consistent and r.pg_indexed == r.milvus == r.es > 0

    # 制造不一致：ES 删一个 doc
    fts._docs.pop(next(iter(fts._docs)))
    r2 = reconcile(db_session, vs, fts)
    assert not r2.consistent and "差异" in r2.detail


def test_refresh_acl_updates_es_without_reindex(db_session: Session) -> None:
    """B1：refresh_acl_one 把 doc.acl_groups 刷进 ES，不改条数、不重 embed。"""
    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)
    emb, vs, fts = _stores()
    index_one(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    db_session.commit()
    n_es = fts.count()
    n_vs = vs.count()

    # 模拟赋权后（documents.acl_groups 变更）刷 ES
    doc.acl_groups = ["grp_finance", "grp_admin"]
    db_session.commit()
    ok = refresh_acl_one(session=db_session, fulltext_store=fts, doc_id=doc.doc_id)
    assert ok
    # ES 每个 chunk 的 acl_groups 已更新；条数、Milvus 不变
    assert fts.count() == n_es
    assert vs.count() == n_vs
    for d in fts._docs.values():
        if d.doc_id == str(doc.doc_id):
            assert d.acl_groups == ["grp_finance", "grp_admin"]

    # not_current 文档不刷新
    doc.is_current = False
    db_session.commit()
    assert refresh_acl_one(session=db_session, fulltext_store=fts, doc_id=doc.doc_id) is False


def test_get_indexed_doc_ids_filters_current(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    d1 = _make_chunked_doc(db_session, st, source="cninfo")
    d1.status = "indexed"
    d2 = _make_chunked_doc(db_session, st, source="github")
    d2.status = "indexed"
    d2.is_current = False
    db_session.commit()
    ids = get_indexed_doc_ids(db_session)
    assert d1.doc_id in ids and d2.doc_id not in ids

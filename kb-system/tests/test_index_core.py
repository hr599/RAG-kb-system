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
from index.runner import run_acl_refresh
from ingest.models import Chunk, DocAcl, Document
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

    # 制造 ES 偏差（硬核不一致，不受 tolerance 吸收）
    fts._docs.pop(next(iter(fts._docs)))
    r2 = reconcile(db_session, vs, fts)
    assert not r2.consistent
    assert "ES" in r2.detail and "硬核" in r2.detail


def test_reconcile_milvus_drift_absorbed_by_tolerance(db_session: Session) -> None:
    """S2：Milvus 弱参考——num_entities 偏差由 milvus_tolerance 吸收。

    PG×ES 硬核相等时，Milvus 近似偏差在容差内判一致、超容差判不一致。
    """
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
    r0 = reconcile(db_session, vs, fts)
    n = r0.milvus
    assert r0.pg_indexed == r0.es  # 硬核相等前提

    # 制造 Milvus 偏差 1（模拟 num_entities 滞后）
    from index.milvus_store import VectorRow

    vs._rows["__phantom__"] = VectorRow(
        chunk_id="__phantom__",
        dense=[0.0] * 1024,
        sparse={},
        doc_id=str(doc.doc_id),
        tenant_id="default",
        classification=0,
    )
    # milvus_tolerance=0 → Milvus 偏差致不一致
    r1 = reconcile(db_session, vs, fts, milvus_tolerance=0)
    assert not r1.consistent
    assert r1.milvus == n + 1
    assert "Milvus" in r1.detail
    # milvus_tolerance=1 → 吸收 Milvus 偏差，判一致（PG×ES 仍硬核相等）
    r2 = reconcile(db_session, vs, fts, milvus_tolerance=1)
    assert r2.consistent


def test_reconcile_es_drift_not_absorbed_by_tolerance(db_session: Session) -> None:
    """S2：ES 是硬核——即便 milvus_tolerance 很大，ES 偏差仍判不一致。

    这正是弱化 Milvus 对账的要点：ES 精确 count 必须与 PG 严格相等，无容差。
    """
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

    # 制造 ES 偏差（删一条）——即便 milvus_tolerance=1000，ES 硬核不等仍判不一致
    fts._docs.pop(next(iter(fts._docs)))
    r = reconcile(db_session, vs, fts, milvus_tolerance=1000)
    assert not r.consistent
    assert "ES" in r.detail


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

    # 模拟赋权后（documents.acl_groups + doc_acl 表同步变更）刷 ES
    doc.acl_groups = ["grp_finance", "grp_admin"]
    db_session.query(DocAcl).filter(DocAcl.doc_id == doc.doc_id).delete()
    for g in ["grp_finance", "grp_admin"]:
        db_session.add(DocAcl(doc_id=doc.doc_id, group_id=g, perm=1))
    db_session.commit()
    acl_ver_before = doc.acl_version
    ok = refresh_acl_one(session=db_session, fulltext_store=fts, doc_id=doc.doc_id)
    assert ok
    # ES 每个 chunk 的 acl_groups 已更新；条数、Milvus 不变
    assert fts.count() == n_es
    assert vs.count() == n_vs
    for d in fts._docs.values():
        if d.doc_id == str(doc.doc_id):
            # R1：refresh 从 doc_acl 表派生（sorted），顺序是字母序非插入序
            assert d.acl_groups == ["grp_admin", "grp_finance"]
    # C3：refresh 后 bump acl_version（第 3 层缓存失效不变量）
    assert doc.acl_version == acl_ver_before + 1

    # not_current 文档不刷新
    doc.is_current = False
    db_session.commit()
    assert refresh_acl_one(session=db_session, fulltext_store=fts, doc_id=doc.doc_id) is False


def test_refresh_acl_derives_from_doc_acl_not_column(db_session: Session) -> None:
    """R1（§5.23）：refresh_acl_one 从 doc_acl 表派生 groups，不信任 Document.acl_groups 列。

    双真值源根因：原 refresh_acl_one 读 doc.acl_groups 列写 ES。若 M5 撤销只改 doc_acl 表
    （删一行）不同步列 → 列是旧值 → ES 第 2 层用过期组 → 撞红线②。修复：从 doc_acl 表派生，
    列与表不一致时以表为准 + 纠正列（一致性校验）。

    本测试：列设旧值 ["grp_finance"]，doc_acl 表是 ["grp_finance","grp_admin"] → refresh 后
    ES 拿到表派生值 ["grp_finance","grp_admin"]，且列被同步纠正。删派生改回读列就会红。
    """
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

    # 列设旧值（模拟"只改表没同步列"的 bug 场景）
    doc.acl_groups = ["grp_finance"]
    # doc_acl 表是权威新值（grp_finance + grp_admin）
    db_session.query(DocAcl).filter(DocAcl.doc_id == doc.doc_id).delete()
    for g in ["grp_admin", "grp_finance"]:
        db_session.add(DocAcl(doc_id=doc.doc_id, group_id=g, perm=1))
    db_session.commit()

    ok = refresh_acl_one(session=db_session, fulltext_store=fts, doc_id=doc.doc_id)
    assert ok

    # R1 核心：ES 拿到的是 doc_acl 表派生值（排序后），而非列的旧值
    for d in fts._docs.values():
        if d.doc_id == str(doc.doc_id):
            assert d.acl_groups == ["grp_admin", "grp_finance"], (
                "ES 应从 doc_acl 表派生，而非读旧列"
            )
    # 一致性校验：列被同步纠正为表派生值（refresh_acl_one 已改 doc.acl_groups，未 commit）
    assert list(doc.acl_groups) == ["grp_admin", "grp_finance"], "列应被同步纠正"


def test_run_acl_refresh_persists_acl_version_across_session(
    sqlite_engine, db_session: Session
) -> None:
    """S1：run_acl_refresh 的 acl_version bump 必须跨 session 持久化。

    原假绿：同 session 读断言通过，但 run_acl_refresh 默认不 commit → CLI 退出后
    acl_version 丢失 → 第 3 层 AclChecker 缓存不失效 → 权限撤销无法即时生效（撞红线2）。
    本测试关掉 session A、开 session B 重查，抓"不 commit"的回归。
    """
    from sqlalchemy.orm import sessionmaker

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
    acl_ver_before = db_session.get(Document, doc.doc_id).acl_version

    # 改 acl_groups 后跑 run_acl_refresh（真跑入口）
    db_session.get(Document, doc.doc_id).acl_groups = ["grp_finance", "grp_admin"]
    db_session.commit()
    run_acl_refresh(session=db_session, fulltext_store=fts, doc_ids=[doc.doc_id])

    # 关掉 session A，开全新 session B（同 engine，数据持久）重查
    doc_id = doc.doc_id
    db_session.close()
    SessionB = sessionmaker(bind=sqlite_engine, future=True)
    sb = SessionB()
    try:
        doc_b = sb.get(Document, doc_id)
        assert doc_b is not None
        # S1 核心：acl_version bump 已落库（若 run_acl_refresh 没 commit，这里仍是旧值）
        assert doc_b.acl_version == acl_ver_before + 1, (
            "acl_version bump 未持久化——run_acl_refresh 缺 commit，撞红线2"
        )
    finally:
        sb.close()


def test_run_acl_refresh_commit_each_false_also_persists(
    sqlite_engine, db_session: Session
) -> None:
    """S1 兜底：commit_each=False 时，循环结束的最终 commit 仍保证 acl_version 落库。"""
    from sqlalchemy.orm import sessionmaker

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
    acl_ver_before = db_session.get(Document, doc.doc_id).acl_version

    run_acl_refresh(session=db_session, fulltext_store=fts, doc_ids=[doc.doc_id], commit_each=False)

    doc_id = doc.doc_id
    db_session.close()
    SessionB = sessionmaker(bind=sqlite_engine, future=True)
    sb = SessionB()
    try:
        doc_b = sb.get(Document, doc_id)
        assert doc_b.acl_version == acl_ver_before + 1
    finally:
        sb.close()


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

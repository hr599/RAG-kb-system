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


# ── run_reconcile_job（§5.24 对账 job 化）──────────────────────────────
# 落 job_log 表 + 三态（ok/mismatch/error）+ 跨 session 持久化验证
from index.reconcile import run_reconcile_job  # noqa: E402
from ingest.models import JobLog  # noqa: E402


def test_run_reconcile_job_consistent_persists(db_session: Session) -> None:
    """一致对账落 job_log 一行 status=ok + 三方计数 + 跨 session 可读。"""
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
    expected = vs.count()

    r = run_reconcile_job(db_session, vs, fts)
    assert r.consistent and r.job_status == "ok"

    rows = list(db_session.scalars(select(JobLog).where(JobLog.job_type == "reconcile")))
    assert len(rows) == 1
    row = rows[0]
    assert row.status == "ok"
    assert row.consistent is True
    assert row.pg_count == row.es_count == row.milvus_count == expected
    assert row.milvus_tolerance == 0  # 默认严格
    assert row.started_at <= row.finished_at


def test_run_reconcile_job_mismatch_persists(db_session: Session) -> None:
    """不一致对账落 status=mismatch + detail 含原因。"""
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
    # 制造 ES 偏差（硬核不一致）
    fts._docs.pop(next(iter(fts._docs)))

    r = run_reconcile_job(db_session, vs, fts)
    assert not r.consistent and r.job_status == "mismatch"

    row = db_session.scalars(select(JobLog).where(JobLog.job_type == "reconcile")).one()
    assert row.status == "mismatch"
    assert row.consistent is False
    assert "ES" in (row.detail or "")


def test_run_reconcile_job_persist_false_no_row(db_session: Session) -> None:
    """persist=False 不落库（测试用路径）——返回结果仍带 job_status。"""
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

    r = run_reconcile_job(db_session, vs, fts, persist=False)
    assert r.job_status == "ok"
    rows = list(db_session.scalars(select(JobLog)))
    assert len(rows) == 0


def test_run_reconcile_job_error_persists_then_reraises(db_session: Session) -> None:
    """异常时落 status=error 记录后向上抛（不吞异常）——运维能查 job 为何挂。"""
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

    # 让 vector_store.count() 抛异常（模拟 Milvus 不可达）
    import pytest

    class _ExplodingStore:
        def count(self):
            raise RuntimeError("milvus unreachable")

    with pytest.raises(RuntimeError, match="milvus unreachable"):
        run_reconcile_job(db_session, _ExplodingStore(), fts)

    rows = list(db_session.scalars(select(JobLog).where(JobLog.job_type == "reconcile")))
    assert len(rows) == 1
    assert rows[0].status == "error"
    assert "milvus unreachable" in (rows[0].detail or "")


def test_run_reconcile_job_persists_across_session(db_session: Session, sqlite_engine) -> None:
    """job_log 真落库（非 session 内存）——跨 session 读得到（验 S1 同款假绿陷阱）。"""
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

    run_reconcile_job(db_session, vs, fts)
    db_session.close()

    # 新 session 读——若 commit 没生效则读不到（S1 同款陷阱）
    sb = sessionmaker(bind=sqlite_engine, future=True)()
    try:
        rows = list(sb.scalars(select(JobLog).where(JobLog.job_type == "reconcile")))
        assert len(rows) == 1
        assert rows[0].status == "ok"
    finally:
        sb.close()


def test_run_index_batch_commit_each_false_also_persists(
    db_session: Session, sqlite_engine
) -> None:
    """兜底 commit（§5.24 对齐 run_acl_refresh）：commit_each=False 时 indexed_at/status 跨 session 可读。

    原先 run_index_batch 循环结束无 finally commit（与 run_acl_refresh 不对称），
    commit_each=False 下最后的 indexed_at 改动会随 session 退出丢失——与 S1 同款陷阱。
    """
    from sqlalchemy.orm import sessionmaker

    from index.runner import run_index_batch

    st = InMemoryParsedStorage()
    doc = _make_chunked_doc(db_session, st)
    emb, vs, fts = _stores()

    run_index_batch(
        session=db_session,
        storage=st,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_ids=[doc.doc_id],
        commit_each=False,
    )
    db_session.close()

    # 新 session 读——若兜底 commit 没生效则 status/indexed_at 未落库
    sb = sessionmaker(bind=sqlite_engine, future=True)()
    try:
        doc_b = sb.get(Document, doc.doc_id)
        assert doc_b.status == "indexed"
        chunks = list(sb.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)))
        assert any(c.indexed_at is not None for c in chunks)
    finally:
        sb.close()


def test_run_index_batch_commit_each_false_atomic_rollback_on_error(
    db_session: Session, sqlite_engine
) -> None:
    """审视 I2：commit_each=False 异常路径无条件 rollback，回滚 session 内所有未提交改动。

    场景：doc_ok 先成功 index_one（内部已设 status=indexed，但 commit_each=False 未 per-doc
    commit）；doc_bad 的 upsert 抛异常 → 异常路径无条件 rollback（session 级全量，非 savepoint）。
    结果：doc_ok 的成功改动也被回滚（status 回到 chunked）。

    语义说明：这是 session 级 rollback（回滚到 transaction 起点），**非** all-or-nothing
    整批原子——若批内 doc_5 失败后 doc_6-10 成功，doc_6-10 仍会被兜底 commit 落库。
    本测试覆盖 2-doc 特例（恰好 doc_ok 是失败前唯一成功文档）。

    防 I2 假绿：若删异常路径的 session.rollback()，doc_ok 的改动会被兜底 commit 落库
    （status=indexed），此测试的 ok_id 断言变红（已 mutation 验证）。
    """
    from sqlalchemy.orm import sessionmaker

    from index.runner import run_index_batch

    st = InMemoryParsedStorage()
    doc_ok = _make_chunked_doc(db_session, st)
    doc_bad = _make_chunked_doc(db_session, st)
    db_session.commit()

    # 让 doc_bad 的 vector_store.upsert 抛异常（第 2 次调用 = doc_bad）
    call_count = {"n": 0}
    orig_upsert = InMemoryVectorStore.upsert

    def _flaky_upsert(self, rows, *a, **k):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        if call_count["n"] == 2:  # 第二次（doc_bad）抛异常
            raise RuntimeError("simulated index failure")
        return orig_upsert(self, rows, *a, **k)

    emb, vs, fts = _stores()
    InMemoryVectorStore.upsert = _flaky_upsert  # type: ignore[method-assign]
    ok_id, bad_id = doc_ok.doc_id, doc_bad.doc_id
    try:
        run_index_batch(
            session=db_session,
            storage=st,
            embedder=emb,
            vector_store=vs,
            fulltext_store=fts,
            doc_ids=[ok_id, bad_id],
            commit_each=False,
        )
    finally:
        InMemoryVectorStore.upsert = orig_upsert  # type: ignore[method-assign]
    db_session.close()

    sb = sessionmaker(bind=sqlite_engine, future=True)()
    try:
        # 核心断言：doc_ok 成功 index_one 但因 doc_bad 失败触发整批 rollback，status 回 chunked。
        # 删异常路径的 rollback() → doc_ok 的改动被兜底 commit 落库 → status=indexed → 此断言红。
        assert sb.get(Document, ok_id).status == "chunked", (
            "commit_each=False 异常路径 rollback：doc_bad 失败应触发 session rollback，doc_ok 未提交改动也回滚"
        )
        # doc_bad 失败，status 仍是 chunked（index_one 异常前未改 status）
        assert sb.get(Document, bad_id).status == "chunked"
    finally:
        sb.close()

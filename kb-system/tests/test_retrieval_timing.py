"""retrieve() 分阶段耗时埋点测试（Phase 2d 跟进）。

§5.19 压测定位"TEI embed+rerank 是并发瓶颈"，但缺单请求内各阶段（embed/bm25/grep/dense/
rrf/acl/rerank/attach）的耗时分解——无法判断单请求瓶颈到底在哪。本测试验 retrieve() 在
RetrieveResult.timings 里填充各阶段耗时（秒），供 load_test/调试定位。

设计：timings 是 RetrieveResult 的可选字段（dict[str, float]），测试断言关键字段被填充且
值非负。不验绝对值（随机器负载波动），只验"有值 + 非负 + 关键阶段齐全"。
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.orm import Session

from authz.core import AclChecker, User
from chunk.core import chunk_one
from index.core import index_one
from index.embedder import FakeEmbedder
from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from ingest.models import DocAcl, Document
from parse.storage import InMemoryParsedStorage
from retrieval.core import RetrieveConfig, retrieve
from retrieval.rerank import FakeReranker

_MD_FINANCE = (
    "# 财报\n\n## 经营分析\n\n"
    + ("苹果 公司 本年 营收 增长 显著 利润 提升 现金流 稳健 分红 回购 。 " * 40)
    + "\n"
)


def _index_doc(session, storage, vs, fts, emb, *, md, source, acl_group):  # type: ignore[no-untyped-def]
    sha = f"par{uuid4().hex[:60]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        status="parsed",
        acl_groups=[acl_group],
        classification=0,
        tenant_id="default",
    )
    session.add(doc)
    session.flush()
    session.add(DocAcl(doc_id=doc.doc_id, group_id=acl_group, perm=1))
    storage.write_content_md(doc.doc_id, md)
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


def _setup(session):  # type: ignore[no-untyped-def]
    storage = InMemoryParsedStorage()
    vs, fts, emb = InMemoryVectorStore(), InMemoryFullTextStore(), FakeEmbedder(dim=64)
    doc = _index_doc(
        session, storage, vs, fts, emb, md=_MD_FINANCE, source="cninfo", acl_group="grp_finance"
    )
    return storage, vs, fts, emb, doc


def _do(session, storage, vs, fts, emb, user, query, **cfg_kw):  # type: ignore[no-untyped-def]
    return retrieve(
        session=session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=user,
        query=query,
        cfg=RetrieveConfig(**cfg_kw) if cfg_kw else RetrieveConfig(),
    )


def test_timings_populated_on_success(db_session: Session) -> None:
    """正常检索：timings 含各阶段耗时，值非负。

    关键阶段：embed / bm25 / dense / rerank 至少要有（grep 视 query 可能为 0/缺）。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u, "苹果 营收 增长")
    assert r.hits, "前置：应有命中"
    assert r.timings is not None, "timings 应被填充"
    # 关键阶段必须存在（含 acl：审视 R1 补强——删 timings["acl"] 会让此断言红）
    for stage in ("embed", "bm25", "dense", "acl", "rerank"):
        assert stage in r.timings, f"缺阶段 {stage}"
        assert r.timings[stage] >= 0.0, f"{stage} 耗时应非负"


def test_timings_populated_even_when_refused(db_session: Session) -> None:
    """拒答（越权隔离）场景：timings 仍填充已有阶段。

    refused 在 ACL 兜底后判定，rerank 不执行——但 embed/bm25/dense/acl 应有耗时
    （acl 在拒答早返回前已执行 core.py:204）。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=1)  # 无 grp_finance → 越权
    r = _do(db_session, storage, vs, fts, emb, u_rd, "苹果 营收 增长")
    assert r.refused
    assert r.timings is not None
    for stage in ("embed", "bm25", "dense", "acl"):
        assert stage in r.timings, f"拒答场景仍应有 {stage} 耗时"


def test_timings_includes_grep_when_used(db_session: Session) -> None:
    """use_grep=on 时 grep 阶段出现在 timings。

    强制 grep 路径走，grep 耗时应被记录。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u, "苹果 营收", use_grep="on")
    assert r.hits, "前置：grep 路径应仍有命中（验 grep 耗时非拒答路径的副产品）"
    assert r.timings is not None
    assert "grep" in r.timings, "use_grep=on 应记录 grep 耗时"
    assert r.timings["grep"] >= 0.0


def test_timings_rerank_reflects_stage(db_session: Session) -> None:
    """rerank 耗时被记录（即使 FakeReranker 是微秒级，字段也应存在且非负）。"""
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u, "苹果 营收 增长")
    assert r.hits
    assert r.timings is not None
    assert "rerank" in r.timings
    assert r.timings["rerank"] >= 0.0

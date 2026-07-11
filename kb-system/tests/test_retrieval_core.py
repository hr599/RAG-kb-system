"""retrieve() 端到端单测：InMemory 索引 + FakeEmbedder + FakeReranker，验管线 + B2 + 回填。

注：InMemoryFullTextStore 的 BM25 双替身按空白分词（无 ik），故测试正文/查询用空格分隔的
token；真 ES 用 ik 无需空格。此处只验管线/ACL/回填语义，不验中文分词与打分质量。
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

# 大 section（多 child，便于验证 parent 回填），token 用空格分隔适配 InMemory 分词
_MD_FINANCE = (
    "# 财报\n\n## 经营分析\n\n"
    + ("苹果 公司 本年 营收 增长 显著 利润 提升 现金流 稳健 分红 回购 。 " * 40)
    + "\n"
)
_MD_CODE = "# 项目\n\n## 说明\n\n" + ("开源 代码 仓库 实现 排序 算法 接口 文档 。 " * 10) + "\n"


def _index_doc(
    session: Session,
    storage: InMemoryParsedStorage,
    vs: InMemoryVectorStore,
    fts: InMemoryFullTextStore,
    emb: FakeEmbedder,
    *,
    md: str,
    source: str,
    acl_group: str,
    classification: int = 0,
) -> Document:
    sha = f"rt{uuid4().hex[:60]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        status="parsed",
        acl_groups=[acl_group],
        classification=classification,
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
    doc_fin = _index_doc(
        session, storage, vs, fts, emb, md=_MD_FINANCE, source="cninfo", acl_group="grp_finance"
    )
    doc_code = _index_doc(
        session, storage, vs, fts, emb, md=_MD_CODE, source="github", acl_group="grp_rd"
    )
    return storage, vs, fts, emb, doc_fin, doc_code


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


def test_retrieve_returns_authorized_hits_with_parent(db_session: Session) -> None:
    storage, vs, fts, emb, doc_fin, doc_code = _setup(db_session)
    u_fin = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u_fin, "苹果 营收 增长")

    assert r.hits, "应有命中"
    # 全部来自 finance 文档（code 文档被 ACL 隔离）
    assert all(h.doc_id == str(doc_fin.doc_id) for h in r.hits)
    # 大 section → child 命中应带回填 parent 上下文
    assert any(h.parent_text for h in r.hits)
    assert not r.refused


def test_b2_milvus_hit_blocked_by_layer3(db_session: Session) -> None:
    """B2 核心：dense 召回不带 acl_groups，越权文档靠第 3 层 authz.check 兜底剔除。"""
    storage, vs, fts, emb, doc_fin, doc_code = _setup(db_session)
    # grp_rd 用户查 finance 文档内容——finance 文档 dense 会被召回，但必须被剔除
    u_rd = User("u_rd", groups=["grp_rd"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u_rd, "苹果 营收 增长")

    assert all(h.doc_id != str(doc_fin.doc_id) for h in r.hits), "finance 文档不得泄漏给 grp_rd"
    assert r.truncated_by_acl, "第 3 层剔除了越权候选"


def test_top_k_caps_hits(db_session: Session) -> None:
    storage, vs, fts, emb, doc_fin, doc_code = _setup(db_session)
    u_fin = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u_fin, "苹果 营收 增长", top_k=2)
    assert len(r.hits) <= 2


def test_refused_when_no_overlap(db_session: Session) -> None:
    storage, vs, fts, emb, doc_fin, doc_code = _setup(db_session)
    u_fin = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    # 查询与 finance 文档零词重叠 → rerank top-1 分 0 < 0.3 → 拒答标志
    r = _do(db_session, storage, vs, fts, emb, u_fin, "量子 纠缠 拓扑")
    assert r.refused


def test_classification_clearance_gate(db_session: Session) -> None:
    """clearance 粗过滤：低密级用户看不到 classification 高于其 clearance 的文档。"""
    storage = InMemoryParsedStorage()
    vs, fts, emb = InMemoryVectorStore(), InMemoryFullTextStore(), FakeEmbedder(dim=64)
    doc_core = _index_doc(
        session=db_session,
        storage=storage,
        vs=vs,
        fts=fts,
        emb=emb,
        md=_MD_FINANCE,
        source="cninfo",
        acl_group="grp_finance",
        classification=2,  # 核心密级
    )
    u_low = User("u_low", groups=["grp_finance"], clearance=1)  # 密级不足
    r = _do(db_session, storage, vs, fts, emb, u_low, "苹果 营收 增长")
    assert all(h.doc_id != str(doc_core.doc_id) for h in r.hits)

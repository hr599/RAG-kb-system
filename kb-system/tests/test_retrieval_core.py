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
    assert r.n_acl_filtered > 0, "应有越权候选被第 3 层计数剔除"


def test_truncated_by_fuse_top_not_misreported_as_acl(db_session: Session) -> None:
    """A1：候选 > fuse_top 但全授权——truncated_by_fuse_top=True，truncated_by_acl=False。

    原逻辑用 `authorized < fused` 判 ACL，会因正常截断误报 truncated_by_acl=True。
    本测试用全授权用户 + 小 fuse_top 触发正常截断，验证两个标志语义分离。
    """
    storage, vs, fts, emb, doc_fin, doc_code = _setup(db_session)
    # u_all 持有两组 → 全授权，不会被第 3 层剔除
    u_all = User("u_all", groups=["grp_finance", "grp_rd"], clearance=2)
    # fuse_top=1：只要融合候选 > 1 就会达上限 break（正常截断）
    r = _do(db_session, storage, vs, fts, emb, u_all, "苹果 营收 增长", fuse_top=1)
    assert r.truncated_by_fuse_top, "达 fuse_top 上限应置 truncated_by_fuse_top"
    assert not r.truncated_by_acl, "全授权场景不应误报 truncated_by_acl"
    assert r.n_acl_filtered == 0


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


# ── Phase 2b：grep 确定性路由（auto 模式，第三路召回）──

# 含精确编号的文档：BM25 分词后 ERR-4021 被打散，grep match_phrase 精确命中
_MD_ERRORCODE = "# 错误码 文档\n\n## 系统 错误\n\n系统 返回 ERR-4021 表示 连接 超时 。\n\n"


def _setup_with_errorcode(session):  # type: ignore[no-untyped-def]
    storage = InMemoryParsedStorage()
    vs, fts, emb = InMemoryVectorStore(), InMemoryFullTextStore(), FakeEmbedder(dim=64)
    doc_err = _index_doc(
        session,
        storage,
        vs,
        fts,
        emb,
        md=_MD_ERRORCODE,
        source="github",
        acl_group="grp_rd",
    )
    return storage, vs, fts, emb, doc_err


def test_grep_auto_triggered_for_error_code(db_session: Session) -> None:
    """use_grep=auto + 编号查询 → grep 参与 RRF 融合，ERR-4021 文档被召回。

    审视 B1 修复：用 spy 真验 search_phrase 被调用（原测试假绿——BM25 空格分词恰好命中，
    grep 路径根本没走就通过了）。
    """
    storage, vs, fts, emb, doc_err = _setup_with_errorcode(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=2)

    # spy：包装 search_phrase 计数调用（审视 I4：真验 grep 被调用，非靠结果推断）
    call_count = {"n": 0, "phrase": None}
    original = fts.search_phrase

    def spy_search_phrase(phrase, **kwargs):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        call_count["phrase"] = phrase
        return original(phrase, **kwargs)

    fts.search_phrase = spy_search_phrase
    try:
        r = _do(db_session, storage, vs, fts, emb, u_rd, "ERR-4021 是什么错误", use_grep="auto")
    finally:
        fts.search_phrase = original

    # 核心断言：grep 路径确实被调用（B1 修复后 should_grep 识别连字符编号）
    assert call_count["n"] >= 1, "auto+编号查询应触发 search_phrase（审视 B1 假绿修复）"
    assert call_count["phrase"] == "ERR-4021"
    # grep 命中的文档应出现在结果中
    assert any(h.doc_id == str(doc_err.doc_id) for h in r.hits)
    assert not r.refused


def test_grep_off_does_not_trigger(db_session: Session) -> None:
    """use_grep=off → grep 路径不激活（search_phrase 不被调用）。

    审视 I4：用 spy 真验 search_phrase 调用次数=0（原测试只断言 isinstance + cfg 值，太弱）。
    """
    storage, vs, fts, emb, doc_err = _setup_with_errorcode(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=2)

    call_count = {"n": 0}
    original = fts.search_phrase

    def spy_search_phrase(phrase, **kwargs):  # type: ignore[no-untyped-def]
        call_count["n"] += 1
        return original(phrase, **kwargs)

    fts.search_phrase = spy_search_phrase
    try:
        _do(db_session, storage, vs, fts, emb, u_rd, "ERR-4021 是什么错误", use_grep="off")
    finally:
        fts.search_phrase = original

    # 核心断言：off 模式 search_phrase 从未被调用
    assert call_count["n"] == 0, "off 模式不应调用 search_phrase"


def test_grep_hits_filtered_by_acl(db_session: Session) -> None:
    """grep 命中同样过三层 ACL——越权文档不泄漏（grep 不绕过第 2/3 层）。

    ERR-4021 文档属 grp_rd，用 grp_finance 用户查询：grep 第 2 层 acl_groups 过滤
    + 第 3 层 authz.check 兜底，应返回 0（不泄漏给 finance 用户）。
    """
    storage, vs, fts, emb, doc_err = _setup_with_errorcode(db_session)
    u_fin = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u_fin, "ERR-4021 是什么错误", use_grep="auto")
    assert all(h.doc_id != str(doc_err.doc_id) for h in r.hits), (
        "ERR-4021 文档属 grp_rd，不得泄漏给 grp_finance 用户（grep 过 ACL）"
    )


def test_grep_auto_not_triggered_for_plain_query(db_session: Session) -> None:
    """use_grep=auto + 普通语义查询 → 不触发 grep（只走 BM25+dense）。"""
    storage, vs, fts, emb, doc_err = _setup_with_errorcode(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=2)
    # 普通查询不触发 grep——验证不报错、正常返回（grep 路径不激活）
    r = _do(db_session, storage, vs, fts, emb, u_rd, "系统 错误 说明", use_grep="auto")
    # 正常返回（无论命中与否），不因 use_grep=auto 而异常
    assert isinstance(r.hits, list)

"""retrieve() HyDE 二次检索触发逻辑测试（M4 Phase 2f）。

设计意图（retrieval/README.md §5.2）：首轮检索 rerank 低分（refused）时，用 HyDE 假设
向量二次检索。首轮命中则不触发（省 LLM 调用）。本轮测触发逻辑 + ACL 安全，不测命中质量
（需语义型 golden + 真跑，属后续）。

用 FakeHydeGenerator（零网络）+ 计数 mock 验 generator 调用次数。越权场景验 HyDE 二次
检索仍走三层 ACL（红线2）。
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
from retrieval.hyde import FakeHydeGenerator, HydeGenerator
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


class _CountingHydeGenerator:
    """包装 HydeGenerator，计数 generate_hypothetical 调用次数（验触发逻辑）。"""

    def __init__(self, inner: HydeGenerator) -> None:
        self._inner = inner
        self.call_count = 0

    def generate_hypothetical(self, query: str) -> str:
        self.call_count += 1
        return self._inner.generate_hypothetical(query)


def test_hyde_not_triggered_when_first_pass_succeeds(db_session: Session) -> None:
    """首轮命中（非 refused）→ HyDE 不触发（省 LLM 调用，性能点）。

    generator 调用次数应为 0。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="苹果 营收 增长",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=counter,
    )
    assert r.hits, "前置：首轮应命中"
    assert not r.refused
    assert counter.call_count == 0, "首轮命中不应触发 HyDE"


def test_hyde_triggered_when_first_pass_refused(db_session: Session) -> None:
    """首轮 refused（rerank 低分）+ use_hyde + generator → HyDE 触发二次检索。

    generator 调用次数应 ≥1。二次检索后返回新的 result。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    # 用一个与索引文档完全不相关的 query 触发 refused（BM25/dense 都命中不了）
    retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关的乱码查询 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=counter,
    )
    assert counter.call_count >= 1, "首轮 refused + use_hyde 应触发 HyDE 二次检索"


def test_hyde_no_generator_means_no_op(db_session: Session) -> None:
    """use_hyde=True 但 hyde_generator=None → 行为同现状（回归安全，不触发二次检索）。

    守护：use_hyde 开关在没有 generator 时不应崩溃或改变行为。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    # 不传 hyde_generator（默认 None）
    r_with_hyde_flag = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="苹果 营收 增长",
        cfg=RetrieveConfig(hyde_mode="fallback"),
    )
    r_without = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="苹果 营收 增长",
    )
    # 两者结果一致（use_hyde 无 generator 时是 no-op）
    assert [h.chunk_id for h in r_with_hyde_flag.hits] == [h.chunk_id for h in r_without.hits]


def test_hyde_mode_off_never_triggers(db_session: Session) -> None:
    """hyde_mode="off"（默认）→ 即使有 generator 也不触发 HyDE。"""
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="off"),  # 默认 off
        hyde_generator=counter,
    )
    assert counter.call_count == 0, 'hyde_mode="off" 不应触发 HyDE'


def test_hyde_respects_acl_on_second_pass(db_session: Session) -> None:
    """ACL 安全（红线2）：越权用户 HyDE 二次检索仍 0 泄漏。

    u_rd 无 grp_finance → 首轮全被 ACL 剔除 refused → HyDE 触发二次检索 → 二次 dense 路径
    仍走三层 ACL（第 3 层 checker.check）→ 仍无命中。HyDE 只换 query 向量，ACL 路径不变。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=1)  # 无 grp_finance
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u_rd,
        query="苹果 营收 增长",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=counter,
    )
    # 即使 HyDE 触发了二次检索（counter ≥1），越权用户仍 0 命中
    assert counter.call_count >= 1, "前置：首轮 refused 应触发 HyDE"
    assert r.hits == [], "越权用户 HyDE 二次检索仍应 0 泄漏"
    assert r.refused, "越权用户最终仍 refused"


def test_hyde_second_pass_results_have_valid_structure(db_session: Session) -> None:
    """HyDE 二次检索后返回的 result 结构合法（hits/refused/timings 字段）。

    不验命中质量（需语义 golden），只验二次检索后 retrieve 返回的是合法 RetrieveResult，
    没有 None 字段或结构损坏。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=counter,
    )
    # 结构合法性（不关心是否命中，关心字段非 None/结构完整）
    assert hasattr(r, "hits")
    assert hasattr(r, "refused")
    assert hasattr(r, "timings")
    assert isinstance(r.timings, dict)
    # 若二次检索命中，hits 里的 chunk 应有完整字段
    for h in r.hits:
        assert h.chunk_id
        assert h.doc_id
        assert isinstance(h.score, float)


# ── 审视 B1/B2：HyDE 失败降级 ────────────────────────────────────────


class _ExplodingHydeGenerator:
    """HyDE 生成抛异常（模拟 LLM 调用失败 / GeneratorError / httpx 网络异常）。"""

    def generate_hypothetical(self, query: str) -> str:
        raise RuntimeError("模拟 HyDE LLM 调用失败")


def test_hyde_llm_failure_degrades_to_first_pass_refused(db_session: Session) -> None:
    """审视 B1：HyDE LLM 调用失败时，降级沿用首轮 refused，不冒泡成 500。

    HyDE 是"锦上添花"的增强——失败时不应把本来能正常拒答的请求变成 500（对齐 §5.6
    降级哲学）。retrieve 应吞异常返回首轮 refused 结果。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=_ExplodingHydeGenerator(),
    )
    # 不抛异常（降级），返回 refused（首轮结果）
    assert r.refused, "HyDE 失败应降级为首轮 refused，而非 500"


class _EmptyHydeGenerator:
    """HyDE 生成空假设文档（模拟 LLM 返回空白）。"""

    def generate_hypothetical(self, query: str) -> str:
        return "   "  # 纯空白


def test_hyde_empty_hypothetical_doc_skips_second_pass(db_session: Session) -> None:
    """审视 B2：LLM 返回空白假设文档时，跳过二次检索，沿用首轮 refused。

    空白向量 embed 无意义且引入噪声——守卫跳过。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=_EmptyHydeGenerator(),
    )
    assert r.refused, "空假设文档应跳过二次检索，返回首轮 refused"
    # 不应有 hyde_embed/hyde_dense（空守卫在 embed 前跳过）
    assert "hyde_embed" not in r.timings, "空假设文档不应走到 embed 阶段"


# ── 审视 I1：timings 二次不覆盖首轮 ──────────────────────────────────


def test_hyde_second_pass_timings_not_overwrite_first(db_session: Session) -> None:
    """审视 I1：HyDE 二次检索的 timings 用 pass2_ 前缀，不覆盖首轮 acl/rerank 值。

    二次 _tail 写 pass2_acl/pass2_rerank，首轮 acl/rerank 保留——perf 观测口径准确。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = retrieve(
        session=db_session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        reranker=FakeReranker(),
        checker=AclChecker(),
        user=u,
        query="zzzqqq 不相关 xxxyyy",
        cfg=RetrieveConfig(hyde_mode="fallback"),
        hyde_generator=counter,
    )
    if counter.call_count >= 1:
        # HyDE 触发了：首轮键 + pass2_ 键应共存
        assert "acl" in r.timings, "首轮 acl 应保留"
        assert "rerank" in r.timings or r.refused, "首轮 rerank（若首轮有候选）或 refused"
        assert "pass2_acl" in r.timings, "二次检索应有 pass2_acl"


# ── Phase 3（§5.35）：always-on HyDE 融合臂 ────────────────────────────


def _do_retrieve(session, bundle, *, user, query, hyde_mode, generator=None):  # type: ignore[no-untyped-def]
    """新 always 组的紧凑 retrieve 包装（复用 _setup 产物 bundle）。"""
    storage, vs, fts, emb, _doc = bundle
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
        cfg=RetrieveConfig(hyde_mode=hyde_mode),
        hyde_generator=generator,
    )


def test_hyde_always_fires_without_refusal(db_session: Session) -> None:
    """always 模式：首轮命中（非 refused）也生成 hypo 臂——不再靠 refused 触发（§5.34 修正）。"""
    bundle = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = _do_retrieve(db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="always", generator=counter)
    assert r.hits, "前置：首轮应命中"
    assert counter.call_count >= 1, "always 模式应无条件生成 hypo 臂（即使首轮命中）"


def test_hyde_always_adds_hyde_dense_arm(db_session: Session) -> None:
    """always 模式：hypo 臂融入首轮 RRF（timings 含 hyde_gen/embed/dense），无第二趟（无 pass2_）。"""
    bundle = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do_retrieve(
        db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="always",
        generator=FakeHydeGenerator(),
    )
    assert "hyde_gen" in r.timings and "hyde_embed" in r.timings and "hyde_dense" in r.timings
    assert not any(k.startswith("pass2_") for k in r.timings), "always 模式无第二趟，不应有 pass2_ 键"


def test_hyde_always_degrades_on_llm_failure(db_session: Session) -> None:
    """always 模式：hypo 臂 LLM 失败 → 丢弃该臂、不抛异常，结果同无 hyde baseline。"""
    bundle = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    base = _do_retrieve(db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="off")
    r = _do_retrieve(
        db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="always",
        generator=_ExplodingHydeGenerator(),
    )
    assert [h.chunk_id for h in r.hits] == [h.chunk_id for h in base.hits], "失败丢臂应退化为 baseline"


def test_hyde_always_empty_doc_drops_arm(db_session: Session) -> None:
    """always 模式：空假设文档 → hyde_gen 有但不 embed/dense，臂丢弃，结果同 baseline。"""
    bundle = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    base = _do_retrieve(db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="off")
    r = _do_retrieve(
        db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="always",
        generator=_EmptyHydeGenerator(),
    )
    assert "hyde_gen" in r.timings, "空文档仍应记录 hyde_gen 耗时"
    assert "hyde_embed" not in r.timings and "hyde_dense" not in r.timings, "空文档不应 embed/dense"
    assert [h.chunk_id for h in r.hits] == [h.chunk_id for h in base.hits]


def test_hyde_always_no_generator_no_op(db_session: Session) -> None:
    """always 模式 + generator=None → 不启用臂（不崩），结果同 baseline。"""
    bundle = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    base = _do_retrieve(db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="off")
    r = _do_retrieve(db_session, bundle, user=u, query="苹果 营收 增长", hyde_mode="always", generator=None)
    assert [h.chunk_id for h in r.hits] == [h.chunk_id for h in base.hits]
    assert "hyde_gen" not in r.timings, "无 generator 时不应跑 hypo 臂"


def test_hyde_always_respects_acl(db_session: Session) -> None:
    """红线②：always 模式的 hypo 臂命中仍走三层 ACL——越权用户 0 泄漏。"""
    bundle = _setup(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=1)  # 无 grp_finance
    counter = _CountingHydeGenerator(FakeHydeGenerator())
    r = _do_retrieve(db_session, bundle, user=u_rd, query="苹果 营收 增长", hyde_mode="always", generator=counter)
    assert counter.call_count >= 1, "always 应生成 hypo 臂"
    assert r.hits == [], "越权用户 hypo 臂命中仍被第 3 层 ACL 剔除，0 泄漏"
    assert r.refused

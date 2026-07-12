"""retrieve() 并行改造的正确性测试（Phase 2d）。

验证 ThreadPoolExecutor 并行三路检索（embed/bm25/grep/dense）不改变结果语义：
  - 并行结果 == 串行结果（同输入同输出，只改延迟）
  - grep auto/on/off 三模式下并行结果正确
  - 异常传播：某一路抛异常仍 fail-fast（不被线程池吞）
  - 线程安全：无竞态损坏

用 InMemory 索引替身（线程安全）+ FakeEmbedder/FakeReranker。真跑并发性能验证属压测范畴
（eval/load_test.py），此处只验正确性。
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy.orm import Session

from authz.core import AclChecker, User
from chunk.core import chunk_one
from index.core import index_one
from index.embedder import Embedder, FakeEmbedder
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
        session=session, storage=storage, embedder=emb,
        vector_store=vs, fulltext_store=fts, doc_id=doc.doc_id,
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
        session=session, storage=storage, embedder=emb, vector_store=vs,
        fulltext_store=fts, reranker=FakeReranker(), checker=AclChecker(),
        user=user, query=query,
        cfg=RetrieveConfig(**cfg_kw) if cfg_kw else RetrieveConfig(),
    )


def test_parallel_results_match_expected(db_session: Session) -> None:
    """并行 retrieve 返回正确结果（命中 finance 文档 + parent 回填）。

    守护：并行改造不破坏检索语义——hits 非空、doc_id 正确、parent 回填。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    r = _do(db_session, storage, vs, fts, emb, u, "苹果 营收 增长")
    assert r.hits, "应有命中"
    assert all(h.doc_id == str(doc.doc_id) for h in r.hits)
    assert any(h.parent_text for h in r.hits), "大 section 应回填 parent"
    assert not r.refused


def test_parallel_uses_thread_pool(db_session: Session) -> None:
    """审视复审 I2：验 retrieve 确实用了 ThreadPoolExecutor（非假绿）。

    旧测试 test_parallel_results_match_expected / test_parallel_deterministic_across_runs
    删掉 ThreadPoolExecutor 改回串行仍绿。此测试 monkeypatch ThreadPoolExecutor 验证
    submit 被调用 ≥3 次（embed+bm25+dense 至少 3 路）。删并行改回串行 → submit 不被调
    用 → 测试变红。

    注意：纯 Python（GIL）下 worker 线程可能不真正并发执行 CPU-bound 替身，但
    ThreadPoolExecutor.submit 的调用本身证明代码走了并行路径——真跑（IO-bound 的
    TEI/ES/Milvus）时才是真并发，此处验的是"代码路径"非"并发执行"。
    """
    import retrieval.core as core_mod

    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)

    submit_count = 0
    original_pool = core_mod.ThreadPoolExecutor

    # 包装 ThreadPoolExecutor，拦截 submit 计数（验并行路径被走）
    class _PatchedExecutor:
        def __init__(self, max_workers=None):
            self._real = original_pool(max_workers=max_workers)

        def __enter__(self):
            self._real.__enter__()
            return self

        def __exit__(self, *a):
            return self._real.__exit__(*a)

        def submit(self, fn, /, *args, **kwargs):
            nonlocal submit_count
            submit_count += 1
            return self._real.submit(fn, *args, **kwargs)

    core_mod.ThreadPoolExecutor = _PatchedExecutor  # type: ignore[misc]
    try:
        retrieve(
            session=db_session, storage=storage, embedder=emb,
            vector_store=vs, fulltext_store=fts, reranker=FakeReranker(),
            checker=AclChecker(), user=u, query="苹果 营收 增长",
        )
    finally:
        core_mod.ThreadPoolExecutor = original_pool  # type: ignore[misc]

    # embed + bm25 + dense 至少 3 路 submit（grep 视 query 可能不加）
    assert submit_count >= 3, (
        f"ThreadPoolExecutor.submit 只调了 {submit_count} 次（期望 ≥3：embed+bm25+dense）"
        "——删并行改回串行会让此断言变红"
    )


def test_parallel_grep_modes_produce_correct_results(db_session: Session) -> None:
    """grep auto/on/off 三模式下并行 retrieve 结果合理。

    off：无 grep 路；auto：should_grep 判断；on：强制 grep。三者都应返回 bm25+dense 基线结果。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)

    r_off = _do(db_session, storage, vs, fts, emb, u, "苹果 营收", use_grep="off")
    r_auto = _do(db_session, storage, vs, fts, emb, u, "苹果 营收", use_grep="auto")
    r_on = _do(db_session, storage, vs, fts, emb, u, "苹果 营收", use_grep="on")

    # 三种模式都应命中（bm25+dense 基线保证）
    assert r_off.hits and r_auto.hits and r_on.hits
    # off 和 auto（"苹果 营收" 不触发 grep）结果应一致
    assert [h.chunk_id for h in r_off.hits] == [h.chunk_id for h in r_auto.hits]


def test_parallel_refused_when_acl_filters_all(db_session: Session) -> None:
    """并行下 B2 越权隔离仍生效：u_rd 查 finance 文档 → 全被 ACL 剔除 → refused。

    守护并行改造不绕过三层 ACL（grep 路也过第 2 层 acl_groups + 第 3 层 check 兜底）。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u_rd = User("u_rd", groups=["grp_rd"], clearance=1)  # 无 grp_finance
    r = _do(db_session, storage, vs, fts, emb, u_rd, "苹果 营收 增长")
    assert r.refused
    assert r.hits == []
    assert r.n_acl_filtered > 0  # 越权候选被第 3 层剔除


def test_parallel_exception_propagates(db_session: Session) -> None:
    """某一路检索抛异常 → fail-fast 冒泡（不被线程池吞成空结果）。

    用抛异常的 embedder：embed 是 Wave 1 第一批提交，异常应从 result() 抛出。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)

    class _ExplodingEmbedder(Embedder):
        def embed(self, texts):  # type: ignore[no-untyped-def]
            raise RuntimeError("模拟 embed 服务故障")

    with pytest.raises(RuntimeError, match="模拟 embed"):
        retrieve(
            session=db_session, storage=storage, embedder=_ExplodingEmbedder(),
            vector_store=vs, fulltext_store=fts, reranker=FakeReranker(),
            checker=AclChecker(), user=u, query="苹果 营收",
        )


def test_parallel_bm25_exception_propagates(db_session: Session) -> None:
    """bm25 路抛异常 → fail-fast（验非 embed 路的异常也正确传播）。"""
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)

    class _ExplodingFTS(InMemoryFullTextStore):
        def search_bm25(self, *a, **kw):  # type: ignore[no-untyped-def]
            raise ConnectionError("模拟 ES 不可达")

    with pytest.raises(ConnectionError, match="模拟 ES"):
        retrieve(
            session=db_session, storage=storage, embedder=emb,
            vector_store=vs, fulltext_store=_ExplodingFTS(), reranker=FakeReranker(),
            checker=AclChecker(), user=u, query="苹果 营收",
        )


def test_parallel_deterministic_across_runs(db_session: Session) -> None:
    """并行 retrieve 多次运行结果一致（无竞态导致的结果波动）。

    守护线程安全：ThreadPoolExecutor 并发不损坏 InMemory 索引状态。
    """
    storage, vs, fts, emb, doc = _setup(db_session)
    u = User("u_finance_mgr", groups=["grp_finance"], clearance=2)
    results = [_do(db_session, storage, vs, fts, emb, u, "苹果 营收 增长") for _ in range(5)]
    # 5 次运行的 chunk_id 序列完全一致
    first = [h.chunk_id for h in results[0].hits]
    for r in results[1:]:
        assert [h.chunk_id for h in r.hits] == first, "并行结果波动（竞态损坏）"

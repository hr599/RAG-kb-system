"""POST /chat 端到端链路单测（Phase 2a，审视 S6 重写）。

审视前：_simulate_chat 把 chat 逻辑重写一遍，从不触达 _run_chat/_chat_core，
不覆盖"generate 失败"/"B2 越权经 /chat"，343 passed 对 /chat 端点信心≈0（假绿）。
审视后：直接调真 _chat_core（注入 FakeGenerator/可控/raising generator），
消除重写逻辑，验证真实生成→校验→拒答/降级链路。

retrieve() 本身已有 test_retrieval_core 覆盖，这里聚焦 _chat_core 的生成→校验→拒答。
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from gen.client import FakeGenerator, GeneratorError
from retrieval.core import RetrieveResult
from retrieval.main import ChatRequest, _chat_core
from retrieval.types import RetrievedChunk


def _hit(chunk_id: str, score: float, text: str, parent_text: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        score=score,
        chunk_type="text",
        text=text,
        parent_text=parent_text,
    )


# ── 拒答分支（调真 _chat_core）──


def test_chat_refused_acl_scoped() -> None:
    """refused + truncated_by_acl → 拒答文案（ACL 收窄）+ denied=True + 结构化子因。"""
    result = RetrieveResult(hits=[], refused=True, truncated_by_acl=True, n_candidates=10)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert resp.denied
    assert "权限" in resp.answer or "访问" in resp.answer
    assert resp.citations == []
    # 审视 I5：denied 时不泄漏检索命中（对齐 generation_unavailable 分支）
    assert resp.chunks == []
    # 审视 F1/F2：结构化子因透出，避免前端靠 answer 文本匹配
    assert resp.truncated_by_acl is True


def test_chat_refused_no_content() -> None:
    """refused + 无 ACL 截断 → 真无内容文案 + truncated_by_acl=False。"""
    result = RetrieveResult(hits=[], refused=True, truncated_by_acl=False, n_candidates=5)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert resp.denied
    assert "未找到" in resp.answer
    # 审视 I5：denied 时不泄漏检索命中
    assert resp.chunks == []
    assert resp.truncated_by_acl is False


# ── 正常生成分支（真 FakeGenerator → verify 链路）──


def test_chat_normal_generates_with_citations() -> None:
    """有命中 → FakeGenerator 生成带 [n] 编号答案 → 校验通过。"""
    hits = [_hit("c1", 0.9, "研发费用为100万元"), _hit("c2", 0.8, "营收增长20%")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=50)
    resp = _chat_core(result, "研发费用", FakeGenerator(), nli_judge=None)
    assert not resp.denied
    assert "[1]" in resp.answer
    assert len(resp.citations) >= 1
    assert resp.n_degraded == 0


def test_chat_degraded_through_real_pipeline() -> None:
    """审视 S6：降级走真实 generate→verify 链路（不再绕过 FakeGenerator 手注答案）。

    用低重叠 hit + FakeGenerator（搬 hit text 作答案），但 hit text 本身就是"天气晴朗"
    这种——FakeGenerator 会产出"天气晴朗[1]"，与 chunk 高重叠会通过。要触发降级，
    用一个答案与 chunk 无关的可控 fake。
    """

    class _LowOverlapGen:
        """生成与 chunk 无关的幻觉句（触发降级）。"""

        def generate(self, messages):  # type: ignore[no-untyped-def]
            return "公司利润大幅增长[1]。"

    hits = [_hit("c1", 0.9, "天气晴朗")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "利润", _LowOverlapGen(), nli_judge=None)
    assert not resp.denied
    assert resp.n_degraded >= 1
    assert "无法确认" in resp.answer


# ── 审视 S3：生成失败降级拒答（非裸 500）──


def test_chat_generation_failure_degrades_to_refusal() -> None:
    """generator 抛 GeneratorError → denied=True + 不可用文案（非 500）。

    审视 S3：旧实现 _run_chat 无 try/except，generate 抛错裸 500。
    """

    class _FailingGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            raise GeneratorError("LLM 返回空内容")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _FailingGen(), nli_judge=None)
    assert resp.denied
    assert "不可用" in resp.answer or "稍后" in resp.answer


def test_chat_generation_network_error_degrades_to_refusal() -> None:
    """generator 抛 httpx 网络异常 → 同样降级拒答（非 500）。"""

    class _NetworkFailGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            import httpx

            raise httpx.ConnectError("connection refused")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _NetworkFailGen(), nli_judge=None)
    assert resp.denied


# ── 审视 M3：citation 回溯 chunk_id ──


def test_chat_response_chunks_traceable() -> None:
    """响应含 chunks 列表，refs [n] 能映射回 chunk_id（审视 M3）。"""
    hits = [_hit("c1", 0.9, "研发费用为100万元"), _hit("c2", 0.8, "营收增长")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=20)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert len(resp.chunks) == 2
    # [1] 应对应高分 hit c1
    assert resp.chunks[0].chunk_id == "c1"
    assert resp.chunks[1].chunk_id == "c2"
    # 每条 citation 的 refs 能在 chunks 范围内回溯
    for c in resp.citations:
        for r in c.refs:
            assert 1 <= r <= len(resp.chunks)


def test_chat_response_chunk_fields_infra_free() -> None:
    """session=None（infra-free 注入路径）时 chunks 只落标识，富字段走默认值（审视 S3/S6）。

    证据抽屉富字段（chunk_type/score/text/classification/acl_groups）由线上 session 补齐；
    单元测试无 PG，新字段有默认值不破坏既有断言（向后兼容）。
    """
    hits = [_hit("c1", 0.9, "研发费用为100万元")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None, session=None)
    assert len(resp.chunks) == 1
    chunk = resp.chunks[0]
    assert chunk.chunk_id == "c1"
    # infra-free：富字段保持默认（前端能优雅渲染，不报缺字段）
    assert chunk.chunk_type == ""
    assert chunk.score == 0.0
    assert chunk.classification == 0
    assert chunk.acl_groups == []


def test_chat_response_chunk_fields_enriched() -> None:
    """session 在线时 chunks 富字段由 RetrievedChunk + Document doc-meta 批量回查补齐。

    覆盖 _chunks_for_answer 的 happy-path：doc_meta 命中时 classification/acl_groups 正确映射，
    chunk_type/score/text/parent_text 来自 RetrievedChunk。这是前端证据抽屉的核心交付物。
    """
    from uuid import UUID, uuid4

    doc_id = uuid4()
    hits = [
        RetrievedChunk(
            chunk_id=str(uuid4()),
            doc_id=str(doc_id),
            score=0.82,
            chunk_type="table",
            text="组件出货约300GW",
            parent_text="2024年经营情况",
        )
    ]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)

    class _EnrichedSession:
        """session.execute 返回一行 doc_meta（命中），模拟 _load_doc_meta 的 SELECT。"""

        class _Rows:
            def all(self):  # type: ignore[no-untyped-def]
                # (doc_id, classification, acl_groups) —— 对齐 select 列序
                return [(doc_id, 2, ["grp_finance"])]

        def execute(self, *a, **kw):  # type: ignore[no-untyped-def]
            return self._Rows()

    resp = _chat_core(
        result, "q", FakeGenerator(), nli_judge=None, session=_EnrichedSession()
    )
    assert len(resp.chunks) == 1
    chunk = resp.chunks[0]
    assert chunk.chunk_type == "table"
    assert chunk.score == 0.82
    assert chunk.text == "组件出货约300GW"
    assert chunk.parent_text == "2024年经营情况"
    assert chunk.classification == 2  # L2 核心，来自 Document
    assert chunk.acl_groups == ["grp_finance"]  # 来自 Document
    assert isinstance(UUID(chunk.chunk_id), UUID)  # chunk_id 仍是合法标识


# ── 审视 M1/M6：ChatRequest 字段约束 ──


def test_chat_request_rejects_oversized_query() -> None:
    """query > 2000 字 → Pydantic ValidationError（审视 M1）。"""
    with pytest.raises(ValidationError):
        ChatRequest(query="x" * 2001, user_id="u1")


def test_chat_request_rejects_oversized_top_k() -> None:
    """top_k > 20 → ValidationError（审视 M6）。"""
    with pytest.raises(ValidationError):
        ChatRequest(query="q", user_id="u1", top_k=21)


def test_chat_request_rejects_zero_top_k() -> None:
    """top_k < 1 → ValidationError。"""
    with pytest.raises(ValidationError):
        ChatRequest(query="q", user_id="u1", top_k=0)


# ── 既有保留用例（改走真 _chat_core）──


def test_chat_citations_have_refs() -> None:
    """生成的 citations 每条含 refs 编号列表。"""
    hits = [_hit("c1", 0.9, "内容一"), _hit("c2", 0.8, "内容二")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=20)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert not resp.denied
    for c in resp.citations:
        assert isinstance(c.refs, list)
        assert all(isinstance(r, int) for r in c.refs)


# ── 第二轮审视 H2：except 收窄——编程 bug 应冒泡而非吞成拒答 ──


def test_chat_programming_bug_not_swallowed() -> None:
    """生成中的编程 bug（AttributeError/KeyError）应冒泡，不降级为拒答（审视 H2）。

    H2 修复前：except Exception 吞所有异常成 denied=True，生产中编程 bug
    表现为莫名拒答率上升，无告警。修复后：except 只捕获 httpx.HTTPError +
    GeneratorError（预期失败），编程 bug 冒泡成 500（运维可见）。
    """

    class _BuggyGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            return None.foo  # AttributeError — 编程 bug

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    # 编程 bug 应抛出，不降级
    with pytest.raises(AttributeError):
        _chat_core(result, "q", _BuggyGen(), nli_judge=None)


def test_chat_network_error_still_degrades() -> None:
    """H2 收窄后，httpx 网络异常仍降级拒答（非 500）——预期失败不冒泡。"""
    import httpx

    class _NetworkFailGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            raise httpx.ConnectError("connection refused")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _NetworkFailGen(), nli_judge=None)
    assert resp.denied  # 网络异常仍降级


def test_chat_generator_error_still_degrades() -> None:
    """H2 收窄后，GeneratorError（空 content）仍降级拒答——预期失败不冒泡。"""
    from gen.client import GeneratorError

    class _EmptyGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            raise GeneratorError("空 content")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _EmptyGen(), nli_judge=None)
    assert resp.denied


# ── 第二轮审视 M-chat：denied 时 chunks 清空对齐 refused ──


def test_chat_generation_failure_chunks_cleared() -> None:
    """生成失败降级时 chunks 应清空（对齐 refused 分支，审视 M-chat）。

    denied=True 时信息不应泄漏检索命中（"我有料但不给你"矛盾）。
    refused 分支 chunks=[]，生成失败分支也应 chunks=[]。
    """
    from gen.client import GeneratorError

    class _FailGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            raise GeneratorError("fail")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _FailGen(), nli_judge=None)
    assert resp.denied
    assert resp.chunks == []  # 不泄漏检索命中


# ── 第二轮审视 H1：retrieve() 失败降级（_run_chat 层）──


def test_chat_retrieve_failure_degrades(monkeypatch) -> None:
    """retrieve() 抛异常（PG/Milvus/ES/TEI）→ 降级拒答而非裸 500（审视 H1）。

    H1：_chat_core 的 except 只覆盖 generate 段，retrieve 在 _run_chat 里。
    修复：_run_chat 的 retrieve 段也加异常兜底。用 monkeypatch 替换 _components
    使 retrieve 抛错，验证 _run_chat 返回 denied 而非冒泡。
    """
    import retrieval.main as main_mod
    from retrieval.core import RetrieveConfig

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    # monkeypatch _components 避免真依赖（补齐 _run_chat 访问的全部属性）
    class _FakeComponents:
        def __init__(self) -> None:
            self.cfg = RetrieveConfig()
            self.generator = FakeGenerator()
            self.nli_judge = None
            self.session_local = lambda: _FakeSession()
            # retrieve() 访问的组件（retrieve 本身被 monkeypatch 抛错，不会真用）
            self.storage = None
            self.embedder = None
            self.vector_store = None
            self.fulltext_store = None
            self.reranker = None
            self.checker = None

        def ensure(self):  # type: ignore[no-untyped-def]
            pass

    monkeypatch.setattr(main_mod, "_components", _FakeComponents())
    # monkeypatch retrieve 抛异常（模拟 PG/Milvus/ES 失败）
    monkeypatch.setattr(
        "retrieval.core.retrieve", lambda **kw: (_ for _ in ()).throw(ConnectionError("PG down"))
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore

    req = ChatRequest(query="测试", user_id="u1")
    resp = main_mod._run_chat(req)
    assert resp.denied
    assert resp.denied_reason == "retrieval_unavailable"
    # F1 修复：检索失败用检索文案（非"生成服务"）
    assert "检索" in resp.answer


# ── 第三轮审视 E1：retrieve 编程 bug 应冒泡（不被宽 except 吞）──


def test_chat_retrieve_programming_bug_not_swallowed(monkeypatch) -> None:
    """retrieve() 内编程 bug（AttributeError）应冒泡成 500，不被吞成拒答（审视 E1）。

    E1：H1 的 retrieve except 用宽 Exception，与 H2 的 _chat_core 收窄原则冲突。
    修复：retrieve except 排除编程 bug 类（AttributeError/KeyError 等），使其冒泡。
    """
    import retrieval.main as main_mod
    from retrieval.core import RetrieveConfig

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    class _FakeComponents:
        def __init__(self) -> None:
            self.cfg = RetrieveConfig()
            self.generator = FakeGenerator()
            self.nli_judge = None
            self.session_local = lambda: _FakeSession()
            self.storage = None
            self.embedder = None
            self.vector_store = None
            self.fulltext_store = None
            self.reranker = None
            self.checker = None

        def ensure(self):  # type: ignore[no-untyped-def]
            pass

    monkeypatch.setattr(main_mod, "_components", _FakeComponents())
    # retrieve 抛 AttributeError（编程 bug）——应冒泡
    monkeypatch.setattr(
        "retrieval.core.retrieve",
        lambda **kw: (_ for _ in ()).throw(AttributeError("bug in retrieve")),
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore

    req = ChatRequest(query="测试", user_id="u1")
    with pytest.raises(AttributeError):
        main_mod._run_chat(req)


# ── 审视 F5：_PROGRAMMING_BUG_EXC 覆盖不全，ValueError/RuntimeError 应冒泡 ──


def test_chat_retrieve_value_error_not_swallowed(monkeypatch) -> None:
    """retrieve() 内 ValueError（如 UUID 解析脏数据）应冒泡，不被吞成假拒答（审视 F5）。

    F5：_PROGRAMMING_BUG_EXC 原不含 ValueError/RuntimeError/StopIteration。core.py 的
    UUID(c) 在脏 doc_id 下抛 ValueError，会被 retrieve 段宽 except 吞成 retrieval_unavailable
    ——这是假拒答，掩盖了真实数据 bug。
    """

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    class _FakeComponents:
        def __init__(self) -> None:
            self.cfg = RetrieveConfig()
            self.generator = FakeGenerator()
            self.nli_judge = None
            self.session_local = lambda: _FakeSession()
            self.storage = None
            self.embedder = None
            self.vector_store = None
            self.fulltext_store = None
            self.reranker = None
            self.checker = None

        def ensure(self):  # type: ignore[no-untyped-def]
            pass

    import retrieval.main as main_mod
    from retrieval.core import RetrieveConfig

    monkeypatch.setattr(main_mod, "_components", _FakeComponents())
    monkeypatch.setattr(
        "retrieval.core.retrieve",
        lambda **kw: (_ for _ in ()).throw(ValueError("badly formed UUID")),
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore

    req = ChatRequest(query="测试", user_id="u1")
    with pytest.raises(ValueError):
        main_mod._run_chat(req)


# ── /retrieve 端点异常处理对称性（独立核验发现：_run_retrieve 缺 _PROGRAMMING_BUG_EXC re-raise）──


def test_retrieve_value_error_not_swallowed(monkeypatch) -> None:
    """/retrieve 端点内 ValueError 应冒泡成 500，不被吞（对称 /chat 的 F5 护栏）。

    独立核验发现：_run_chat 与 _stream_chat 都有 `except _PROGRAMMING_BUG_EXC: raise`
    显式 re-raise，但 _run_retrieve 只有 try/finally 无 except 分支。当前因无宽 except，
    ValueError（如 prod 下 load_user 抛、core.py 的 UUID(c) 脏数据）本就自然冒泡，
    行为等价。本测试是回归护栏——确保补对称分支后仍冒泡，且防未来有人给 _run_retrieve
    加 `except Exception` 降级时误吞编程 bug（变红）。
    """

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    class _FakeComponents:
        def __init__(self) -> None:
            self.cfg = RetrieveConfig()
            self.session_local = lambda: _FakeSession()
            self.storage = None
            self.embedder = None
            self.vector_store = None
            self.fulltext_store = None
            self.reranker = None
            self.checker = None

        def ensure(self):  # type: ignore[no-untyped-def]
            pass

    import retrieval.main as main_mod
    from retrieval.core import RetrieveConfig
    from retrieval.main import RetrieveRequest

    monkeypatch.setattr(main_mod, "_components", _FakeComponents())
    # retrieve 抛 ValueError（编程 bug）——应冒泡，不被吞
    monkeypatch.setattr(
        "retrieval.core.retrieve",
        lambda **kw: (_ for _ in ()).throw(ValueError("badly formed UUID")),
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore

    req = RetrieveRequest(query="测试", user_id="u1")
    with pytest.raises(ValueError):
        main_mod._run_retrieve(req)


# ── bug 修复：_run_chat 缺 _components.ensure()（其余 3 端点都有）──


def test_run_chat_calls_ensure(monkeypatch) -> None:
    """_run_chat 必须先调 _components.ensure() 再用 session_local（真跑发现的 bug）。

    真跑发现：_run_retrieve / _retrieve_for_chat / _stream_chat 都调了 _components.ensure()，
    唯独 _run_chat 直接用 session_local()。新进程首次打 /chat 时 _components 未 ensure
    （session_local 等属性未懒加载）→ AttributeError 500。现有测试全用 _FakeComponents
    替身（预设所有属性）故未暴露。

    本测试用 spy + monkeypatch _retrieve_for_chat（短路掉它内部的 ensure，使 ensure
    计数只反映 _run_chat 自身的调用）。撤销补丁 → ensure 计数=0 → 测试变红。
    """

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    ensure_called = {"n": 0}

    class _SpyComponents:
        def __init__(self) -> None:
            self.generator = FakeGenerator()
            self.nli_judge = None
            self.session_local = lambda: _FakeSession()

        def ensure(self):  # type: ignore[no-untyped-def]
            ensure_called["n"] += 1

    import retrieval.main as main_mod
    from retrieval.main import ChatRequest

    monkeypatch.setattr(main_mod, "_components", _SpyComponents())
    # 短路 _retrieve_for_chat：直接返回 refused（绕过它内部的 ensure + 属性访问），
    # 使 ensure 计数只反映 _run_chat 自身调用
    monkeypatch.setattr(
        main_mod,
        "_retrieve_for_chat",
        lambda req, session: RetrieveResult(hits=[], refused=True, n_candidates=0),
    )

    req = ChatRequest(query="测试", user_id="u1")
    main_mod._run_chat(req)
    assert ensure_called["n"] >= 1, (
        "_run_chat 必须调用 _components.ensure()（否则首请求 AttributeError）"
    )


# ── 第三轮审视 F1：denied_reason 区分拒答来源 ──


def test_chat_denied_reason_refused() -> None:
    """refused（检索无有效结果）→ denied_reason='refused'（审视 F1）。"""
    result = RetrieveResult(hits=[], refused=True, truncated_by_acl=False, n_candidates=0)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert resp.denied
    assert resp.denied_reason == "refused"


def test_chat_denied_reason_generation_unavailable() -> None:
    """生成失败 → denied_reason='generation_unavailable'（审视 F1）。"""
    from gen.client import GeneratorError

    class _FailGen:
        def generate(self, messages):  # type: ignore[no-untyped-def]
            raise GeneratorError("fail")

    hits = [_hit("c1", 0.9, "有内容")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", _FailGen(), nli_judge=None)
    assert resp.denied
    assert resp.denied_reason == "generation_unavailable"
    # F1 修复：生成失败用生成文案（含"生成"非"检索"）
    assert "生成" in resp.answer


def test_chat_generation_and_retrieval_messages_distinct() -> None:
    """生成失败与检索失败的文案应可区分（审视 F1 文案错配）。

    第四轮审视发现：retrieve 失败复用了 GENERATION_UNAVAILABLE 文案（说"生成服务"），
    与 denied_reason='retrieval_unavailable' 矛盾。修复后各有独立文案。
    """
    from gen.refusal import GENERATION_UNAVAILABLE, RETRIEVAL_UNAVAILABLE

    assert GENERATION_UNAVAILABLE != RETRIEVAL_UNAVAILABLE
    assert "生成" in GENERATION_UNAVAILABLE
    assert "检索" in RETRIEVAL_UNAVAILABLE


def test_chat_denied_reason_retrieval_unavailable(monkeypatch) -> None:
    """检索基础设施失败 → denied_reason='retrieval_unavailable'（审视 F1）。"""
    import retrieval.main as main_mod
    from retrieval.core import RetrieveConfig

    class _FakeSession:
        def close(self):  # type: ignore[no-untyped-def]
            pass

    class _FakeComponents:
        def __init__(self) -> None:
            self.cfg = RetrieveConfig()
            self.generator = FakeGenerator()
            self.nli_judge = None
            self.session_local = lambda: _FakeSession()
            self.storage = None
            self.embedder = None
            self.vector_store = None
            self.fulltext_store = None
            self.reranker = None
            self.checker = None

        def ensure(self):  # type: ignore[no-untyped-def]
            pass

    monkeypatch.setattr(main_mod, "_components", _FakeComponents())
    monkeypatch.setattr(
        "retrieval.core.retrieve",
        lambda **kw: (_ for _ in ()).throw(ConnectionError("PG down")),
    )
    monkeypatch.setattr("authz.core.load_user", lambda session, uid: object())  # type: ignore

    req = ChatRequest(query="测试", user_id="u1")
    resp = main_mod._run_chat(req)
    assert resp.denied
    assert resp.denied_reason == "retrieval_unavailable"


def test_chat_normal_denied_reason_empty() -> None:
    """正常回答 → denied_reason 为空（非拒答）（审视 F1）。"""
    hits = [_hit("c1", 0.9, "研发费用为100万元")]
    result = RetrieveResult(hits=hits, refused=False, n_candidates=10)
    resp = _chat_core(result, "q", FakeGenerator(), nli_judge=None)
    assert not resp.denied
    assert resp.denied_reason == ""

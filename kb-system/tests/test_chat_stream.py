"""POST /chat/stream SSE 流式端到端单测（Phase 2c）。

直接调 _stream_chat async generator（注入 FakeGenerator + monkeypatch _retrieve_for_chat
绕过真实检索），收集 SSE 事件序列，验：
  - refused 分支：refused 事件 + 无 token/done
  - 正常生成：token 事件序列 + done 事件（含 citations/chunks）
  - 生成失败：error 事件（generation_unavailable）
  - 检索失败：error 事件（retrieval_unavailable）
  - denied 不泄漏 chunks（安全，对齐 /chat）

generate_stream 本身由 test_gen_client.py 覆盖，这里聚焦端点的事件序列契约。
"""

from __future__ import annotations

import asyncio
import json

import pytest

from gen.client import FakeGenerator, GeneratorError
from retrieval.core import RetrieveResult
from retrieval.main import ChatRequest, _stream_chat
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


class _DummySession:
    """假 PG session（流式测试不碰 PG，retrieve 已 mock）。

    execute 支持 _chunks_for_answer 的 doc-meta 查询（_stream_chat 现补齐富字段）：
    返回空结果——测试 doc_id 非真实行，落默认 classification=0/acl_groups=[]（审视 _load_doc_meta）。
    """

    class _Result:
        def all(self) -> list:  # type: ignore[no-untyped-def]
            return []

    def close(self) -> None:
        pass

    def execute(self, *args, **kwargs):  # type: ignore[no-untyped-def]
        return self._Result()


def _req() -> ChatRequest:
    return ChatRequest(query="研发费用是多少", user_id="u_admin", top_k=8)


def _parse_sse(raw_chunks: list[str]) -> list[dict]:
    """把 _stream_chat yield 的 SSE 字符串解析成 event dict 列表。"""
    events = []
    for chunk in raw_chunks:
        assert chunk.startswith("data: "), f"SSE 行格式错误：{chunk!r}"
        assert chunk.endswith("\n\n"), f"SSE 行应以 \\n\\n 结尾：{chunk!r}"
        body = chunk[len("data: ") :].removesuffix("\n\n")
        events.append(json.loads(body))
    return events


def _patch_components(monkeypatch, generator, fake_retrieve) -> None:  # type: ignore[no-untyped-def]
    """统一注入 mock 组件（绕过真实检索 + 外部服务）。"""
    import retrieval.main as main_mod

    # ensure() 被 mock 成空操作，但要预设 _components 的属性（真实 ensure 懒加载才设这些）
    monkeypatch.setattr(main_mod, "_retrieve_for_chat", fake_retrieve)
    monkeypatch.setattr(main_mod._components, "ensure", lambda: None)
    monkeypatch.setattr(
        main_mod._components, "session_local", lambda: _DummySession(), raising=False
    )
    monkeypatch.setattr(main_mod._components, "generator", generator, raising=False)
    monkeypatch.setattr(main_mod._components, "nli_judge", None, raising=False)


def _run_stream(req: ChatRequest) -> list[str]:
    """同步收集 _stream_chat 的所有 SSE 原始字符串（asyncio.run 包裹）。"""

    async def drain() -> list[str]:
        chunks = []
        async for sse in _stream_chat(req):
            chunks.append(sse)
        return chunks

    return asyncio.run(drain())


# ── 正常生成：token 序列 + done 事件 ──


def test_stream_token_then_done_sequence(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：正常生成 → token 事件(1..N) + done 事件，done 含 citations/chunks/n_degraded。

    事件序列契约：第一个事件是 token（非 refused），最后一个事件是 done。
    token 累积拼回 = 完整正文。done 含 chunks 供前端回溯。
    """

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(
            hits=[_hit("c1", 0.9, "研发费用为100万"), _hit("c2", 0.8, "营收增长")],
            refused=False,
            n_candidates=2,
        )

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    assert len(events) >= 2
    token_events = [e for e in events if e["event"] == "token"]
    assert len(token_events) >= 1
    assert events[-1]["event"] == "done"
    done = events[-1]
    assert "citations" in done
    assert "chunks" in done
    assert len(done["chunks"]) == 2  # 两个 hit
    assert done["n_degraded"] >= 0
    # token 累积 = 完整正文
    full = "".join(e["content"] for e in token_events)
    assert full  # 非空
    assert "[1]" in full or "[2]" in full  # FakeGenerator 产出带编号引用


def test_stream_token_events_have_content_field(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """每个 token 事件必有非空 content 字段（前端据此增量渲染）。"""

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(hits=[_hit("c1", 0.9, "内容")], refused=False, n_candidates=1)

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    for e in events:
        if e["event"] == "token":
            assert "content" in e
            assert isinstance(e["content"], str)
            assert e["content"]  # 非空


# ── refused 分支：早发 refused 事件 ──


def test_stream_refused_event_emitted(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：检索 refused → 第一个且唯一事件是 refused，无 token/done。

    truncated_by_acl 结构化子因随 refused 事件透出（F1/F2，前端不再靠 answer 文本匹配）。
    """

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(hits=[], refused=True, truncated_by_acl=False, n_candidates=5)

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    assert len(events) == 1
    assert events[0]["event"] == "refused"
    assert "answer" in events[0]
    assert "未找到" in events[0]["answer"]
    assert events[0]["truncated_by_acl"] is False


def test_stream_refused_acl_scoped_carries_flag(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """refused + truncated_by_acl=True → refused 事件带 truncated_by_acl=True（权限受限子因）。"""

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(hits=[], refused=True, truncated_by_acl=True, n_candidates=5)

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    assert len(events) == 1
    assert events[0]["event"] == "refused"
    assert events[0]["truncated_by_acl"] is True
    assert "权限" in events[0]["answer"] or "访问" in events[0]["answer"]


# ── error 事件：生成失败 / 检索失败 ──


class _RaisingStreamGenerator:
    """generate_stream 抛 GeneratorError 的替身（验生成失败降级）。"""

    async def generate_stream(self, messages):  # type: ignore[no-untyped-def]
        raise GeneratorError("模拟生成失败")
        yield  # 让函数成为 async generator（raise 后不可达，但语法需要）


def test_stream_generation_error_event(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：生成中途失败 → error 事件（generation_unavailable），不泄漏 chunks。"""

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(
            hits=[_hit("c1", 0.9, "研发费用为100万")], refused=False, n_candidates=1
        )

    _patch_components(monkeypatch, _RaisingStreamGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    # 可能先有部分 token，但最后一个是 error
    assert events[-1]["event"] == "error"
    assert events[-1]["reason"] == "generation_unavailable"
    # error 事件不含 chunks（安全，对齐 /chat denied 不泄漏）
    assert "chunks" not in events[-1]


def test_stream_retrieval_error_event(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：检索基础设施失败 → error 事件（retrieval_unavailable）。"""

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        raise ConnectionError("模拟 Milvus 不可达")

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    assert len(events) == 1
    assert events[0]["event"] == "error"
    assert events[0]["reason"] == "retrieval_unavailable"


# ── 编程 bug 冒泡（对齐 _run_chat E1 原则）──


def test_stream_done_event_degraded_claims(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：done 事件验 verify 降级路径（审视复审补）。

    注入低重叠流式 generator（产幻觉句与 chunk 无关）→ done 事件 n_degraded >= 1 +
    至少一条 citation passed=False。替换原弱断言 n_degraded >= 0（恒真）。
    """

    class _HallucinationStreamGen:
        """流式产出与 chunk 无关的幻觉句（触发 verify 降级）。"""

        async def generate_stream(self, messages):  # type: ignore[no-untyped-def]
            yield "公司利润大幅增长[1]。"

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(
            hits=[_hit("c1", 0.9, "天气晴朗")],  # chunk 与幻觉句无重叠
            refused=False,
            n_candidates=1,
        )

    _patch_components(monkeypatch, _HallucinationStreamGen(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    assert events[-1]["event"] == "done"
    done = events[-1]
    # verify 降级：幻觉句与 chunk 无重叠 → 降级
    assert done["n_degraded"] >= 1
    # 至少一条 citation 未通过（降级 claim）
    assert any(not c["passed"] for c in done["citations"])


def test_stream_partial_tokens_then_error(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：生成中途断连（部分 token 后失败）→ error 事件收尾（审视复审补）。

    场景：generator 先 yield 部分 token，再抛 GeneratorError。
    事件序列 = [token, ..., error]，error 不泄漏 chunks。
    """

    class _PartialThenFailGen:
        async def generate_stream(self, messages):  # type: ignore[no-untyped-def]
            yield "部分内容"
            raise GeneratorError("模拟 mid-stream 断连")

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(
            hits=[_hit("c1", 0.9, "研发费用为100万")], refused=False, n_candidates=1
        )

    _patch_components(monkeypatch, _PartialThenFailGen(), fake_retrieve)
    events = _parse_sse(_run_stream(_req()))
    # 先有 token，最后是 error
    assert any(e["event"] == "token" for e in events)
    assert events[-1]["event"] == "error"
    assert events[-1]["reason"] == "generation_unavailable"
    assert "chunks" not in events[-1]  # 不泄漏


def test_stream_programming_bug_not_swallowed(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """Phase 2c：编程 bug（AttributeError）冒泡成异常，不被吞成 error 事件（对齐审视 E1）。

    审视 E1/F5 原则：编程 bug 应冒泡成 500 而非被宽 except 吞成假拒答/error。
    _stream_chat 的 except _PROGRAMMING_BUG_EXC: raise 保证这点。
    """

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        raise AttributeError("模拟编程 bug")

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    with pytest.raises(AttributeError):
        _run_stream(_req())


# ── SSE 格式契约 ──


def test_stream_sse_format_is_data_newline_newline(monkeypatch) -> None:  # type: ignore[no-untyped-def]
    """SSE 行格式：data: {json}\\n\\n（starlette StreamingResponse 要求）。"""

    def fake_retrieve(req, session):  # type: ignore[no-untyped-def]
        return RetrieveResult(hits=[], refused=True, n_candidates=0)

    _patch_components(monkeypatch, FakeGenerator(), fake_retrieve)
    raw_chunks = _run_stream(_req())
    for raw in raw_chunks:
        assert raw.startswith("data: ")
        assert raw.endswith("\n\n")
        body = raw[len("data: ") :].removesuffix("\n\n")
        parsed = json.loads(body)
        assert "event" in parsed

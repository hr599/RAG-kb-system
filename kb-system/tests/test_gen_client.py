"""gen/client LLM 客户端单测（Phase 2a）。

LiteLLMGenerator 用 httpx.MockTransport 验 payload 结构（零网络，对齐 rerank_tei 测试模式）。
FakeGenerator 验确定性 + 编号引用。
"""

from __future__ import annotations

import json

import httpx
import pytest

from gen.client import FakeGenerator, LiteLLMGenerator
from gen.prompt import Message, build_prompt
from retrieval.types import RetrievedChunk


def _hit(chunk_id: str, score: float, text: str) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        doc_id=f"doc_{chunk_id}",
        score=score,
        chunk_type="text",
        text=text,
        parent_text="",
    )


# ── FakeGenerator ──


def test_fake_generator_produces_cited_answer() -> None:
    """FakeGenerator 按 hit 拼带 [n] 编号的确定性答案。"""
    hits = [_hit("c1", 0.9, "研发费用为100万"), _hit("c2", 0.8, "营收增长")]
    msgs = build_prompt("q", hits)
    gen = FakeGenerator()
    answer = gen.generate(msgs)
    assert "[1]" in answer
    assert "[2]" in answer
    assert "研发费用为100万" in answer


def test_fake_generator_deterministic() -> None:
    """相同输入 → 相同输出。"""
    msgs = build_prompt("q", [_hit("c1", 0.9, "内容")])
    a = FakeGenerator().generate(msgs)
    b = FakeGenerator().generate(msgs)
    assert a == b


def test_fake_generator_empty_hits() -> None:
    """无 hit → 拒答句。"""
    msgs = [Message(role="system", content="sys"), Message(role="user", content="问题：q")]
    answer = FakeGenerator().generate(msgs)
    assert "无法回答" in answer


# ── LiteLLMGenerator（httpx mock）──


def _mock_litellm_handler(captured: dict):  # type: ignore[no-untyped-def]
    """mock handler：捕获 payload，返回固定答案。"""

    def handler(request: httpx.Request) -> httpx.Response:
        # 审视 I2：校验请求路径（删 /v1 前缀拼错时 mock 仍返回，生产 404）
        assert request.url.path == "/v1/chat/completions", (
            f"请求路径错误：{request.url.path}（应为 /v1/chat/completions）"
        )
        body = json.loads(request.content)
        captured["payload"] = body
        captured["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": "这是生成的答案[1]。"}}]},
        )

    return handler


def test_litellm_generator_payload_structure() -> None:
    """LiteLLMGenerator 发 OpenAI 兼容 payload（model=chat-main + messages + max_tokens）。"""
    captured: dict = {}
    gen = LiteLLMGenerator("http://litellm:4000", "sk-test")
    gen._client = httpx.Client(transport=httpx.MockTransport(_mock_litellm_handler(captured)))

    msgs = [Message(role="system", content="sys"), Message(role="user", content="用户问题")]
    answer = gen.generate(msgs)

    assert answer == "这是生成的答案[1]。"
    assert captured["payload"]["model"] == "chat-main"
    assert captured["payload"]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "用户问题"},
    ]
    assert (
        captured["payload"]["max_tokens"] == 8192
    )  # deepseek-v4-pro 推理模型需较大（默认 8192，见 config.gen_max_tokens）
    assert captured["auth"] == "Bearer sk-test"


def test_litellm_generator_max_tokens_configurable() -> None:
    """max_tokens 可经构造参数配置（审视 rev1：不再硬编码，走 settings 可调）。"""
    captured: dict = {}
    gen = LiteLLMGenerator("http://litellm:4000", "sk-test", max_tokens=2048)
    gen._client = httpx.Client(transport=httpx.MockTransport(_mock_litellm_handler(captured)))
    gen.generate([Message(role="user", content="问题")])
    assert captured["payload"]["max_tokens"] == 2048


def test_litellm_generator_from_settings_reads_max_tokens(monkeypatch) -> None:
    """from_settings 经环境变量 GEN_MAX_TOKENS 配置 max_tokens（审视 rev3：堵假绿盲区）。

    rev2 测试用 s.gen_max_tokens = 2048 直接赋值，绕过了 pydantic-settings 的环境变量
    加载路径——即使 Settings 字段名拼错或 extra="ignore" 吞掉变量，测试仍绿。rev3 改用
    monkeypatch.setenv 走真正的环境变量注入路径，验证 Settings() → from_settings 全链路。
    """
    from ingest.config import Settings

    monkeypatch.setenv("GEN_MAX_TOKENS", "2048")
    s = Settings()  # 构造时读环境变量
    gen = LiteLLMGenerator.from_settings(s)
    assert gen._max_tokens == 2048


def test_litellm_generator_base_url_stripped() -> None:
    """base_url 尾部斜杠被 strip。"""
    gen = LiteLLMGenerator("http://litellm:4000/", "sk-test")
    assert gen._base == "http://litellm:4000"


def test_litellm_generator_raise_on_error() -> None:
    """LLM 返回错误码 → raise_for_status 向上抛。"""
    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, json={}))
    )
    with pytest.raises(httpx.HTTPStatusError):
        gen.generate([Message(role="user", content="q")])


# ── 审视 S2：deepseek-v4-pro 推理模型空 content 防御 ──


def test_generator_none_content_raises() -> None:
    """content=None（推理耗尽 token 的典型失败）→ GeneratorError 而非 TypeError→500。"""
    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200, json={"choices": [{"message": {"content": None}, "finish_reason": "length"}]}
            )
        )
    )
    with pytest.raises(GeneratorError):
        gen.generate([Message(role="user", content="q")])


def test_generator_empty_content_raises() -> None:
    """content=''（正文为空）→ GeneratorError 而非静默返回空答案。"""
    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200, json={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]}
            )
        )
    )
    with pytest.raises(GeneratorError):
        gen.generate([Message(role="user", content="q")])


# ── 审视 F2：畸形 API 响应防御（缺 choices / 空 choices / 缺 message）──


def test_generator_empty_choices_raises_generator_error() -> None:
    """choices=[] → GeneratorError 而非 IndexError→500。

    LiteLLM 代理可能返回 200 + 空 choices（限流/上游错误透传）。原实现 data["choices"][0]
    抛 IndexError，落入 _PROGRAMMING_BUG_EXC 冒泡成裸 500——应降级为拒答。
    """
    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"choices": []}))
    )
    with pytest.raises(GeneratorError, match="choices"):
        gen.generate([Message(role="user", content="q")])


def test_generator_missing_choices_raises_generator_error() -> None:
    """响应体缺 choices 键 → GeneratorError 而非 KeyError→500。"""
    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, json={"error": {"msg": "x"}}))
    )
    with pytest.raises(GeneratorError, match="choices"):
        gen.generate([Message(role="user", content="q")])


def test_generator_missing_message_raises_generator_error() -> None:
    """choice 缺 message 键 → GeneratorError 而非 KeyError→500。"""
    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json={"choices": [{"finish_reason": "stop"}]})
        )
    )
    with pytest.raises(GeneratorError, match="choices"):
        gen.generate([Message(role="user", content="q")])


def test_generator_finish_reason_length_warns(caplog) -> None:
    """finish_reason='length' → 警告日志（token 不足但 content 非空时仍可用，但需告警）。"""
    import logging

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._client = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "有内容但被截断[1]。"}, "finish_reason": "length"}
                    ]
                },
            )
        )
    )
    with caplog.at_level(logging.WARNING, logger="gen.client"):
        answer = gen.generate([Message(role="user", content="q")])
    # 非空 content 仍返回
    assert answer == "有内容但被截断[1]。"
    # 但有 length 警告
    assert any(
        r.levelno == logging.WARNING and "length" in r.message.lower() for r in caplog.records
    )


# ── Phase 2c：流式生成 generate_stream ──


def _sse_lines(*chunks: dict) -> bytes:
    """把若干 chunk dict 编码成 OpenAI 兼容 SSE 字节流（data: {json}\\n\\n 逐行）+ [DONE]。

    每个 chunk 是一个 choices[0].delta 对象。模拟 LiteLLM 真实流式响应格式。
    """
    import json

    lines = []
    for delta in chunks:
        lines.append("data: " + json.dumps({"choices": [{"delta": delta}]}) + "\n")
    lines.append("data: [DONE]\n")
    return "".join(lines).encode("utf-8")


def test_litellm_generate_stream_yields_content_tokens() -> None:
    """Phase 2c：generate_stream 逐 token yield 正文 content。

    mock 3 个 chunk（content 分别是"研发"/"费用"/"为100万[1]。"）→ yield 序列拼回 = 完整正文。
    """
    import asyncio

    gen = LiteLLMGenerator("http://litellm:4000", "sk-test")
    gen._aclient = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=_sse_lines(
                    {"content": "研发"},
                    {"content": "费用"},
                    {"content": "为100万[1]。"},
                ),
            )
        )
    )
    tokens = asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))
    assert tokens == ["研发", "费用", "为100万[1]。"]
    assert "".join(tokens) == "研发费用为100万[1]。"


async def _collect(agen):  # type: ignore[no-untyped-def]
    """收集 async generator 的所有 yield。"""
    out = []
    async for t in agen:
        out.append(t)
    return out


def test_litellm_generate_stream_skips_reasoning_content() -> None:
    """Phase 2c：reasoning_content 丢弃不推（用户决策核心守护）。

    deepseek-v4-pro 流式 chunk 可能同时含 reasoning_content（推理过程）和 content（正文）。
    generate_stream 只 yield content，reasoning_content 不出现在输出。
    变异验证：若 generate_stream 改成也 yield reasoning_content → 此测试变红。
    """
    import asyncio

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._aclient = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=_sse_lines(
                    {"reasoning_content": "我先思考一下这个问题"},  # 纯推理，无 content
                    {"content": "答案是"},  # 正文
                    {"reasoning_content": "验证一下", "content": "100万[1]。"},  # 推理+正文
                ),
            )
        )
    )
    tokens = asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))
    # 只有正文 content 被 yield，reasoning_content 全部丢弃
    assert tokens == ["答案是", "100万[1]。"]
    # reasoning 内容绝不出现
    joined = "".join(tokens)
    assert "思考" not in joined
    assert "验证" not in joined


def test_litellm_generate_stream_empty_delta_skipped() -> None:
    """Phase 2c：首 chunk delta 无 content（只有 role）→ 跳过不 yield None/空串。

    OpenAI 流式首个 chunk 通常是 {delta: {role: "assistant"}} 无 content。
    """
    import asyncio

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._aclient = httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                content=_sse_lines(
                    {"role": "assistant"},  # 首 chunk 无 content
                    {"content": "正文"},
                ),
            )
        )
    )
    tokens = asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))
    assert tokens == ["正文"]  # 首 chunk 不 yield


def test_litellm_generate_stream_payload_has_stream_true() -> None:
    """Phase 2c：流式请求 payload 含 stream=True（验请求侧，非响应侧）。"""
    import asyncio
    import json

    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["payload"] = json.loads(request.content)
        return httpx.Response(200, content=_sse_lines({"content": "x"}))

    gen = LiteLLMGenerator("http://litellm:4000", "sk-test")
    gen._aclient = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))
    assert captured["payload"]["stream"] is True


def test_litellm_generate_stream_malformed_chunk_raises() -> None:
    """Phase 2c：畸形 chunk（缺 choices）→ GeneratorError 而非 KeyError 冒泡（对齐 F2）。"""
    import asyncio
    import json

    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")
    bad_sse = ("data: " + json.dumps({"error": "oops"}) + "\ndata: [DONE]\n").encode("utf-8")
    gen._aclient = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(200, content=bad_sse))
    )
    with pytest.raises(GeneratorError, match="delta"):
        asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))


def test_litellm_generate_stream_http_error_raises() -> None:
    """Phase 2c：HTTP 5xx → raise_for_status 冒泡（上层降级为 error 事件）。"""
    import asyncio

    gen = LiteLLMGenerator("http://x", "sk-test")
    gen._aclient = httpx.AsyncClient(
        transport=httpx.MockTransport(lambda req: httpx.Response(500, json={}))
    )
    with pytest.raises(httpx.HTTPStatusError):
        asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))


def test_litellm_generate_stream_connection_error_wrapped() -> None:
    """Phase 2c：连接级失败（httpx.ReadError/ConnectError）→ GeneratorError（审视复审补）。

    mid-stream 断连或连接被拒——这些是 httpx.HTTPError 子类，应包成 GeneratorError
    （上层 _stream_chat catch 降级为 error 事件），而非裸 httpx 异常冒泡。
    """
    import asyncio

    from gen.client import GeneratorError

    gen = LiteLLMGenerator("http://x", "sk-test")

    def raising_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("模拟连接被拒")

    gen._aclient = httpx.AsyncClient(transport=httpx.MockTransport(raising_handler))
    with pytest.raises(GeneratorError, match="流式生成连接失败"):
        asyncio.run(_collect(gen.generate_stream([Message(role="user", content="q")])))


def test_fake_generator_stream_yields_tokens() -> None:
    """Phase 2c：FakeGenerator.generate_stream 按句号切 token，累积拼回完整答案。"""
    import asyncio

    hits = [_hit("c1", 0.9, "研发费用为100万"), _hit("c2", 0.8, "营收增长")]
    msgs = build_prompt("q", hits)
    gen = FakeGenerator()
    tokens = asyncio.run(_collect(gen.generate_stream(msgs)))
    # 每个 token 以句末标点结尾，拼回 = generate 的完整输出
    full = "".join(tokens)
    assert full == gen.generate(msgs)
    assert len(tokens) >= 2  # 至少两句（两个 hit 各一句）

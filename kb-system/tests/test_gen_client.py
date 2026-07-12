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
    assert captured["payload"]["max_tokens"] == 1024  # GLM 需较大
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


# ── 审视 S2：GLM-5.2 推理模型空 content 防御 ──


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

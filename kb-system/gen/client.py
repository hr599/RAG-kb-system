"""LLM 生成客户端（设计 §5.6 / v2 §5.4）。

Phase 2a 非流式：同步调用 chat-main（OpenAI 兼容端点）返回完整答案。
对齐 office_synth 的裸 httpx 调用模式（POST {litellm_base_url}/v1/chat/completions，
model="chat-main"，master_key header）。

Phase 2c 流式：generate_stream（async generator，httpx.AsyncClient.stream），
只 yield 正文 content token（delta.content），丢弃 reasoning_content（用户决策：推理过程
不推前端）。引用后校验留到流结束后整段做（/chat/stream 的 done 事件，复用 verify_answer）。
复用 httpx.Client 连接池（对齐 embedder/reranker 懒加载风格）。
"""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import TYPE_CHECKING, Protocol

from gen.prompt import Message

if TYPE_CHECKING:
    import httpx

logger = logging.getLogger(__name__)


class GeneratorError(RuntimeError):
    """生成失败（空内容 / 服务错误）。供上层降级为拒答而非裸 500（审视 S2/S3）。"""


class Generator(Protocol):
    """生成抽象：messages → 完整答案字符串（Phase 2a 非流式）。"""

    def generate(self, messages: list[Message]) -> str: ...

    def generate_stream(self, messages: list[Message]) -> AsyncIterator[str]: ...


class LiteLLMGenerator:
    """生产生成器：调 LiteLLM chat-main（OpenAI 兼容），httpx 同步。

    Phase 2a 非流式：返回完整答案。Phase 2b 扩展流式。
    """

    def __init__(
        self,
        base_url: str,
        master_key: str,
        *,
        model: str = "chat-main",
        max_tokens: int = 4096,
        timeout: float = 60.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key = master_key
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._client: httpx.Client | None = None  # 懒加载复用连接池
        self._aclient: httpx.AsyncClient | None = None  # 流式异步 client（Phase 2c）

    def _c(self):  # type: ignore[no-untyped-def]
        import httpx

        if self._client is None:
            # trust_env=False：连 localhost 的 LiteLLM 不走系统代理（同 embedder/reranker，2026-07-12 踩坑）
            self._client = httpx.Client(timeout=self._timeout, trust_env=False)
        return self._client

    def _ac(self):  # type: ignore[no-untyped-def]
        """异步 client 懒加载（流式用，Phase 2c）。与同步 _c() 平行。"""
        import httpx

        if self._aclient is None:
            # trust_env=False：同 _c()，localhost 不走系统代理
            self._aclient = httpx.AsyncClient(timeout=self._timeout, trust_env=False)
        return self._aclient

    @classmethod
    def from_settings(cls, settings) -> LiteLLMGenerator:  # type: ignore[no-untyped def]
        return cls(
            settings.litellm_base_url,
            settings.litellm_master_key,
            max_tokens=settings.gen_max_tokens,
        )

    def generate(self, messages: list[Message]) -> str:
        """调 chat-main 生成完整答案（非流式）。

        GLM 系列 max_tokens 需较大（≥512，progress M0 踩坑）。GLM-5.2 是推理模型，
        小 max_tokens 时 token 全花在 reasoning 上正文为空——此处防御（审视 S2）。
        默认 4096（真跑实测：1024 时 reasoning 耗尽 token 致 content="" → GeneratorError
        降级拒答；4096 时 reasoning + 正文均在预算内），可经 settings.gen_max_tokens
        或构造参数调参（审视 rev1）。
        """
        payload = {
            "model": self._model,
            "messages": [m.to_dict() for m in messages],
            "max_tokens": self._max_tokens,
        }
        headers = {"Authorization": f"Bearer {self._key}"}
        resp = self._c().post(f"{self._base}/v1/chat/completions", json=payload, headers=headers)
        resp.raise_for_status()
        data = resp.json()
        # 审视 F2：畸形响应防御。LiteLLM 可能 200+空 choices（限流/上游透传）或缺 message
        # 键——这些是运维故障非编程 bug，应降级为 GeneratorError 走拒答，而非 KeyError/
        # IndexError 冒泡成裸 500（二者恰在 _PROGRAMMING_BUG_EXC 里）。
        try:
            choice = data["choices"][0]
            content = choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as e:
            raise GeneratorError(
                f"LLM 响应结构异常，无法解析 content（choices={data.get('choices')!r}）：{e}"
            ) from e
        finish_reason = choice.get("finish_reason", "")
        if finish_reason == "length":
            logger.warning("LLM finish_reason=length（max_tokens 可能不足，答案可能被截断）")
        if not content:
            raise GeneratorError(
                f"LLM 返回空内容（finish_reason={finish_reason}），可能推理耗尽 token 或服务异常"
            )
        return content

    async def generate_stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """流式生成（Phase 2c）：async generator，yield 正文 content token。

        GLM-5.2 是推理模型，流式 chunk 的 delta 可能含 reasoning_content（推理过程）和
        content（正文）两个字段，时序不同（reasoning 通常先吐、可能很长）。用户决策：只推
        正文 content，reasoning_content 丢弃不推前端。

        OpenAI 兼容 SSE 格式：每行 `data: {json}`，末尾 `data: [DONE]`。json 含
        choices[0].delta.content（增量正文）。首 chunk 通常 delta 只有 role 无 content（跳过）。

        异常防御对齐 F2：畸形 chunk（缺 choices/delta）→ GeneratorError（上层降级为 error 事件），
        不让 KeyError/IndexError 冒泡。连接错误/超时由 httpx 抛，上层 catch 降级。
        """
        payload = {
            "model": self._model,
            "messages": [m.to_dict() for m in messages],
            "max_tokens": self._max_tokens,
            "stream": True,
        }
        headers = {"Authorization": f"Bearer {self._key}"}
        import httpx

        client = self._ac()
        try:
            async with client.stream(
                "POST", f"{self._base}/v1/chat/completions", json=payload, headers=headers
            ) as resp:
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data_str)
                        delta = chunk["choices"][0]["delta"]
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError) as e:
                        raise GeneratorError(
                            f"流式响应结构异常，无法解析 delta（line={data_str!r}）：{e}"
                        ) from e
                    # 只取正文 content，丢弃 reasoning_content（用户决策）
                    content = delta.get("content")
                    if content:
                        yield content
        except httpx.HTTPStatusError:
            # HTTP 错误码（4xx/5xx）冒泡，上层 _chat_core catch httpx.HTTPError 降级
            raise
        except httpx.HTTPError as e:
            # 连接错误/超时/读取错误 → GeneratorError（上层降级为 error 事件）
            raise GeneratorError(f"流式生成连接失败：{type(e).__name__}") from e


class FakeGenerator:
    """离线生成替身：按检索结果拼确定性带编号答案，零网络。

    供 /chat 端到端单测：把每个 hit 的 text 摘要 + [n] 编号拼成答案。
    生成质量无关——只验生成→校验→降级链路连通。
    """

    def generate(self, messages: list[Message]) -> str:
        # 从 user message 抽取 <document id="n"> 块，拼成带编号的摘要句
        import html
        import re

        user_content = next((m.content for m in messages if m.role == "user"), "")
        sentences: list[str] = []
        for m in re.finditer(r'<document id="(\d+)">\n(.*?)\n</document>', user_content, re.DOTALL):
            doc_id = m.group(1)
            body = html.unescape(m.group(2).strip())  # 还原 prompt 的 XML 转义（审视 S1）
            # 取 body 首行作摘要（跳过"上下文："行）
            lines = [ln for ln in body.splitlines() if not ln.startswith("上下文：")]
            summary = lines[0][:60] if lines else body[:60]
            sentences.append(f"{summary}[{doc_id}]。")
        return "".join(sentences) if sentences else "根据检索结果无法回答该问题。"

    async def generate_stream(self, messages: list[Message]) -> AsyncIterator[str]:
        """流式替身（Phase 2c）：复用 generate 拿完整答案，按句号切 token yield。

        供 /chat/stream 端到端流式测试（验事件序列），零网络。切分粒度按句（含句末标点），
        模拟真实流式的"逐句产出"节奏——前端 token 事件累积后应能拼回完整答案。
        """
        import re

        full = self.generate(messages)
        # 按句末标点切分，保留标点（中文句号/问号/叹号 + 英文 period）
        parts = re.split(r"(?<=[。！？.])\s*", full)
        for part in parts:
            if part.strip():
                yield part


__all__ = ["FakeGenerator", "Generator", "GeneratorError", "LiteLLMGenerator"]

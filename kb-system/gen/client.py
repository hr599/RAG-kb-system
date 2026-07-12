"""LLM 生成客户端（设计 §5.6 / v2 §5.4）。

Phase 2a 非流式：同步调用 chat-main（OpenAI 兼容端点）返回完整答案。
对齐 office_synth 的裸 httpx 调用模式（POST {litellm_base_url}/v1/chat/completions，
model="chat-main"，master_key header）。

Phase 2b 将上 SSE 流式（acompletion stream=True + sse-starlette），届时扩展 Protocol。
复用 httpx.Client 连接池（对齐 embedder/reranker 懒加载风格）。
"""

from __future__ import annotations

import logging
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
        max_tokens: int = 1024,
        timeout: float = 60.0,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key = master_key
        self._model = model
        self._max_tokens = max_tokens
        self._timeout = timeout
        self._client: httpx.Client | None = None  # 懒加载复用连接池

    def _c(self):  # type: ignore[no-untyped-def]
        import httpx

        if self._client is None:
            self._client = httpx.Client(timeout=self._timeout)
        return self._client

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
        默认 1024，可经 settings.gen_max_tokens 或构造参数调参（审视 rev1）。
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


__all__ = ["FakeGenerator", "Generator", "GeneratorError", "LiteLLMGenerator"]

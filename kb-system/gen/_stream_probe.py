"""generate_stream 真跑探针（一次性验证脚本，Phase 2c SSE）。

真跑验证三个核心未知（代码里的假设未经真实验证）：
    1. deepseek-v4-pro 流式 SSE 的 reasoning_content 在哪个字段？代码假设 delta.reasoning_content，
       但 DeepSeek 真实返回可能用 delta.reasoning 或顶级 reasoning_content。
    2. reasoning 与 content 的时序：reasoning 先吐完再吐正文？还是交错？
    3. 首 token 延迟（reasoning 模型可能首 token 很慢）。

用法（真跑需本机 LiteLLM 容器 + DEEPSEEK_API_KEY）：
    # 起栈
    export DEEPSEEK_API_KEY="你的真实key"
    docker compose -f deploy/docker-compose.infra.yml up -d litellm redis

    # 模式 1：原始 SSE dump（不经过 generate_stream，看真实字段结构）
    python -m gen._stream_probe --raw

    # 模式 2：经 generate_stream（验丢弃 reasoning 后只 yield 正文）
    python -m gen._stream_probe

    # 模式 3：直连 DeepSeek（跳过 LiteLLM，--direct 对照）
    python -m gen._stream_probe --raw --direct
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time

# 触发推理的问句（让 deepseek-v4-pro 吐 reasoning_content，验证字段 + 时序）
_PROBE_QUERY = "请计算 17 * 23 并解释过程，然后用一句话总结。"

_PROMPT_MESSAGES = [
    {"role": "system", "content": "你是计算助手。简要回答。"},
    {"role": "user", "content": _PROBE_QUERY},
]


async def raw_sse_dump(base_url: str, api_key: str, model: str) -> None:
    """模式 1：直接 httpx 流式读原始 SSE，dump 每个 chunk 的完整 JSON。

    不过 generate_stream，直接看 LiteLLM/DeepSeek 返回的原始结构——这是验证字段名假设的
    ground truth。重点观察：每个 chunk 的 delta 里有哪些字段（content/reasoning_content/
    role/finish_reason），以及它们的时序。
    """
    import httpx

    print("=" * 70)
    print("模式 1：原始 SSE dump（验证 reasoning_content 字段名 + 时序）")
    print(f"端点: {base_url}/v1/chat/completions | model={model}")
    print(f"问句: {_PROBE_QUERY}")
    print("=" * 70)

    payload = {"model": model, "messages": _PROMPT_MESSAGES, "max_tokens": 4096, "stream": True}
    headers = {"Authorization": f"Bearer {api_key}"}

    t0 = time.perf_counter()
    t_first_content = None
    t_first_reasoning = None
    n_chunks = 0
    n_content_chunks = 0
    n_reasoning_chunks = 0
    all_delta_keys: set[str] = set()

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:  # noqa: SIM117
            async with client.stream(
                "POST", f"{base_url}/v1/chat/completions", json=payload, headers=headers
            ) as resp:
                print(f"\nHTTP {resp.status_code}")
                if resp.status_code != 200:
                    body = await resp.aread()
                    print(f"错误响应体: {body[:500]}")
                    return
                resp.raise_for_status()

                async for line in resp.aiter_lines():
                    if not line.startswith("data:"):
                        continue
                    data_str = line[len("data:") :].strip()
                    if data_str == "[DONE]":
                        print(f"\n[DONE] 收到，流结束。总耗时 {time.perf_counter()-t0:.2f}s")
                        break
                    n_chunks += 1
                    try:
                        chunk = json.loads(data_str)
                    except json.JSONDecodeError:
                        print(f"  [warn] 非 JSON 行: {data_str[:100]}")
                        continue

                    delta = chunk.get("choices", [{}])[0].get("delta", {})
                    delta_keys = set(delta.keys())
                    all_delta_keys |= delta_keys

                    # 记录时序
                    if "reasoning_content" in delta and t_first_reasoning is None:
                        t_first_reasoning = time.perf_counter() - t0
                    if "content" in delta and delta.get("content") and t_first_content is None:
                        t_first_content = time.perf_counter() - t0

                    if "content" in delta and delta["content"]:
                        n_content_chunks += 1
                    if "reasoning_content" in delta and delta["reasoning_content"]:
                        n_reasoning_chunks += 1

                    # 前 8 个 chunk 完整 dump（看结构 + 时序）
                    if n_chunks <= 8:
                        print(f"\n  chunk#{n_chunks} delta keys={delta_keys}")
                        print(f"    完整: {json.dumps(delta, ensure_ascii=False)[:200]}")
                    elif n_chunks == 9:
                        print("\n  ...（后续 chunk 省略，只统计）")

    except httpx.HTTPError as e:
        print(f"\n[错误] httpx: {type(e).__name__}: {e}")
        return

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 70)
    print("汇总")
    print(f"  总耗时: {elapsed:.2f}s | 总 chunk: {n_chunks}")
    print(f"  出现过的 delta 字段: {sorted(all_delta_keys)}")
    print(f"  含 reasoning_content 的 chunk: {n_reasoning_chunks}")
    print(f"  含 content 的 chunk: {n_content_chunks}")
    if t_first_reasoning:
        print(f"  首 reasoning 时间: {t_first_reasoning:.2f}s")
    else:
        print("  首 reasoning: 无")
    if t_first_content:
        print(f"  首 content 时间: {t_first_content:.2f}s")
    else:
        print("  首 content: 无")
    if t_first_reasoning and t_first_content:
        seq = "reasoning 先" if t_first_reasoning < t_first_content else "content 先"
        print(f"  时序: {seq}（差 {abs(t_first_content - t_first_reasoning):.2f}s）")

    # 关键判定
    print("\n" + "=" * 70)
    print("关键判定（对照 generate_stream 代码假设）")
    if "reasoning_content" in all_delta_keys:
        print("  ✅ delta.reasoning_content 字段存在——代码丢弃逻辑有效")
    else:
        other_reason = [k for k in all_delta_keys if "reason" in k.lower()]
        if other_reason:
            print(f"  ⚠️ 无 delta.reasoning_content，但有 {other_reason}——代码假设字段名不对！需修")
        else:
            print("  ℹ️ 无任何 reasoning 字段——deepseek-v4-pro 经 LiteLLM 可能不透传 reasoning")
    if t_first_reasoning and t_first_content and t_first_reasoning < t_first_content:
        print("  ⚠️ reasoning 先于 content——首 token 延迟会被 reasoning 拖长（流式体验关注）")


async def via_generate_stream(base_url: str, api_key: str) -> None:
    """模式 2：经 LiteLLMGenerator.generate_stream，验丢弃 reasoning 后只 yield 正文。"""
    from gen.client import LiteLLMGenerator
    from gen.prompt import Message

    print("=" * 70)
    print("模式 2：经 generate_stream（验丢弃 reasoning，只 yield 正文 content）")
    print("=" * 70)

    gen = LiteLLMGenerator(base_url, api_key, model="chat-main", max_tokens=4096)
    messages = [
        Message(role="system", content="你是计算助手。简要回答。"),
        Message(role="user", content=_PROBE_QUERY),
    ]

    t0 = time.perf_counter()
    t_first = None
    tokens: list[str] = []
    try:
        async for token in gen.generate_stream(messages):
            if t_first is None:
                t_first = time.perf_counter() - t0
            tokens.append(token)
            print(f"  [{time.perf_counter()-t0:6.2f}s] token: {token!r}")
    except Exception as e:
        print(f"\n[错误] {type(e).__name__}: {e}")
        return

    elapsed = time.perf_counter() - t0
    full = "".join(tokens)
    print("\n" + "=" * 70)
    print("汇总")
    if t_first:
        print(f"  总耗时: {elapsed:.2f}s | 首 token: {t_first:.2f}s")
    else:
        print("  无 token yield")
    print(f"  token 数: {len(tokens)}")
    print(f"  拼回正文: {full!r}")


def main() -> int:
    parser = argparse.ArgumentParser(description="generate_stream 真跑探针")
    parser.add_argument("--raw", action="store_true", help="原始 SSE dump 模式（不过 generate_stream）")
    parser.add_argument("--direct", action="store_true", help="直连 DeepSeek（跳过 LiteLLM）")
    parser.add_argument("--base-url", default=None, help="覆盖 base_url")
    parser.add_argument("--api-key", default=None, help="覆盖 api_key（默认从 DEEPSEEK_API_KEY 读）")
    args = parser.parse_args()

    import os

    if args.direct:
        base_url = "https://api.deepseek.com"
        api_key = args.api_key or os.getenv("DEEPSEEK_API_KEY", "")
        model = "deepseek-v4-pro"  # 直连用真实模型名
        if not api_key:
            print("错误：--direct 需 DEEPSEEK_API_KEY 环境变量或 --api-key")
            return 1
    else:
        try:
            from ingest.config import get_settings

            s = get_settings()
            base_url = args.base_url or s.litellm_base_url
            api_key = s.litellm_master_key
        except Exception:
            base_url = args.base_url or "http://localhost:4000"
            api_key = "sk-internal-change-me"
        model = "chat-main"

    if args.raw:
        asyncio.run(raw_sse_dump(base_url, api_key, model))
    else:
        asyncio.run(via_generate_stream(base_url, api_key))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

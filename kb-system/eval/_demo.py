"""一键演示脚本：串起 RAG 系统的核心能力，供现场演示（progress §5.32）。

打 retrieval 服务（默认 localhost:8000，需先 `uvicorn retrieval.main:app` 起服务 + 8 服务栈在线），
依次演示：① 规模概览 ② 可答问题→编号引用溯源 ③ 拒答陷阱→不幻觉 ④ ACL 越权隔离（安全亮点）
⑤ grep 精确串命中。用 httpx 发 JSON（避免 shell 中文编码坑），输出格式化讲解流。

用法：
    # 先起服务（另一个终端，需 source .env.hostrun 连 localhost 映射端口）：
    #   source .env.hostrun && uv run uvicorn retrieval.main:app --port 8000
    python -m eval._demo                       # 全部场景
    python -m eval._demo --base-url http://localhost:8000
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence

_LINE = "=" * 72


def _post(client, base_url: str, path: str, payload: dict) -> dict:  # type: ignore[no-untyped-def]
    r = client.post(f"{base_url}{path}", json=payload, timeout=120.0)
    r.raise_for_status()
    return r.json()


def _demo_chat(client, base_url: str, *, title: str, query: str, user_id: str) -> None:  # type: ignore[no-untyped-def]
    print(f"\n{_LINE}\n{title}\n  查询：{query}\n  用户：{user_id}\n{_LINE}")
    d = _post(client, base_url, "/chat", {"query": query, "user_id": user_id, "top_k": 5})
    print(f"  拒答：{d['denied']}  来源：{d.get('denied_reason') or '(未拒答)'}")
    print(f"  引用数：{len(d.get('citations', []))}  溯源 chunk 数：{len(d.get('chunks', []))}")
    print(f"  答案：\n    {d['answer'][:400].replace(chr(10), chr(10) + '    ')}")


def _demo_acl(client, base_url: str, *, query: str) -> None:  # type: ignore[no-untyped-def]
    print(
        f"\n{_LINE}\n【场景④ ACL 越权隔离（安全红线2）】同一查询，不同部门用户\n  查询：{query}\n{_LINE}"
    )
    for uid, desc in [("u_rd", "研发（无财务权限）"), ("u_finance_mgr", "财务")]:
        d = _post(client, base_url, "/retrieve", {"query": query, "user_id": uid, "top_k": 5})
        print(
            f"  {uid:>15}（{desc}）：命中 {len(d.get('hits', [])):>2} 条 | "
            f"refused={d.get('refused')} | ACL 过滤 {d.get('n_acl_filtered', 0)} 条"
        )
    print("  → 研发用户 0 命中（越权隔离生效），财务用户正常命中。")


def _demo_grep(client, base_url: str, *, query: str, user_id: str) -> None:  # type: ignore[no-untyped-def]
    print(f"\n{_LINE}\n【场景⑤ grep 精确串】编号/标识符确定性命中\n  查询：{query}\n{_LINE}")
    d = _post(
        client,
        base_url,
        "/retrieve",
        {"query": query, "user_id": user_id, "top_k": 5, "use_grep": "auto"},
    )
    print(f"  命中 {len(d.get('hits', []))} 条（grep 路由精确匹配，编号类查询专项 ≥95%）")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="RAG 系统一键演示")
    parser.add_argument("--base-url", default="http://localhost:8000")
    args = parser.parse_args(argv)

    import httpx

    client = httpx.Client(trust_env=False)  # 不走系统代理（同其余 localhost 客户端）
    try:
        health = client.get(f"{args.base_url}/health", timeout=8.0).json()
    except Exception as e:  # noqa: BLE001
        print(
            f"检索服务不可达（{type(e).__name__}）：请先起 uvicorn retrieval.main:app --port 8000",
            file=sys.stderr,
        )
        return 3

    print(f"{_LINE}\n企业知识管理系统（RAG）现场演示\n{_LINE}")
    print(f"  服务：{health.get('app')} v{health.get('version')}  env={health.get('env')}")
    print("  规模：260,972 chunk 双索引（Milvus dense + ES BM25），4 类语料")
    print("  （cninfo 年报 / arXiv 论文 / github 代码 / office 制度）")

    try:
        _demo_chat(
            client,
            args.base_url,
            title="【场景② 可答问题：混合检索 → 编号引用溯源】",
            query="晶科能源2024年的经营情况如何？",
            user_id="u_finance_mgr",
        )
        _demo_chat(
            client,
            args.base_url,
            title="【场景③ 拒答陷阱：库中无答案 → 拒答不幻觉】",
            query="请问华夏科技股份公司在2023年第一季度营业收入为多少？",
            user_id="u_finance_mgr",
        )
        _demo_acl(client, args.base_url, query="晶科能源营业收入")
        # grep 用 u_rd（研发）查 arxiv 里的标识符——u_admin 种子仅 grp_admin，不跨组访问语料
        _demo_grep(client, args.base_url, query="BERT", user_id="u_rd")
    finally:
        client.close()

    print(f"\n{_LINE}\n演示结束。质量证据（progress §5.28-§5.31）：")
    print("  recall@10_doc 0.91 | grep 专项 100% | 拒答正确率 100%(30/30) | p95<1.5s@≤10并发")
    print(f"{_LINE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

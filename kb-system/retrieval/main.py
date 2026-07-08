"""检索服务（FastAPI）。

M0 阶段：仅提供 /health 与根路径，用于基座健康检查验证（v2 §1.3 DoD #1）。

后续阶段交付物（v2 §5）：
    - 混合检索管线 retrieve()：Milvus dense+sparse 库内 RRF + ES BM25 跨引擎 RRF
    - rerank（bge-reranker-v2-m3）
    - agentic grep 工具（v2 §5.3）
    - 查询理解 rewrite/HyDE（按需，v2 §5.2）
    - 生成与引用溯源（编号引用 + 后校验 + 拒答，v2 §5.4）
    - 三层 ACL 过滤接入（authz 模块，v2 §6.1）

启动：uvicorn retrieval.main:app --reload
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(
    title="kb-system retrieval",
    description="企业海量文档智能知识管理系统 —— 检索服务",
    version="0.1.0",
)

_START_AT = time.time()


class HealthStatus(BaseModel):
    """健康检查响应。M0 仅返回应用自身存活；后续阶段接入依赖探活。"""

    status: str
    app: str
    version: str
    uptime_s: float
    env: str
    # TODO(M3/M4)：接入下游依赖探活（postgres/milvus/elasticsearch/redis/tei/litellm）
    # 参考 deploy/docker-compose.infra.yml 的服务名与端口
    dependencies: dict[str, str] = {}


@app.get("/")
async def root() -> dict[str, str]:
    """根路径，返回服务自描述。"""
    return {"app": "kb-system retrieval", "version": "0.1.0", "health": "/health"}


@app.get("/health", response_model=HealthStatus)
async def health() -> HealthStatus:
    """健康检查端点（M0 DoD #1 基座健康验证入口）。

    M0：仅返回应用存活。
    后续：聚合各存储/推理依赖健康状态（设计文档 §8.6）。
    """
    return HealthStatus(
        status="ok",
        app="kb-system retrieval",
        version="0.1.0",
        uptime_s=round(time.time() - _START_AT, 2),
        env=os.getenv("APP_ENV", "dev"),
    )


# TODO(M4, v2 §5.1)：实现混合检索
# async def retrieve(query: str, user: User, top_k: int = 8):
#     scope = authz.coarse_scope(user)
#     q_dense, q_sparse = await embed(query)
#     bm25_hits, vec_hits = await asyncio.gather(
#         es.search(...), milvus.hybrid_search(..., ranker=RRFRanker(k=60), ...))
#     fused = rrf_fuse([bm25_hits, vec_hits], k=60)[:50]
#     fused = [c for c in fused if authz.check(user, c.doc_id)]
#     reranked = await rerank(query, fused)
#     return attach_parents(reranked[:top_k])

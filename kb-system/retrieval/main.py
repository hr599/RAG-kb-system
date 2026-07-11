"""检索服务（FastAPI）。

M4 Phase 1：/health + POST /retrieve（混合检索 + 三层 ACL + rerank + 回填 parent，非流式）。

后续阶段交付物（v2 §5）：
    - agentic grep 工具（v2 §5.3）
    - 查询理解 rewrite/HyDE（按需，v2 §5.2）
    - 生成与引用溯源 + SSE /chat（编号引用 + 后校验 + 拒答，v2 §5.4）

启动：uvicorn retrieval.main:app --reload
"""

from __future__ import annotations

import os
import time

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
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


class RetrieveRequest(BaseModel):
    query: str
    user_id: str
    top_k: int = 8
    use_grep: str = "off"  # 占位：agentic grep 留后续阶段


class RetrievedChunkOut(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    chunk_type: str
    text: str
    parent_text: str = ""


class RetrieveResponse(BaseModel):
    hits: list[RetrievedChunkOut]
    truncated_by_acl: bool
    refused: bool
    n_candidates: int


class _Components:
    """检索组件惰性单例（首个请求构造、复用连接）。真跑需 Milvus/ES/TEI/PG 就位。"""

    def __init__(self) -> None:
        self._ready = False

    def ensure(self):  # type: ignore[no-untyped-def]
        if self._ready:
            return
        from authz.core import AclChecker
        from index.embedder import TEIEmbedder
        from index.es_store import ElasticFullTextStore
        from index.milvus_store import MilvusVectorStore
        from ingest.config import get_settings
        from ingest.db import get_sessionmaker
        from parse.storage import MinioParsedStorage
        from retrieval.core import RetrieveConfig
        from retrieval.rerank import TEIReranker

        settings = get_settings()
        self.session_local = get_sessionmaker()
        self.storage = MinioParsedStorage(settings)
        self.embedder = TEIEmbedder.from_settings(settings)
        self.vector_store = MilvusVectorStore.from_settings(settings)
        self.fulltext_store = ElasticFullTextStore.from_settings(settings)
        self.reranker = TEIReranker.from_settings(settings)
        self.checker = AclChecker()
        self.cfg = RetrieveConfig.from_settings(settings)
        self._ready = True


_components = _Components()


def _run_retrieve(req: RetrieveRequest) -> RetrieveResponse:
    from authz.core import load_user
    from retrieval.core import RetrieveConfig, retrieve

    _components.ensure()
    cfg = RetrieveConfig(
        rrf_k=_components.cfg.rrf_k,
        candidate_size=_components.cfg.candidate_size,
        fuse_top=_components.cfg.fuse_top,
        top_k=req.top_k,
        rerank_min_score=_components.cfg.rerank_min_score,
    )
    session = _components.session_local()
    try:
        user = load_user(session, req.user_id)
        result = retrieve(
            session=session,
            storage=_components.storage,
            embedder=_components.embedder,
            vector_store=_components.vector_store,
            fulltext_store=_components.fulltext_store,
            reranker=_components.reranker,
            checker=_components.checker,
            user=user,
            query=req.query,
            cfg=cfg,
        )
        return RetrieveResponse(
            hits=[RetrievedChunkOut(**vars(h)) for h in result.hits],
            truncated_by_acl=result.truncated_by_acl,
            refused=result.refused,
            n_candidates=result.n_candidates,
        )
    finally:
        session.close()


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_endpoint(req: RetrieveRequest) -> RetrieveResponse:
    """混合检索（三层 ACL + rerank + 回填 parent）。同步管线在线程池跑，不阻塞事件循环。

    生成与流式 /chat 留后续阶段；本端点直接返回排序后的 chunk + parent 上下文。
    """
    return await run_in_threadpool(_run_retrieve, req)

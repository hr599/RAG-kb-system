"""检索 + 生成服务（FastAPI）。

M4 Phase 1：/health + POST /retrieve（混合检索 + 三层 ACL + rerank + 回填 parent，非流式）。
M4 Phase 2a：POST /chat（非流式端到端问答：检索 → 编号引用生成 → 引用后校验 → 拒答）。

后续阶段交付物（v2 §5）：
    - SSE 流式 /chat（Phase 2b：token/citation/done 事件 + sse-starlette）
    - agentic grep 工具（v2 §5.3）
    - 查询理解 rewrite/HyDE（按需，v2 §5.2）

启动：uvicorn retrieval.main:app --reload
"""

from __future__ import annotations

import logging
import os
import time
from typing import Literal

from fastapi import FastAPI
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, Field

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
    # 审视 I2：Literal 校验，拒绝无效值（"AUTO"/"true"/拼写错误）静默关闭 grep
    use_grep: Literal["auto", "off", "on"] = "auto"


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
    truncated_by_fuse_top: bool = False  # 审视 A1：达 fuse_top 上限（正常截断，非越权）
    refused: bool
    n_candidates: int
    n_acl_filtered: int = 0  # 第 3 层剔除的越权候选数


# ── Phase 2a：/chat 非流式端到端问答 ──


class ChatRequest(BaseModel):
    """端到端问答请求（Phase 2a 非流式）。conversation_id 多轮留 Phase 2b。"""

    query: str = Field(
        ..., max_length=2000, description="用户问题（审视 M1：长度上限防注入放大/成本"
    )
    user_id: str
    top_k: int = Field(8, ge=1, le=20, description="返回 chunk 数上限（审视 M6）")


class ChunkRefOut(BaseModel):
    """引用可回溯的 chunk 标识（审视 M3：citation refs 是 [n] 编号，需能映射回 chunk_id）。"""

    chunk_id: str
    doc_id: str


class CitationOut(BaseModel):
    """单条引用句的校验结果（出参）。"""

    sentence: str
    refs: list[int]
    passed: bool
    reason: str = ""
    overlap_score: float = 0.0


class ChatResponse(BaseModel):
    """端到端问答响应（Phase 2a 非流式）。

    denied=True 时 answer 为拒答文案、citations 为空。
    denied_reason 区分拒答来源（审视 F1/F2，避免前端靠 answer 文案子串匹配）：
      - "refused": 检索无有效结果（rerank 低分/无命中/ACL 收窄）
      - "generation_unavailable": 检索成功但生成失败（网络/空 content）
      - "retrieval_unavailable": 检索基础设施失败（PG/Milvus/ES/TEI）
    chunks：编号 [1]..[N] 对应的 chunk 标识（与 build_prompt/verify 共享 order_hits），
    供前端/审计（§3.3.4 audit_log retrieved_chunk_ids）从 [n] 回溯到具体 chunk。
    denied=True 时 chunks 为空（不泄漏检索命中）。
    """

    answer: str
    citations: list[CitationOut] = []
    chunks: list[ChunkRefOut] = []
    denied: bool = False
    denied_reason: str = ""
    n_degraded: int = 0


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
        # Phase 2a：生成组件（chat-main 客户端 + NLI judge）
        from gen.client import LiteLLMGenerator

        self.generator = LiteLLMGenerator.from_settings(settings)
        self.nli_judge = None  # NLI 二级校验暂关（Phase 2a 先只做重叠一级；真跑可接 chat-cheap）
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
        use_grep=req.use_grep,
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
            truncated_by_fuse_top=result.truncated_by_fuse_top,
            refused=result.refused,
            n_candidates=result.n_candidates,
            n_acl_filtered=result.n_acl_filtered,
        )
    finally:
        session.close()


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_endpoint(req: RetrieveRequest) -> RetrieveResponse:
    """混合检索（三层 ACL + rerank + 回填 parent）。同步管线在线程池跑，不阻塞事件循环。

    生成与流式 /chat 留后续阶段；本端点直接返回排序后的 chunk + parent 上下文。
    """
    return await run_in_threadpool(_run_retrieve, req)


# 编程 bug 异常类（审视 E1：这些应冒泡成 500 而非被吞成拒答）
# 审视 F5：补 ValueError（UUID 解析脏数据）/ RuntimeError（SQLAlchemy 契约违反）/
# StopIteration（生成器越界）——原元组缺这三类，retrieve 段宽 except 会吞成假拒答。
_PROGRAMMING_BUG_EXC: tuple[type[Exception], ...] = (
    AttributeError,
    KeyError,
    TypeError,
    NameError,
    ImportError,
    IndexError,
    ValueError,
    RuntimeError,
    StopIteration,
)


def _chat_core(result, query, generator, nli_judge) -> ChatResponse:  # type: ignore[no-untyped-def]
    """生成→校验→拒答核心逻辑（可注入组件，审视 S3/S6）。

    从 _run_chat 抽出，使端到端测试能注入 FakeGenerator/可控 generator 直接调真逻辑，
    而非重写一遍（消除 _simulate_chat 假绿）。生成失败（httpx 异常/GeneratorError）降级
    为拒答而非裸 500（§5.6 无来源不陈述哲学）。

    §6.3 ①②④⑤⑥ 注入纵深防御归 M5；Phase 2a 仅落第③项（prompt 标签隔离，S1 已修）
    + query 长度上限（M1，ChatRequest 约束）。
    """
    import httpx

    from gen.client import Generator, GeneratorError
    from gen.prompt import build_prompt, order_hits
    from gen.refusal import GENERATION_UNAVAILABLE, refusal_message
    from gen.verify import verify_answer

    log = logging.getLogger(__name__)
    # 拒答：refused（rerank 低分或无命中）→ 分支文案
    if result.refused:
        return ChatResponse(answer=refusal_message(result), denied=True, denied_reason="refused")

    # 编号→chunk 回溯（审视 M3：[n] 能映射回 chunk_id/doc_id）
    chunks = [ChunkRefOut(chunk_id=h.chunk_id, doc_id=h.doc_id) for h in order_hits(result.hits)]

    try:
        messages = build_prompt(query, result.hits)
        gen: Generator = generator
        raw_answer = gen.generate(messages)
        verified = verify_answer(raw_answer, result.hits, nli_judge=nli_judge)
        return ChatResponse(
            answer=verified.answer,
            citations=[
                CitationOut(
                    sentence=c.sentence,
                    refs=c.refs,
                    passed=c.passed,
                    reason=c.reason,
                    overlap_score=c.overlap_score,
                )
                for c in verified.claims
            ],
            chunks=chunks,
            n_degraded=verified.n_degraded,
        )
    except (httpx.HTTPError, GeneratorError) as e:
        # 审视 H2：只捕获预期失败（网络异常/空 content），编程 bug 冒泡成 500。
        log.warning("生成失败，降级为拒答：%s", type(e).__name__)
        # 审视 M-chat：denied 时不泄漏检索命中（chunks 清空，对齐 refused 分支）
        return ChatResponse(
            answer=GENERATION_UNAVAILABLE, denied=True, denied_reason="generation_unavailable"
        )


def _run_chat(req: ChatRequest) -> ChatResponse:
    """端到端问答（Phase 2a 非流式）：检索 → _chat_core（生成/校验/拒答）。

    流程：load_user → retrieve() → _chat_core（refused? 拒答 : build_prompt → generate → verify）。
    """
    from authz.core import load_user
    from gen.refusal import RETRIEVAL_UNAVAILABLE
    from retrieval.core import RetrieveConfig, retrieve

    log = logging.getLogger(__name__)
    _components.ensure()
    cfg = RetrieveConfig(
        rrf_k=_components.cfg.rrf_k,
        candidate_size=_components.cfg.candidate_size,
        fuse_top=_components.cfg.fuse_top,
        top_k=req.top_k,
        rerank_min_score=_components.cfg.rerank_min_score,
        use_grep="auto",  # /chat 默认 auto（编号类查询经 grep 增强召回）
    )
    session = _components.session_local()
    try:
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
        except _PROGRAMMING_BUG_EXC:
            # 审视 E1：编程 bug 冒泡（与 _chat_core H2 原则一致），不被吞成假拒答
            raise
        except Exception as e:  # noqa: BLE001 — 基础设施异常降级（审视 H1/E1）
            log.warning("检索失败，降级为拒答：%s", type(e).__name__)
            return ChatResponse(
                answer=RETRIEVAL_UNAVAILABLE, denied=True, denied_reason="retrieval_unavailable"
            )
        return _chat_core(result, req.query, _components.generator, _components.nli_judge)
    finally:
        session.close()


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest) -> ChatResponse:
    """端到端问答（Phase 2a 非流式）：检索 → 编号引用生成 → 引用后校验 → 拒答。

    同步管线在线程池跑。Phase 2b 将改为 SSE 流式（token/citation/done 事件）。
    """
    return await run_in_threadpool(_run_chat, req)

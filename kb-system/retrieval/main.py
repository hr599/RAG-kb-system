"""检索 + 生成服务（FastAPI）。

M4 Phase 1：/health + POST /retrieve（混合检索 + 三层 ACL + rerank + 回填 parent，非流式）。
M4 Phase 2a：POST /chat（非流式端到端问答：检索 → 编号引用生成 → 引用后校验 → 拒答）。
M4 Phase 2c：POST /chat/stream（SSE 流式：refused/token/done/error 事件，只推正文 content，
    reasoning_content 丢弃；引用后校验留 done 事件后整段做，复用 verify_answer）。

后续阶段交付物（v2 §5）：
    - agentic grep 工具（v2 §5.3，当前确定性路由已替代）
    - 查询理解 rewrite/HyDE（按需，v2 §5.2）
    - p95 压测 / 300 golden 真跑标注


启动：uvicorn retrieval.main:app --reload
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import AsyncIterator
from typing import Literal
from uuid import uuid4

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from sqlalchemy import select
from starlette.responses import StreamingResponse

app = FastAPI(
    title="kb-system retrieval",
    description="企业海量文档智能知识管理系统 —— 检索服务",
    version="0.1.0",
)

# 自服务与管理层端点（/auth /admin，草图 §9）
from authz.router import router as _self_service_router  # noqa: E402

app.include_router(_self_service_router)

# CORS：解锁浏览器前端跨源调用（前端 dev server 与后端不同源）。
# 开发期默认放开全部来源（RETRIEVAL_CORS_ORIGINS 逗号分隔可收紧，如 http://localhost:5173）。
# 生产应收紧为具体前端域名；当前身份走 body 的 user_id、无 Cookie，故不开 allow_credentials。
_cors_origins = [
    o.strip() for o in os.environ.get("RETRIEVAL_CORS_ORIGINS", "*").split(",") if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

_START_AT = time.time()


@app.middleware("http")
async def _metrics_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
    """统一记请求延迟 + 计数（QPS 源），覆盖所有端点。指标写在 finally，绝不吞异常/改响应。

    /metrics 自身不计（避免抓取噪声）。endpoint 用 path（固定集合、无路径参数 → 无基数爆炸）。
    """
    if request.url.path == "/metrics":
        return await call_next(request)
    from retrieval.metrics import REQUEST_LATENCY, REQUEST_TOTAL

    start = time.perf_counter()
    outcome = "5xx"
    try:
        response = await call_next(request)
        outcome = f"{response.status_code // 100}xx"
        return response
    finally:
        # label 用**匹配到的路由模板**（固定集合）；未匹配（404/乱路径）归 "<unmatched>"，
        # 防未认证端点被随机路径打爆 label 基数 → 时序无限增长（审视 M9 #1）。
        route = request.scope.get("route")
        endpoint = getattr(route, "path", None) or "<unmatched>"
        REQUEST_LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
        REQUEST_TOTAL.labels(endpoint=endpoint, outcome=outcome).inc()


@app.get("/metrics")
async def metrics_endpoint():  # type: ignore[no-untyped-def]
    """Prometheus 抓取端点（设计 §8）。惰性刷新对账 gauge（best-effort，组件未就绪则跳过）。"""
    from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
    from starlette.responses import Response

    from retrieval.metrics import refresh_reconcile_gauge

    if _components._ready:
        refresh_reconcile_gauge(_components.session_local)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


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
    # query 长度上限（Phase 3）：always-on HyDE 把 query→LLM 面扩到每请求，对齐 ChatRequest.query
    # 的 2000 cap，限注入放大与成本
    query: str = Field(..., max_length=2000)
    user_id: str
    top_k: int = 8
    # 审视 I2：Literal 校验，拒绝无效值（"AUTO"/"true"/拼写错误）静默关闭 grep
    use_grep: Literal["auto", "off", "on"] = "auto"
    # HyDE 模式（M4 Phase 3，§5.35）：off | fallback（首轮 refused 触发二次检索）| always（首轮
    # 融合 hypo-dense 臂，闭语义鸿沟）。默认 None = 用服务端设置（RETRIEVAL_HYDE_MODE，默认 off）；
    # 显式传值则 per-request 覆盖。
    hyde_mode: Literal["off", "fallback", "always"] | None = None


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
    request_id: str = ""  # M9：每请求唯一 id，供 /feedback 回链快照


# ── Phase 2a：/chat 非流式端到端问答 ──


class ChatRequest(BaseModel):
    """端到端问答请求（Phase 2a 非流式）。conversation_id 多轮留 Phase 2b。"""

    query: str = Field(
        ..., max_length=2000, description="用户问题（审视 M1：长度上限防注入放大/成本"
    )
    user_id: str
    top_k: int = Field(8, ge=1, le=20, description="返回 chunk 数上限（审视 M6）")


class ChunkRefOut(BaseModel):
    """引用可回溯的 chunk 标识（审视 M3：citation refs 是 [n] 编号，需能映射回 chunk_id）。

    前端证据抽屉（frontend-design §3.6）需渲染 chunk_type / score / 原文 / parent 上下文 /
    密级 Lx / acl_groups——故除标识外附这些富字段。denied=True 时上层清空 chunks（不泄漏），
    故这些字段只在成功作答时出现。classification/acl_groups 来自 Document（doc-meta 批量查）。
    """

    chunk_id: str
    doc_id: str
    chunk_type: str = ""
    score: float = 0.0  # rerank 分（非 BM25/内积原生分）
    text: str = ""
    parent_text: str = ""
    classification: int = 0  # 密级 0 普通 / 1 重要 / 2 核心
    acl_groups: list[str] = []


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
    # 审视 F1/F2：结构化区分 refused 的两个子因，避免前端靠 answer 文村子串匹配。
    # truncated_by_acl=True 表示"库里有但越权剔除光了"（权限受限）；False 表示"真无相关内容"。
    truncated_by_acl: bool = False
    request_id: str = ""  # M9：每请求唯一 id，供 /feedback 回链快照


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
        # ES 启动探活（防"上传一个全部消失"事故）：red/不可达时 warning 继续启动（fail-open，
        # 不阻塞——ES 没起时服务要能拉起，首请求会重试）。之前 red 时完全静默，首请求才 503。
        log = logging.getLogger(__name__)
        try:
            es_health = self.fulltext_store._c().cluster.health()
            if es_health.get("status") == "red":
                log.warning(
                    "⚠ ES 集群状态 red，全文检索/入库可能失败（继续启动）。检查分片分配。"
                )
        except Exception as e:
            log.warning("⚠ ES 探活失败（继续启动，首请求会重试）：%s", e)
        self.reranker = TEIReranker.from_settings(settings)
        self.checker = AclChecker()
        self.cfg = RetrieveConfig.from_settings(settings)
        # Phase 2a：生成组件（chat-main 客户端 + NLI judge）
        from gen.client import LiteLLMGenerator

        self.generator = LiteLLMGenerator.from_settings(settings)
        self.nli_judge = None  # NLI 二级校验暂关（Phase 2a 先只做重叠一级；真跑可接 chat-cheap）
        # HyDE 组件（复用 chat-main generator 包装）。默认 off，仅 fallback/always 模式用——
        # 构造 generator 无副作用（懒加载连接）。
        from retrieval.hyde import LiteLLMHydeGenerator

        self.hyde_generator = LiteLLMHydeGenerator(self.generator)
        self._ready = True


_components = _Components()


def _run_retrieve(req: RetrieveRequest, client_ip: str | None = None) -> RetrieveResponse:
    from authz.audit import log_audit
    from authz.core import load_user
    from retrieval.core import RetrieveConfig, retrieve
    from retrieval.metrics import note_audit, record_acl_filtered, record_denial

    _components.ensure()
    t0 = time.perf_counter()
    request_id = uuid4()  # M9：本请求唯一 id（写审计 + 回响应供 /feedback 回链）
    cfg = RetrieveConfig(
        rrf_k=_components.cfg.rrf_k,
        candidate_size=_components.cfg.candidate_size,
        fuse_top=_components.cfg.fuse_top,
        top_k=req.top_k,
        rerank_min_score=_components.cfg.rerank_min_score,
        use_grep=req.use_grep,
        # HyDE 模式：req 显式传值覆盖，否则用服务端设置（_components.cfg 由 from_settings 读 env）
        hyde_mode=req.hyde_mode if req.hyde_mode is not None else _components.cfg.hyde_mode,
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
            hyde_generator=getattr(_components, "hyde_generator", None),
        )
        # M9 指标：越权剔除数 + 拒答计数（复用已算值，纯内存）
        record_acl_filtered(result.n_acl_filtered)
        if result.refused:
            record_denial("refused")
        # 审计（§6.4）：query（正常）/ denied（拒答或越权全剔致 refused）。独立 session 写，
        # best-effort（写失败不反噬本请求）。用 _components.session_local（业务 session 只读、无 commit）。
        # note_audit：审计写失败 → kb_audit_write_fail_total +1（M9 §10.1 告警）。
        note_audit(
            log_audit(
                _components.session_local,
                user_id=req.user_id,
                action="denied" if result.refused else "query",
                query_text=req.query,
                retrieved_chunk_ids=[h.chunk_id for h in result.hits],
                latency_ms=int((time.perf_counter() - t0) * 1000),
                client_ip=client_ip,
                denied=result.refused,
                request_id=request_id,
            )
        )
        return RetrieveResponse(
            hits=[RetrievedChunkOut(**vars(h)) for h in result.hits],
            truncated_by_acl=result.truncated_by_acl,
            truncated_by_fuse_top=result.truncated_by_fuse_top,
            refused=result.refused,
            n_candidates=result.n_candidates,
            n_acl_filtered=result.n_acl_filtered,
            request_id=str(request_id),
        )
    except _PROGRAMMING_BUG_EXC:
        # 审视对称性（独立核验发现）：与 _run_chat / _stream_chat 一致——编程 bug
        # （ValueError/AttributeError 等）冒泡成 500，不被吞成假拒答。当前 _run_retrieve
        # 无宽 except，ValueError 本就自然冒泡（行为等价）；补此分支使三端点结构对称，
        # 并防未来有人加 except Exception 降级时误吞编程 bug（如 prod 下 load_user 抛
        # ValueError、core.py 的 UUID(c) 脏数据）。检索端点不降级为拒答文案（与 /chat 不同）。
        raise
    finally:
        session.close()


@app.post("/retrieve", response_model=RetrieveResponse)
async def retrieve_endpoint(req: RetrieveRequest, request: Request) -> RetrieveResponse:
    """混合检索（三层 ACL + rerank + 回填 parent）。同步管线在线程池跑，不阻塞事件循环。

    生成与流式 /chat 留后续阶段；本端点直接返回排序后的 chunk + parent 上下文。
    """
    client_ip = request.client.host if request.client else None
    return await run_in_threadpool(_run_retrieve, req, client_ip)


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


def _load_doc_meta(session, doc_ids: list[str]) -> dict[str, tuple[int, list[str]]]:  # type: ignore[no-untyped-def]
    """doc_id → (classification, acl_groups)。证据抽屉要渲染密级/可见组（frontend-design §3.6），
    这些是 Document 层属性，retrieval 的 RetrievedChunk 不带。按 unique doc_id 批量查（一跳，
    避免每个 chunk 单查 N+1）。非合法 UUID 的脏 doc_id 先过滤掉（对齐 _load_chunk_meta，
    避免单条坏值触发 PG invalid-uuid DataError 拖垮整条查询）。
    """
    from uuid import UUID

    from ingest.models import Document

    seen: set[str] = set()
    uuids: list[UUID] = []
    for d in doc_ids:
        if not d or d in seen:
            continue
        try:
            uuids.append(UUID(d))
        except ValueError:
            continue  # 脏 doc_id：跳过（不阻塞作答，落默认）。故意吞 ValueError——与
            # _PROGRAMMING_BUG_EXC 把 retrieve 段脏数据冒泡成 500 的语义不同：本函数是
            # 作答后 best-effort 补证据抽屉字段，缺了别拖垮已生成的答案。
        seen.add(d)
    if not uuids:
        return {}
    rows = session.execute(
        select(Document.doc_id, Document.classification, Document.acl_groups).where(
            Document.doc_id.in_(uuids)
        )
    ).all()
    return {str(did): (cls, groups) for did, cls, groups in rows}


def _chunks_for_answer(session, result):  # type: ignore[no-untyped-def]
    """从检索结果构造前端证据抽屉可渲染的 ChunkRefOut 列表（_chat_core 与 _stream_chat 共享）。

    order_hits 给编号顺序；RetrievedChunk 已带 chunk_type/score/text/parent_text；
    classification/acl_groups 用 doc_id 批量查 Document 补齐。session=None（单元测试注入
    FakeGenerator 路径，无 PG）时只填标识——保持 _chat_core infra-free 可测（审视 S3/S6）。
    """
    from gen.prompt import order_hits

    hits = order_hits(result.hits)
    if session is None:
        return [ChunkRefOut(chunk_id=h.chunk_id, doc_id=h.doc_id) for h in hits]
    doc_meta = _load_doc_meta(session, [h.doc_id for h in hits])
    return [
        ChunkRefOut(
            chunk_id=h.chunk_id,
            doc_id=h.doc_id,
            chunk_type=h.chunk_type,
            score=h.score,
            text=h.text,
            parent_text=h.parent_text,
            classification=doc_meta.get(h.doc_id, (0, []))[0],
            acl_groups=doc_meta.get(h.doc_id, (0, []))[1],
        )
        for h in hits
    ]


def _chat_core(result, query, generator, nli_judge, session=None) -> ChatResponse:  # type: ignore[no-untyped-def]
    """生成→校验→拒答核心逻辑（可注入组件，审视 S3/S6）。

    从 _run_chat 抽出，使端到端测试能注入 FakeGenerator/可控 generator 直接调真逻辑，
    而非重写一遍（消除 _simulate_chat 假绿）。生成失败（httpx 异常/GeneratorError）降级
    为拒答而非裸 500（§5.6 无来源不陈述哲学）。session 可选：线上 _run_chat 传真 PG 会话
    （补齐 chunk 密级/acl_groups 供前端证据抽屉），单元测试注入 FakeGenerator 时省略
    （_chunks_for_answer 落标识，保持 infra-free 可测，审视 S3/S6）。

    §6.3 ①②④⑤⑥ 注入纵深防御归 M5；Phase 2a 仅落第③项（prompt 标签隔离，S1 已修）
    + query 长度上限（M1，ChatRequest 约束）。
    """
    import httpx

    from gen.client import Generator, GeneratorError
    from gen.prompt import build_prompt
    from gen.refusal import GENERATION_UNAVAILABLE, OUTPUT_BLOCKED, refusal_message
    from gen.verify import verify_answer

    log = logging.getLogger(__name__)
    # 拒答：refused（rerank 低分或无命中）→ 分支文案 + 结构化子因（truncated_by_acl）
    if result.refused:
        return ChatResponse(
            answer=refusal_message(result),
            denied=True,
            denied_reason="refused",
            truncated_by_acl=result.truncated_by_acl,
        )

    # 编号→chunk 回溯（审视 M3：[n] 能映射回 chunk_id/doc_id），session 在线时补齐富字段
    chunks = _chunks_for_answer(session, result)

    try:
        messages = build_prompt(query, result.hits)
        gen: Generator = generator
        raw_answer = gen.generate(messages)
        verified = verify_answer(raw_answer, result.hits, nli_judge=nli_judge)
        # §6.3 项6 输出审查：泄漏系统提示 / 顺从注入 → 拦截（不返回可疑答案、不泄漏命中）
        from gen.injection import review_output

        rv = review_output(verified.answer, query)
        if rv.violation:
            log.warning("项6 输出审查拦截：category=%s matched=%r", rv.category, rv.matched)
            return ChatResponse(answer=OUTPUT_BLOCKED, denied=True, denied_reason="output_blocked")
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


def _retrieve_for_chat(req: ChatRequest, session):  # type: ignore[no-untyped-def]
    """共享检索逻辑（/chat 与 /chat/stream 复用，Phase 2c 抽出）。

    组装 cfg + load_user + retrieve()。不含异常处理（调用方按流式/非流式各自适配）。
    返回 RetrieveResult。调用方负责 session 生命周期（retrieve 完成后即可关闭——生成/校验
    不碰 PG）。
    """
    from authz.core import load_user
    from retrieval.core import RetrieveConfig, retrieve

    _components.ensure()
    cfg = RetrieveConfig(
        rrf_k=_components.cfg.rrf_k,
        candidate_size=_components.cfg.candidate_size,
        fuse_top=_components.cfg.fuse_top,
        top_k=req.top_k,
        rerank_min_score=_components.cfg.rerank_min_score,
        use_grep="auto",  # /chat 默认 auto（编号类查询经 grep 增强召回）
        hyde_mode="off",  # /chat 保守 off（always-on 热路径 LLM 成本，验证后再议，§5.35）
    )
    user = load_user(session, req.user_id)
    return retrieve(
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
        # getattr 兜底：测试用 _FakeComponents 替身可能无此属性（hyde_mode=off 时不触发）
        hyde_generator=getattr(_components, "hyde_generator", None),
    )


def _run_chat(req: ChatRequest, client_ip: str | None = None) -> ChatResponse:
    """端到端问答（Phase 2a 非流式）：检索 → _chat_core（生成/校验/拒答）。

    流程：load_user → retrieve() → _chat_core（refused? 拒答 : build_prompt → generate → verify）。
    """
    from authz.audit import answer_digest, log_audit
    from gen.refusal import RETRIEVAL_UNAVAILABLE
    from retrieval.metrics import note_audit, record_acl_filtered, record_denial

    log = logging.getLogger(__name__)
    _components.ensure()
    t0 = time.perf_counter()
    request_id = uuid4()  # M9：本请求唯一 id

    def _audit(resp: ChatResponse) -> ChatResponse:
        """审计 §6.4：query（正常答）/ denied（拒答）。答案只留 sha256 摘要（隐私 + 存储）。"""
        resp.request_id = str(request_id)  # 回响应供 /feedback 回链
        if resp.denied:
            record_denial(resp.denied_reason)  # M9：按原因计拒答（含 injection_blocked）
        note_audit(
            log_audit(
                _components.session_local,
                user_id=req.user_id,
                action="denied" if resp.denied else "query",
                query_text=req.query,
                answer_sha256=answer_digest(resp.answer),
                model="chat-main",
                latency_ms=int((time.perf_counter() - t0) * 1000),
                client_ip=client_ip,
                denied=resp.denied,
                request_id=request_id,
            )
        )
        return resp

    # §6.3 项1 输入检测：query 命中注入攻击形态 → 入口拦截（不进检索/生成），经 _audit 留痕
    from gen.injection import detect_injection
    from gen.refusal import INJECTION_BLOCKED

    inj = detect_injection(req.query)
    if inj.blocked:
        log.info("项1 拦截注入 query：rule=%s", inj.rule_id)
        return _audit(
            ChatResponse(answer=INJECTION_BLOCKED, denied=True, denied_reason="injection_blocked")
        )

    session = _components.session_local()
    try:
        try:
            result = _retrieve_for_chat(req, session)
        except _PROGRAMMING_BUG_EXC:
            # 审视 E1：编程 bug 冒泡（与 _chat_core H2 原则一致），不被吞成假拒答
            raise
        except Exception as e:  # noqa: BLE001 — 基础设施异常降级（审视 H1/E1）
            log.warning("检索失败，降级为拒答：%s", type(e).__name__)
            return _audit(
                ChatResponse(
                    answer=RETRIEVAL_UNAVAILABLE, denied=True, denied_reason="retrieval_unavailable"
                )
            )
        record_acl_filtered(result.n_acl_filtered)  # M9：越权剔除候选数
        return _audit(
            _chat_core(
                result, req.query, _components.generator, _components.nli_judge, session=session
            )
        )
    finally:
        session.close()


@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(req: ChatRequest, request: Request) -> ChatResponse:
    """端到端问答（Phase 2a 非流式）：检索 → 编号引用生成 → 引用后校验 → 拒答。

    同步管线在线程池跑。流式见 POST /chat/stream（Phase 2c）。
    """
    client_ip = request.client.host if request.client else None
    return await run_in_threadpool(_run_chat, req, client_ip)


# ── Phase 2c：SSE 流式 /chat/stream ──


def _sse(event: str, payload: dict | None = None) -> str:
    """格式化单个 SSE 事件（data: {json}\\n\\n）。

    event 类型：refused / token / done / error。payload 合并 event 字段。
    """
    body = {"event": event, **(payload or {})}
    return f"data: {json.dumps(body, ensure_ascii=False)}\n\n"


async def _stream_chat(req: ChatRequest) -> AsyncIterator[str]:
    """SSE 流式问答（Phase 2c）：refused → token → done/error 事件序列。

    流程：
    1. retrieve（线程池，同步）→ 拒答则 yield refused 事件并结束
    2. generate_stream（async）→ 逐 token yield，累积完整 answer
    3. done：verify_answer 整段校验 → yield done 事件（citations/chunks/n_degraded）
    4. 异常：检索基础设施失败 / 生成失败 → yield error 事件（不泄漏 chunks）

    reasoning_content 由 generate_stream 丢弃（用户决策），verify 留 done 后整段（复用
    verify_answer 签名，流式逐句增量会因 token 未完句误判）。
    """
    import httpx

    from authz.audit import answer_digest, log_audit
    from gen.client import GeneratorError
    from gen.injection import detect_injection, review_output
    from gen.prompt import build_prompt
    from gen.refusal import INJECTION_BLOCKED, refusal_message
    from gen.verify import verify_answer
    from retrieval.metrics import (
        FIRST_TOKEN_LATENCY,
        note_audit,
        record_acl_filtered,
        record_denial,
    )

    log = logging.getLogger(__name__)
    _components.ensure()
    _req_start = (
        time.perf_counter()
    )  # M9 首 token 延迟基线（端到端：检索 + 生成，对齐"首token<2s"）
    request_id = uuid4()  # M9：本请求唯一 id

    async def _audit_async(**kw) -> None:
        # M9 #2：stream 是 async gen，直接同步 log_audit 会阻塞事件循环、串行化并发 SSE 流
        # 并拖慢 done——审计写走线程池（对齐 _run_chat 的 run_in_threadpool 整链）。
        note_audit(await run_in_threadpool(lambda: log_audit(_components.session_local, **kw)))

    # §6.3 项1：流式入口注入检测（stream 不经 _run_chat，须独立守卫 + 补审计留痕）
    inj = detect_injection(req.query)
    if inj.blocked:
        log.info("项1 拦截注入 query（stream）：rule=%s", inj.rule_id)
        record_denial("injection_blocked")  # M9
        await _audit_async(
            user_id=req.user_id,
            action="denied",
            query_text=req.query,
            denied=True,
            request_id=request_id,
        )
        yield _sse(
            "refused",
            {
                "answer": INJECTION_BLOCKED,
                "denied_reason": "injection_blocked",
                "request_id": str(request_id),
            },
        )
        return
    session = _components.session_local()
    # retrieve 段（线程池同步）——retrieve 完成后 session 即可关闭（generate/verify 不碰 PG）
    try:
        result = await run_in_threadpool(_retrieve_for_chat, req, session)
    except _PROGRAMMING_BUG_EXC:
        session.close()
        raise
    except Exception as e:  # noqa: BLE001 — 基础设施异常降级为 error 事件
        log.warning("流式检索失败：%s", type(e).__name__)
        session.close()
        yield _sse("error", {"reason": "retrieval_unavailable"})
        return
    record_acl_filtered(result.n_acl_filtered)  # M9：越权剔除候选数
    # 拒答：检索无有效结果 → refused 事件（早发，不进入生成，不构造 chunks 不泄漏命中）
    if result.refused:
        session.close()
        record_denial("refused")  # M9
        # M9：流式拒答补审计（原 stream 只审注入，此处补齐 refused）
        await _audit_async(
            user_id=req.user_id,
            action="denied",
            query_text=req.query,
            latency_ms=int((time.perf_counter() - _req_start) * 1000),
            denied=True,
            request_id=request_id,
        )
        yield _sse(
            "refused",
            {
                "answer": refusal_message(result),
                "truncated_by_acl": result.truncated_by_acl,
                "request_id": str(request_id),
            },
        )
        return
    # 编号→chunk 回溯（与 done 事件一起发，供前端从 [n] 回溯到 chunk_id）。
    # 富字段（密级/acl_groups）需查 PG——必须在 session 关闭前构造（审视：doc-meta 批量查，
    # 一跳无 N+1）。
    chunks = _chunks_for_answer(session, result)
    session.close()

    messages = build_prompt(req.query, result.hits)
    collected: list[str] = []
    try:
        async for token in _components.generator.generate_stream(messages):
            if not collected:  # M9：首 token 到达，记端到端首 token 延迟
                FIRST_TOKEN_LATENCY.observe(time.perf_counter() - _req_start)
            collected.append(token)
            yield _sse("token", {"content": token})
    except (httpx.HTTPError, GeneratorError) as e:
        # 生成中途失败 → error 事件（对齐 _chat_core 降级，不泄漏 chunks）
        log.warning("流式生成失败：%s", type(e).__name__)
        yield _sse("error", {"reason": "generation_unavailable"})
        return

    # done：整段校验（verify_answer 接收完整 answer，复用现有逻辑）
    raw_answer = "".join(collected)
    # §6.3 项6 输出审查：token 已流出无法撤回（架构局限）——只能补发 error(blocked) 事件告警前端
    rv = review_output(raw_answer, req.query)
    if rv.violation:
        log.warning("项6 输出审查拦截（stream 后置）：category=%s", rv.category)
        record_denial("output_blocked")  # M9
        await _audit_async(
            user_id=req.user_id,
            action="denied",
            query_text=req.query,
            denied=True,
            request_id=request_id,
        )
        yield _sse("error", {"reason": "output_blocked", "category": rv.category})
        return
    verified = verify_answer(raw_answer, result.hits, nli_judge=_components.nli_judge)
    # M9：流式成功作答补审计（answer 只留 sha256 摘要）+ 回链 request_id
    await _audit_async(
        user_id=req.user_id,
        action="query",
        query_text=req.query,
        answer_sha256=answer_digest(raw_answer),
        model="chat-main",
        latency_ms=int((time.perf_counter() - _req_start) * 1000),
        denied=False,
        request_id=request_id,
    )
    yield _sse(
        "done",
        {
            "citations": [
                {
                    "sentence": c.sentence,
                    "refs": c.refs,
                    "passed": c.passed,
                    "reason": c.reason,
                    "overlap_score": c.overlap_score,
                }
                for c in verified.claims
            ],
            "chunks": [c.model_dump() for c in chunks],
            "n_degraded": verified.n_degraded,
            "request_id": str(request_id),
        },
    )


@app.post("/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    """SSE 流式问答（Phase 2c）。

    返回 text/event-stream：refused → token(0..N) → done/error 事件。
    只推正文 content（reasoning_content 丢弃）；引用后校验留 done 事件后整段做。
    """
    return StreamingResponse(_stream_chat(req), media_type="text/event-stream")


# ── M9 §10.2：反馈闭环 ──


class FeedbackRequest(BaseModel):
    """用户反馈（👍/👎 + 纠错 + 备注）。request_id 来自 /chat|/retrieve 响应，回链快照。

    身份沿用现状（body user_id，与其它端点一致；真登录待自服务层）。
    note/bad_reason 是自由文本但仅**存储**、不进任何 prompt/检索——无注入执行面（长度设上限防滥用）。
    """

    request_id: str = Field(..., max_length=64)
    user_id: str
    rating: int = Field(..., description="+1 👍 / -1 👎（非 0；其它值归一为符号）")
    bad_reason: str | None = Field(None, max_length=64)
    wrong_ref_n: int | None = Field(None, ge=1, le=50)  # 纠错：第几个 [n] 引用错
    note: str | None = Field(None, max_length=2000)


class FeedbackResponse(BaseModel):
    ok: bool
    feedback_id: int | None = None


def _run_feedback(req: FeedbackRequest) -> FeedbackResponse:
    """写一条 feedback 行（append-only）。request_id 回链 audit_log 快照（月度评审用）。

    脏 request_id（非 UUID）仍记反馈、只是无法回链快照（不因用户输入拒服务）。
    """
    from uuid import UUID

    from ingest.models import Feedback
    from retrieval.metrics import record_feedback

    _components.ensure()
    rating = 1 if req.rating > 0 else -1  # 归一为符号（拒绝 rating=5 之类脏值放大）
    try:
        rid = UUID(req.request_id) if req.request_id else None
    except ValueError:
        rid = None  # 脏 request_id：仍记反馈，无法回链快照（best-effort）
    session = _components.session_local()
    try:
        fb = Feedback(
            request_id=rid,
            user_id=req.user_id,
            rating=rating,
            bad_reason=req.bad_reason,
            wrong_ref_n=req.wrong_ref_n,
            note=req.note,
        )
        session.add(fb)
        session.commit()
        record_feedback(rating)
        return FeedbackResponse(ok=True, feedback_id=fb.id)
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


@app.post("/feedback", response_model=FeedbackResponse)
async def feedback_endpoint(req: FeedbackRequest) -> FeedbackResponse:
    """提交答案反馈（M9 §10.2）。写 feedback 表，经 request_id 回链 audit_log 全链路快照。

    同步 DB 写在线程池跑。差评(rating<0)带 bad_reason/wrong_ref_n 是月度评审补 golden 的输入。
    """
    return await run_in_threadpool(_run_feedback, req)

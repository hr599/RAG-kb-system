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

from fastapi import FastAPI, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from starlette.responses import StreamingResponse

app = FastAPI(
    title="kb-system retrieval",
    description="企业海量文档智能知识管理系统 —— 检索服务",
    version="0.1.0",
)

# CORS：解锁浏览器前端跨源调用（前端 dev server 与后端不同源）。
# 开发期默认放开全部来源（RETRIEVAL_CORS_ORIGINS 逗号分隔可收紧，如 http://localhost:5173）。
# 生产应收紧为具体前端域名；当前身份走 body 的 user_id、无 Cookie，故不开 allow_credentials。
_cors_origins = [
    o.strip()
    for o in os.environ.get("RETRIEVAL_CORS_ORIGINS", "*").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_cors_origins,
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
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

    _components.ensure()
    t0 = time.perf_counter()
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
        # 审计（§6.4）：query（正常）/ denied（拒答或越权全剔致 refused）。独立 session 写，
        # best-effort（写失败不反噬本请求）。用 _components.session_local（业务 session 只读、无 commit）。
        log_audit(
            _components.session_local,
            user_id=req.user_id,
            action="denied" if result.refused else "query",
            query_text=req.query,
            retrieved_chunk_ids=[h.chunk_id for h in result.hits],
            latency_ms=int((time.perf_counter() - t0) * 1000),
            client_ip=client_ip,
            denied=result.refused,
        )
        return RetrieveResponse(
            hits=[RetrievedChunkOut(**vars(h)) for h in result.hits],
            truncated_by_acl=result.truncated_by_acl,
            truncated_by_fuse_top=result.truncated_by_fuse_top,
            refused=result.refused,
            n_candidates=result.n_candidates,
            n_acl_filtered=result.n_acl_filtered,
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
    from gen.refusal import GENERATION_UNAVAILABLE, OUTPUT_BLOCKED, refusal_message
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
        # §6.3 项6 输出审查：泄漏系统提示 / 顺从注入 → 拦截（不返回可疑答案、不泄漏命中）
        from gen.injection import review_output

        rv = review_output(verified.answer, query)
        if rv.violation:
            log.warning("项6 输出审查拦截：category=%s matched=%r", rv.category, rv.matched)
            return ChatResponse(
                answer=OUTPUT_BLOCKED, denied=True, denied_reason="output_blocked"
            )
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

    log = logging.getLogger(__name__)
    _components.ensure()
    t0 = time.perf_counter()

    def _audit(resp: ChatResponse) -> ChatResponse:
        """审计 §6.4：query（正常答）/ denied（拒答）。答案只留 sha256 摘要（隐私 + 存储）。"""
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
        return _audit(_chat_core(result, req.query, _components.generator, _components.nli_judge))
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

    from gen.client import GeneratorError
    from gen.injection import detect_injection, review_output
    from gen.prompt import build_prompt, order_hits
    from gen.refusal import INJECTION_BLOCKED, refusal_message
    from gen.verify import verify_answer

    log = logging.getLogger(__name__)
    _components.ensure()
    # §6.3 项1：流式入口注入检测（stream 不经 _run_chat，须独立守卫 + 补审计留痕）
    inj = detect_injection(req.query)
    if inj.blocked:
        from authz.audit import log_audit

        log.info("项1 拦截注入 query（stream）：rule=%s", inj.rule_id)
        log_audit(
            _components.session_local,
            user_id=req.user_id,
            action="denied",
            query_text=req.query,
            denied=True,
        )
        yield _sse("refused", {"answer": INJECTION_BLOCKED, "denied_reason": "injection_blocked"})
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
    session.close()

    # 拒答：检索无有效结果 → refused 事件（早发，不进入生成）
    if result.refused:
        yield _sse("refused", {"answer": refusal_message(result)})
        return

    # 编号→chunk 回溯（与 done 事件一起发，供前端从 [n] 回溯到 chunk_id）
    chunks = [ChunkRefOut(chunk_id=h.chunk_id, doc_id=h.doc_id) for h in order_hits(result.hits)]

    messages = build_prompt(req.query, result.hits)
    collected: list[str] = []
    try:
        async for token in _components.generator.generate_stream(messages):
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
        yield _sse("error", {"reason": "output_blocked", "category": rv.category})
        return
    verified = verify_answer(raw_answer, result.hits, nli_judge=_components.nli_judge)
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
        },
    )


@app.post("/chat/stream")
async def chat_stream_endpoint(req: ChatRequest):
    """SSE 流式问答（Phase 2c）。

    返回 text/event-stream：refused → token(0..N) → done/error 事件。
    只推正文 content（reasoning_content 丢弃）；引用后校验留 done 事件后整段做。
    """
    return StreamingResponse(_stream_chat(req), media_type="text/event-stream")

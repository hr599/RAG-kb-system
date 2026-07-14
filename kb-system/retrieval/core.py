"""检索核心 retrieve()（设计 §5.2 / v2 §5.1）。

管线（M4 Phase 1，单层跨引擎 RRF）：
    coarse_scope → embed(query).dense
    → ES BM25（scope + acl_groups 第 2 层）∥ Milvus dense（scope 第 1 层）
    → 跨引擎 RRF 融合
    → 第 3 层 authz.check 兜底过滤（闭 B2：Milvus 命中无 acl_groups，靠 PG 权威复核）
    → rerank（child 文本）→ top_k
    → attach_parents（回填 parent 上下文供生成层编号引用）

与 spec 偏离（progress §5.11 / retrieval README）：Milvus 纯 dense（sparse 服务未就位）；
coarse_scope 无 dept；B2 由第 3 层兜底。生成/grep/HyDE/rewrite 留后续阶段。

本轮顺序调用两引擎（够测正确性）；asyncio 并行属 p95 perf 跟进。
"""

from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import TYPE_CHECKING
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from authz.core import AclChecker, User, coarse_scope
from index.embedder import Embedder
from index.es_store import FullTextStore
from index.milvus_store import VectorStore
from ingest.models import Chunk
from parse.storage import ParsedStorage
from retrieval.fusion import rrf_fuse
from retrieval.rerank import Reranker
from retrieval.types import Hit, RetrievedChunk

if TYPE_CHECKING:
    from retrieval.hyde import HydeGenerator

logger = logging.getLogger(__name__)


@dataclass
class RetrieveConfig:
    rrf_k: int = 60
    candidate_size: int = 100  # 每引擎召回上限
    fuse_top: int = 50  # 融合 + ACL 后进 rerank 的上限
    top_k: int = 8  # rerank 输出
    rerank_min_score: float = 0.3  # 低于此判拒答（仅置标志，文案在生成阶段）
    use_grep: str = "off"  # Phase 2b：grep 确定性路由（auto/off/on，见 grep_router）
    # HyDE 模式（M4 Phase 3，§5.35）：
    #   off      — 不用 HyDE（默认）
    #   fallback — Phase 2f 行为：首轮 refused 才二次检索（用假设向量重跑 dense）
    #   always   — 首轮就把 hypo-dense 作为额外检索臂融入首轮 RRF（闭语义鸿沟，§5.34 诊断）
    hyde_mode: str = "off"

    @classmethod
    def from_settings(cls, settings) -> RetrieveConfig:  # type: ignore[no-untyped-def]
        # 审视 I3：from_settings 不读 use_grep——grep 策略由调用方决定（端点层透传 req.use_grep，
        # eval 层按 golden 类型设 auto）。配置层保守默认 off，避免无心开启多一路 ES 查询。
        # hyde_mode 不同：always-on 是全局检索质量开关（生产 toggle，env RETRIEVAL_HYDE_MODE），
        # 故 from_settings 读它；端点/eval 仍可 per-request 覆盖。
        return cls(
            rrf_k=getattr(settings, "retrieval_rrf_k", 60),
            candidate_size=getattr(settings, "retrieval_candidate_size", 100),
            fuse_top=getattr(settings, "retrieval_fuse_top", 50),
            top_k=getattr(settings, "retrieval_top_k", 8),
            rerank_min_score=getattr(settings, "retrieval_rerank_min_score", 0.3),
            hyde_mode=getattr(settings, "retrieval_hyde_mode", "off"),
        )


@dataclass
class RetrieveResult:
    hits: list[RetrievedChunk] = field(default_factory=list)
    truncated_by_acl: bool = False  # 有越权剔除且授权项未填满 fuse_top（结果质量受影响）
    truncated_by_fuse_top: bool = False  # 因达 fuse_top 上限而 break（正常截断，非越权）
    refused: bool = False  # rerank top-1 低于阈值 / 无命中
    n_candidates: int = 0  # 融合后（ACL 前）候选数
    n_acl_filtered: int = 0  # 第 3 层剔除的越权候选数（观测/调试用）
    # 分阶段耗时（秒，perf_counter 差）。供 load_test/调试定位单请求瓶颈（§5.20）。
    # 关键键：embed / bm25 / grep / dense / acl / rerank / attach。refused 早返回时缺尾部键。
    timings: dict[str, float] = field(default_factory=dict)


def _load_chunk_meta(session: Session, chunk_ids: list[str]) -> dict[str, tuple[UUID, int]]:
    """chunk_id → (doc_id, seq)。搜索只回 chunk_id/doc_id，seq 需查 PG 以定位 jsonl 文本。"""
    if not chunk_ids:
        return {}
    uuids = [UUID(c) for c in chunk_ids]
    rows = session.execute(
        select(Chunk.chunk_id, Chunk.doc_id, Chunk.seq).where(Chunk.chunk_id.in_(uuids))
    ).all()
    return {str(cid): (did, seq) for cid, did, seq in rows}


def _texts_for(storage: ParsedStorage, doc_ids: set[UUID]) -> dict[UUID, dict[int, dict]]:
    """按 doc 读 chunks.jsonl → {doc_id: {seq: record}}（record 含 text/parent_seq/type）。"""
    out: dict[UUID, dict[int, dict]] = {}
    for did in doc_ids:
        out[did] = {r["seq"]: r for r in storage.read_chunks(did)}
    return out


def retrieve(
    *,
    session: Session,
    storage: ParsedStorage,
    embedder: Embedder,
    vector_store: VectorStore,
    fulltext_store: FullTextStore,
    reranker: Reranker,
    checker: AclChecker,
    user: User,
    query: str,
    cfg: RetrieveConfig | None = None,
    hyde_generator: HydeGenerator | None = None,
) -> RetrieveResult:
    """混合检索：两引擎召回 → RRF → 三层 ACL → rerank → 回填 parent。

    HyDE（cfg.hyde_mode + hyde_generator）：
    - "fallback"（Phase 2f）：首轮 refused（rerank 低分/无命中）时，用 LLM 生成假设文档 →
      embed → 用假设向量重跑 dense 路二次检索（bm25/grep 复用首轮）。
    - "always"（Phase 3，§5.34/§5.35）：首轮就并行生成 hypo-dense，作为额外检索臂
      `rankings["hyde_dense"]` 融入首轮 RRF（补 dense 侧语义召回，闭语义鸿沟）。原 query 的
      dense/bm25 保留不动，限制易查询回归。rerank 仍用真 query。
    两模式的 hypo 命中都走 _tail 内三层 ACL + B2 兜底（hyde 只换 query 向量，ACL 路径不变，红线2）。
    hyde 臂失败/空文档降级：丢弃该臂、不破坏主查询（对齐 §5.6 无来源不陈述的降级哲学）。
    """
    cfg = cfg or RetrieveConfig()
    scope = coarse_scope(user)

    # Phase 2d：三路检索并行（embed/bm25/grep 独立，dense 依赖 embed 输出 q_dense）。
    # 设计 §5.7 本要求并行，原顺序调用是技术债（progress §5.12）。用 ThreadPoolExecutor
    # 把同步 IO 调用并发：关键路径从 t_embed+t_bm25+t_dense+t_grep 压缩到
    # max(t_embed+t_dense, t_bm25, t_grep)。retrieve 签名不变（仍同步返回 RetrieveResult）。
    # 并行波次内零 session 共享（embed/bm25/grep/dense 打 TEI/ES/Milvus，不碰 PG）；
    # session 仅在 RRF 后的串行尾部用（checker.check / _load_chunk_meta），线程安全。
    # ThreadPoolExecutor 模块级 import（便于测试 monkeypatch 验并行路径，审视 I2）。

    # 先算 grep 路由（纯函数，微秒级，无 IO）——决定要不要加第三路
    grep_phrase: str | None = None
    if cfg.use_grep == "auto" or cfg.use_grep == "on":
        from retrieval.grep_router import extract_phrase, should_grep

        if cfg.use_grep == "on" or should_grep(query):
            grep_phrase = extract_phrase(query) if cfg.use_grep == "auto" else query
            if not grep_phrase:
                grep_phrase = None

    def _bm25() -> list[Hit]:
        raw = fulltext_store.search_bm25(
            query,
            tenant_id=scope.tenant_id,
            max_classification=scope.max_classification,
            acl_groups=user.groups,
            size=cfg.candidate_size,
        )
        return [Hit(c, d, s) for c, d, s in raw]

    def _grep() -> list[Hit]:
        assert grep_phrase is not None
        raw = fulltext_store.search_phrase(
            grep_phrase,
            tenant_id=scope.tenant_id,
            max_classification=scope.max_classification,
            acl_groups=user.groups,
            size=cfg.candidate_size,
        )
        return [Hit(c, d, s) for c, d, s in raw]

    def _dense(dense_vec: list[float]) -> list[Hit]:
        raw = vector_store.search_dense(
            dense_vec,
            tenant_id=scope.tenant_id,
            max_classification=scope.max_classification,
            limit=cfg.candidate_size,
        )
        return [Hit(c, d, s) for c, d, s in raw]

    # Phase 3 always-on HyDE 臂：整条 hypo 链（gen→空文档 guard→embed→dense）包成单个 pool
    # 任务，返回 (hits, 自己的 timings 子dict)——避免跨线程写共享 timings。只依赖 query，故与
    # embed/bm25/grep 同波起跑，让 LLM 长延迟与其余臂重叠。仅在 always 模式且有 generator 时启用。
    hyde_on = cfg.hyde_mode == "always" and hyde_generator is not None

    def _hyde_arm() -> tuple[list[Hit], dict[str, float]]:
        assert hyde_generator is not None  # hyde_on 已守卫
        t: dict[str, float] = {}
        t0 = time.perf_counter()
        hypo = hyde_generator.generate_hypothetical(query)
        t["hyde_gen"] = time.perf_counter() - t0
        if not hypo.strip():
            # 空假设文档（LLM 推理耗尽/异常）→ 不 embed、丢弃该臂（沿用其余臂）
            return [], t
        t0 = time.perf_counter()
        vec = embedder.embed([hypo])[0].dense
        t["hyde_embed"] = time.perf_counter() - t0
        t0 = time.perf_counter()
        hits = _dense(vec)  # 复用 _dense 闭包（打 Milvus 只读，不碰 PG/session）
        t["hyde_dense"] = time.perf_counter() - t0
        return hits, t

    rankings: dict[str, list[Hit]] = {}
    timings: dict[str, float] = {}
    # max_workers=5：grep+hyde 开启后 dense 是第 5 个并发任务，5 worker 保证长跑 hyde 不阻塞尾部重叠
    with ThreadPoolExecutor(max_workers=5) as pool:
        # Wave 1：embed / bm25 / grep / hyde 并行（互无数据依赖）
        t0_embed = time.perf_counter()
        fut_embed = pool.submit(embedder.embed, [query])
        t0_bm25 = time.perf_counter()
        fut_bm25 = pool.submit(_bm25)
        t0_grep = time.perf_counter()
        fut_grep = pool.submit(_grep) if grep_phrase else None
        fut_hyde = pool.submit(_hyde_arm) if hyde_on else None

        # embed 完成后立即提交 dense（不等 bm25/grep，让 dense 与它们尾部重叠）
        q_dense = fut_embed.result()[0].dense
        timings["embed"] = time.perf_counter() - t0_embed
        t0_dense = time.perf_counter()
        fut_dense = pool.submit(_dense, q_dense)

        # 收齐（result() 在异常时抛出，保持 fail-fast；顺序不影响结果，只填 dict）
        rankings["bm25"] = fut_bm25.result()
        timings["bm25"] = time.perf_counter() - t0_bm25
        rankings["dense"] = fut_dense.result()
        timings["dense"] = time.perf_counter() - t0_dense
        if fut_grep is not None:
            rankings["grep"] = fut_grep.result()
            timings["grep"] = time.perf_counter() - t0_grep
        if fut_hyde is not None:
            # HyDE 是增强臂：失败降级（丢弃该臂）而非 fail-fast，绝不因它把正常查询打成 500
            try:
                hyde_hits, hyde_t = fut_hyde.result()
                timings.update(hyde_t)
                if hyde_hits:  # 空（生成失败/空文档）→ 静默丢弃该臂
                    rankings["hyde_dense"] = hyde_hits
            except Exception:  # noqa: BLE001 — always-on HyDE 臂失败降级，主查询继续
                logger.warning("always-on HyDE 臂失败，丢弃该臂沿用其余检索", exc_info=True)

    fused = rrf_fuse(rankings, k=cfg.rrf_k)

    # RRF → ACL → rerank → attach → 返回 的尾部逻辑（抽成闭包供 HyDE 二次检索复用）。
    # Phase 2f：bm25/grep 用原 query（首轮算好），只有 dense 路在 HyDE 二次时换假设向量。
    # timings_prefix（审视 I1）：首轮用空前缀（键 acl/rerank），二次用 pass2_ 避免覆盖首轮值。
    def _tail(fused_list: list, *, timings_prefix: str = "") -> RetrieveResult:  # type: ignore[no-untyped-def]
        # 第 3 层兜底（闭 B2）：先过滤后截断，避免越权命中把授权项挤出 fuse_top。
        # 区分两种截断（审视 A1）：① ACL 真剔除越权候选（truncated_by_acl）② 达 fuse_top 上限
        # 正常 break（truncated_by_fuse_top）。原逻辑用 `authorized < fused` 判 ACL，会因正常
        # 截断误报 truncated_by_acl=True，使 B2 越权隔离的"证据"不可靠。
        t0_acl = time.perf_counter()
        authorized = []
        n_acl_filtered = 0
        hit_fuse_top = False
        for f in fused_list:
            if checker.check(session, user, f.doc_id):
                authorized.append(f)
                if len(authorized) >= cfg.fuse_top:
                    hit_fuse_top = True
                    break
            else:
                n_acl_filtered += 1
        timings[f"{timings_prefix}acl"] = time.perf_counter() - t0_acl
        truncated_by_acl = n_acl_filtered > 0 and len(authorized) < cfg.fuse_top
        truncated_by_fuse_top = hit_fuse_top

        if not authorized:
            # 融合有候选但全被 ACL 剔除（越权隔离）：n_candidates 如实报融合数
            return RetrieveResult(
                truncated_by_acl=truncated_by_acl,
                truncated_by_fuse_top=truncated_by_fuse_top,
                refused=True,
                n_candidates=len(fused_list),
                n_acl_filtered=n_acl_filtered,
                timings=timings,
            )

        # 取 child 文本供 rerank（spec：rerank 用细粒度 child，回填在 rerank 之后）
        meta = _load_chunk_meta(session, [f.chunk_id for f in authorized])
        doc_ids = {meta[f.chunk_id][0] for f in authorized if f.chunk_id in meta}
        docmap = _texts_for(storage, doc_ids)

        cand: list[tuple[str, UUID, int, str]] = []  # (chunk_id, doc_id, seq, text)
        for f in authorized:
            if f.chunk_id not in meta:
                continue
            did, seq = meta[f.chunk_id]
            rec = docmap.get(did, {}).get(seq)
            text = rec.get("text", "") if rec else ""
            cand.append((f.chunk_id, did, seq, text))

        t0_rerank = time.perf_counter()
        ranked = reranker.rerank(query, [c[3] for c in cand])[: cfg.top_k]
        timings[f"{timings_prefix}rerank"] = time.perf_counter() - t0_rerank

        hits: list[RetrievedChunk] = []
        for idx, score in ranked:
            cid, did, seq, text = cand[idx]
            rec = docmap.get(did, {}).get(seq, {})
            parent_seq = rec.get("parent_seq")
            parent_text = ""
            if parent_seq is not None:
                prec = docmap.get(did, {}).get(parent_seq)
                parent_text = prec.get("text", "") if prec else ""
            hits.append(
                RetrievedChunk(
                    chunk_id=cid,
                    doc_id=str(did),
                    score=float(score),
                    chunk_type=rec.get("type", "text"),
                    text=text,
                    parent_text=parent_text,
                )
            )

        refused = not hits or hits[0].score < cfg.rerank_min_score
        return RetrieveResult(
            hits=hits,
            truncated_by_acl=truncated_by_acl,
            truncated_by_fuse_top=truncated_by_fuse_top,
            refused=refused,
            n_candidates=len(fused_list),
            n_acl_filtered=n_acl_filtered,
            timings=timings,
        )

    result = _tail(fused)

    # Phase 2f HyDE 二次检索（fallback 模式）：首轮 refused + hyde_mode=="fallback" + hyde_generator
    # → 用假设向量重跑 dense。bm25/grep 复用首轮结果（假设文档对词法检索无意义），仅替换 dense 路重跑 RRF。
    # 三层 ACL 在 _tail 内走全（checker.check 第 3 层），越权用户二次检索仍 0 泄漏（红线2）。
    # always 模式不进此块（hyde 臂已在首轮 RRF 融合，无第二趟）。
    #
    # 失败降级（审视 B1/B2）：HyDE 是"锦上添花"的增强——LLM 调用失败（GeneratorError/
    # httpx 网络异常）或假设文档为空（LLM 返回空白）时，不应把本来能正常拒答的请求
    # 变成 500。对齐生成路径的降级哲学（§5.6 无来源不陈述）：吞异常，沿用首轮 refused。
    if result.refused and cfg.hyde_mode == "fallback" and hyde_generator is not None:
        try:
            t0_hyde_gen = time.perf_counter()
            hypo_doc = hyde_generator.generate_hypothetical(query)
            timings["hyde_gen"] = time.perf_counter() - t0_hyde_gen

            # 空假设文档守卫（审视 B2）：LLM 可能返回空白（推理耗尽/异常），
            # embed 空白向量无意义且会引入噪声——跳过二次检索，沿用首轮 refused。
            if not hypo_doc.strip():
                logger.warning("HyDE 生成空假设文档，跳过二次检索（query=%r）", query[:80])
                return result

            t0_hyde_embed = time.perf_counter()
            hypo_vec = embedder.embed([hypo_doc])[0].dense
            timings["hyde_embed"] = time.perf_counter() - t0_hyde_embed

            # 重跑 dense 路（用假设向量），bm25/grep 复用首轮
            t0_hyde_dense = time.perf_counter()
            rankings["dense"] = _dense(hypo_vec)
            timings["hyde_dense"] = time.perf_counter() - t0_hyde_dense

            fused2 = rrf_fuse(rankings, k=cfg.rrf_k)
            # 二次 _tail 用 pass2_ 前缀键，避免覆盖首轮 timings（审视 I1：perf 观测口径）
            result = _tail(fused2, timings_prefix="pass2_")
        except Exception:  # noqa: BLE001 — HyDE 失败降级为首轮 refused（审视 B1）
            logger.warning("HyDE 二次检索失败，沿用首轮 refused 结果", exc_info=True)

    return result


__all__ = ["RetrieveConfig", "RetrieveResult", "retrieve"]

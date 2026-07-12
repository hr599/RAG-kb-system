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
from dataclasses import dataclass, field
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

logger = logging.getLogger(__name__)


@dataclass
class RetrieveConfig:
    rrf_k: int = 60
    candidate_size: int = 100  # 每引擎召回上限
    fuse_top: int = 50  # 融合 + ACL 后进 rerank 的上限
    top_k: int = 8  # rerank 输出
    rerank_min_score: float = 0.3  # 低于此判拒答（仅置标志，文案在生成阶段）
    use_grep: str = "off"  # Phase 2b：grep 确定性路由（auto/off/on，见 grep_router）

    @classmethod
    def from_settings(cls, settings) -> RetrieveConfig:  # type: ignore[no-untyped-def]
        # 审视 I3：from_settings 不读 use_grep——grep 策略由调用方决定（端点层透传 req.use_grep，
        # eval 层按 golden 类型设 auto）。配置层保守默认 off，避免无心开启多一路 ES 查询。
        return cls(
            rrf_k=getattr(settings, "retrieval_rrf_k", 60),
            candidate_size=getattr(settings, "retrieval_candidate_size", 100),
            fuse_top=getattr(settings, "retrieval_fuse_top", 50),
            top_k=getattr(settings, "retrieval_top_k", 8),
            rerank_min_score=getattr(settings, "retrieval_rerank_min_score", 0.3),
        )


@dataclass
class RetrieveResult:
    hits: list[RetrievedChunk] = field(default_factory=list)
    truncated_by_acl: bool = False  # 有越权剔除且授权项未填满 fuse_top（结果质量受影响）
    truncated_by_fuse_top: bool = False  # 因达 fuse_top 上限而 break（正常截断，非越权）
    refused: bool = False  # rerank top-1 低于阈值 / 无命中
    n_candidates: int = 0  # 融合后（ACL 前）候选数
    n_acl_filtered: int = 0  # 第 3 层剔除的越权候选数（观测/调试用）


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
) -> RetrieveResult:
    """混合检索：两引擎召回 → RRF → 三层 ACL → rerank → 回填 parent。"""
    cfg = cfg or RetrieveConfig()
    scope = coarse_scope(user)

    q_dense = embedder.embed([query])[0].dense

    # 第 1 层（tenant/classification）：两引擎都带；第 2 层（acl_groups）：仅 ES 快路径。
    es_raw = fulltext_store.search_bm25(
        query,
        tenant_id=scope.tenant_id,
        max_classification=scope.max_classification,
        acl_groups=user.groups,
        size=cfg.candidate_size,
    )
    vec_raw = vector_store.search_dense(
        q_dense,
        tenant_id=scope.tenant_id,
        max_classification=scope.max_classification,
        limit=cfg.candidate_size,
    )
    es_hits = [Hit(c, d, s) for c, d, s in es_raw]
    vec_hits = [Hit(c, d, s) for c, d, s in vec_raw]

    # Phase 2b：grep 确定性路由（第三路召回，设计 §5.3 触发策略①）
    # use_grep=auto 时，grep_router 识别编号/引号串/代码标识符 → search_phrase 精确匹配。
    # grep_hits 与 bm25/dense 并列进 RRF 融合（fusion.py 已支持任意引擎数）。
    # ACL 天然继承：search_phrase 复用同款 filter（tenant/classification/acl_groups 第 2 层），
    # 融合后统一过第 3 层 authz.check 兜底（grep 不绕过三层 ACL）。
    rankings: dict[str, list[Hit]] = {"bm25": es_hits, "dense": vec_hits}
    if cfg.use_grep == "auto" or cfg.use_grep == "on":
        from retrieval.grep_router import extract_phrase, should_grep

        if cfg.use_grep == "on" or should_grep(query):
            phrase = extract_phrase(query) if cfg.use_grep == "auto" else query
            if phrase:
                grep_raw = fulltext_store.search_phrase(
                    phrase,
                    tenant_id=scope.tenant_id,
                    max_classification=scope.max_classification,
                    acl_groups=user.groups,
                    size=cfg.candidate_size,
                )
                rankings["grep"] = [Hit(c, d, s) for c, d, s in grep_raw]

    fused = rrf_fuse(rankings, k=cfg.rrf_k)

    # 第 3 层兜底（闭 B2）：先过滤后截断，避免越权命中把授权项挤出 fuse_top。
    # 区分两种截断（审视 A1）：① ACL 真剔除越权候选（truncated_by_acl）② 达 fuse_top 上限
    # 正常 break（truncated_by_fuse_top）。原逻辑用 `authorized < fused` 判 ACL，会因正常
    # 截断误报 truncated_by_acl=True，使 B2 越权隔离的"证据"不可靠。
    authorized = []
    n_acl_filtered = 0
    hit_fuse_top = False
    for f in fused:
        if checker.check(session, user, f.doc_id):
            authorized.append(f)
            if len(authorized) >= cfg.fuse_top:
                hit_fuse_top = True
                break
        else:
            n_acl_filtered += 1
    truncated_by_acl = n_acl_filtered > 0 and len(authorized) < cfg.fuse_top
    truncated_by_fuse_top = hit_fuse_top

    if not authorized:
        # 融合有候选但全被 ACL 剔除（越权隔离）：n_candidates 如实报融合数
        return RetrieveResult(
            truncated_by_acl=truncated_by_acl,
            truncated_by_fuse_top=truncated_by_fuse_top,
            refused=True,
            n_candidates=len(fused),
            n_acl_filtered=n_acl_filtered,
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

    ranked = reranker.rerank(query, [c[3] for c in cand])[: cfg.top_k]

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
        n_candidates=len(fused),
        n_acl_filtered=n_acl_filtered,
    )


__all__ = ["RetrieveConfig", "RetrieveResult", "retrieve"]

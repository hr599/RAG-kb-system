"""索引核心（设计 §5.1 / v2 §4）。

index_one() = 单文档索引的原子单元（镜像 chunk_one / parse_one）：
    1. 查 Document（非 chunked 跳过；indexed 幂等跳过；非 is_current 跳过）
    2. 拉可索引 chunk：NOT is_parent AND NOT is_duplicate AND chunk_type != 'figure'
       （progress §7.5 H2/H4 口径；parent 只回填、figure 噪声、dup 冗余，均不进索引）
    3. 从 chunks.jsonl 取文本 → embedder 批量 embed（dense+sparse）
    4. 幂等重建：先 delete_by_doc 清 Milvus/ES 旧行，再双写
    5. 标 chunk.indexed_at + doc.status → indexed

调用方负责 commit（对齐 ingest_one / chunk_one 风格）。

双写顺序：先外部索引（Milvus/ES）后 PG 状态——PG 是事务原子点，若其 commit 失败，
下轮重跑会 delete+rewrite（幂等），不会留下"PG 说 indexed 但索引里没有"的假一致。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from index.embedder import Embedder
from index.es_store import EsChunk, FullTextStore
from index.milvus_store import VectorRow, VectorStore
from ingest.models import Chunk, Document
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)

# 不进索引的 chunk 类型（figure 文本近乎同文，embed 成噪声簇，progress §7.5 H4）
_NON_INDEXABLE_TYPES = ("figure",)


@dataclass
class IndexResult:
    doc_id: UUID
    indexed: bool = False
    skipped: bool = False
    reason: str | None = None  # not_chunked / already / not_current / empty / missing
    n_indexed: int = 0  # 实际写入索引的 chunk 数


def _indexable_chunks(session: Session, doc_id: UUID) -> list[Chunk]:
    """可索引 chunk（H2/H4 口径）：非 parent、非 dup、非 figure。按 seq 升序。"""
    stmt = (
        select(Chunk)
        .where(
            Chunk.doc_id == doc_id,
            Chunk.is_parent == False,  # noqa: E712
            Chunk.is_duplicate == False,  # noqa: E712
            Chunk.chunk_type.notin_(_NON_INDEXABLE_TYPES),
        )
        .order_by(Chunk.seq)
    )
    return list(session.scalars(stmt))


def index_one(
    *,
    session: Session,
    storage: ParsedStorage,
    embedder: Embedder,
    vector_store: VectorStore,
    fulltext_store: FullTextStore,
    doc_id: UUID,
    allow_not_current: bool = False,
) -> IndexResult:
    """索引单个已切分文档（dense+sparse 向量 + 全文双文写）。

    is_current 门禁（not_current → skip）默认生效：老版本不索引（对账基数只含 is_current）。
    版本治理"先索引后切"（草图 §6.5.5）场景传 allow_not_current=True 绕过此门禁——
    新版以 is_current=False 入库、先跑完管线 index 成功，再 finalize_version_switch 切指针。
    此时 index_one 把候选版本的向量建好，切指针后即可被检索，消除"当前版无内容"窗口。
    """
    result = IndexResult(doc_id=doc_id)

    doc = session.get(Document, doc_id)
    if doc is None:
        result.skipped, result.reason = True, "missing"
        return result
    if not doc.is_current and not allow_not_current:
        # 老版本不索引（对账基数只含 is_current，progress §6 M3 / §7.5 R4）
        result.skipped, result.reason = True, "not_current"
        return result
    if doc.status == "indexed":
        result.skipped, result.reason = True, "already"
        return result
    if doc.status != "chunked":
        result.skipped, result.reason = True, "not_chunked"
        return result

    chunks = _indexable_chunks(session, doc_id)
    text_map = {r["seq"]: r.get("text", "") for r in storage.read_chunks(doc_id)}

    rows: list[Chunk] = []
    texts: list[str] = []
    for c in chunks:
        t = text_map.get(c.seq, "")
        if not t.strip():
            continue
        rows.append(c)
        texts.append(t)

    # 幂等重建：先清本 doc 旧索引行（重索引 / 部分失败重跑安全）
    vector_store.delete_by_doc(str(doc_id))
    fulltext_store.delete_by_doc(str(doc_id))

    if not rows:
        # 无可索引内容（全 figure/dup/空）：状态仍推进，避免卡在 chunked
        doc.status = "indexed"
        result.indexed, result.reason, result.n_indexed = True, "empty", 0
        return result

    embeddings = embedder.embed(texts)
    if len(embeddings) != len(rows):
        raise RuntimeError(f"embed 数 {len(embeddings)} != chunk 数 {len(rows)}")

    acl_groups = list(doc.acl_groups or [])
    vrows = [
        VectorRow(
            chunk_id=str(c.chunk_id),
            dense=emb.dense,
            sparse=emb.sparse,
            doc_id=str(doc_id),
            tenant_id=doc.tenant_id,
            classification=doc.classification,
        )
        for c, emb in zip(rows, embeddings, strict=True)
    ]
    esdocs = [
        EsChunk(
            chunk_id=str(c.chunk_id),
            doc_id=str(doc_id),
            text=t,
            source=doc.source,
            chunk_type=c.chunk_type,
            classification=doc.classification,
            tenant_id=doc.tenant_id,
            acl_groups=acl_groups,
        )
        for c, t in zip(rows, texts, strict=True)
    ]

    vector_store.upsert(vrows)
    fulltext_store.bulk_index(esdocs)

    now = datetime.now(UTC)
    for c in rows:
        c.indexed_at = now
    doc.status = "indexed"

    result.indexed = True
    result.n_indexed = len(rows)
    logger.info("index_one: doc_id=%s 索引完成 n_indexed=%d", doc_id, result.n_indexed)
    return result


def get_chunked_doc_ids(
    session: Session, source: str | None = None, limit: int | None = None
) -> list[UUID]:
    """查待索引文档（status=chunked AND is_current）。镜像 get_parsed_doc_ids。"""
    stmt = select(Document.doc_id).where(
        Document.status == "chunked",
        Document.is_current == True,  # noqa: E712
    )
    if source:
        stmt = stmt.where(Document.source == source)
    if limit:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def get_indexed_doc_ids(
    session: Session, source: str | None = None, limit: int | None = None
) -> list[UUID]:
    """查已索引文档（status=indexed AND is_current），供 ACL 刷新用。"""
    stmt = select(Document.doc_id).where(
        Document.status == "indexed",
        Document.is_current == True,  # noqa: E712
    )
    if source:
        stmt = stmt.where(Document.source == source)
    if limit:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def refresh_acl_one(
    *,
    session: Session,
    fulltext_store: FullTextStore,
    doc_id: UUID,
) -> bool:
    """把 doc_acl（权威）派生的 acl_groups 同步到 ES（不重 embed、不动 Milvus）。

    progress B1：acl_groups 是易变字段，赋权同步 / 权限撤销（M5 <5s）只需更新 ES 此字段。
    Milvus 不存 acl_groups（易变字段不进向量库，红线2），故无需触碰。
    返回是否执行了刷新（doc 存在且 is_current）。

    R1（§5.23）双真值源修复：原实现读 doc.acl_groups **列**写 ES——若 M5 撤销只改 doc_acl 表
    不同步列 → 列是旧值 → ES 第 2 层用过期组 → 撞红线②。现改为**从 doc_acl 表派生**（权威），
    并同步纠正列（一致性校验：列与表不一致时以表为准 + log warning，暴露"只改表没同步列"的 bug）。

    同步后 bump doc.acl_version：第 3 层 AclChecker 缓存键含 acl_version（authz/core.py），
    bump 即失效——保持"ES acl_groups 刷新 ↔ PG 缓存失效"的不变量（审视 C3）。

    顺序（审视 N2）：先 bump PG acl_version，后写 ES。PG 是事务边界——ES 写失败时 runner
    rollback 回滚 PG 的 version bump，ES 未写→两者都不变→下轮可重试。原顺序（先 ES 后 PG）
    在 PG 改抛异常时 rollback 只回滚 PG，ES 已写不可回滚→ES/PG 不一致无自愈。
    """
    from ingest.acl_seed import derive_groups_from_acl

    doc = session.get(Document, doc_id)
    if doc is None or not doc.is_current:
        return False

    # R1：从 doc_acl 表（权威）派生，不信任 Document.acl_groups 列
    acl_groups = derive_groups_from_acl(session, doc_id)

    # 一致性校验：列与表派生值不一致 → 以表为准纠正列 + 告警（暴露调用方未同步列的 bug）。
    # 比较 sorted（acl_groups 列可能未排序但集合一致——此时无需纠正，避免 noisy warning）。
    if sorted(doc.acl_groups or []) != acl_groups:
        logger.warning(
            "refresh_acl_one: doc %s 的 acl_groups 列 %s 与 doc_acl 表派生值 %s 不一致，"
            "以表为准纠正列（R1：消除双真值源）",
            doc_id, list(doc.acl_groups or []), acl_groups,
        )
        doc.acl_groups = acl_groups

    new_version = (doc.acl_version or 0) + 1
    doc.acl_version = new_version  # 先改 PG（随 runner commit 落库；ES 失败时 rollback）
    fulltext_store.update_acl_by_doc(str(doc_id), acl_groups)  # 后写 ES（不可回滚）
    return True


__all__ = [
    "IndexResult",
    "get_chunked_doc_ids",
    "get_indexed_doc_ids",
    "index_one",
    "refresh_acl_one",
]

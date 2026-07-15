"""入库核心逻辑（v2 §2.2，设计文档 §3.2、§8.3）。

ingest_one()：单文档入库的原子单元。
    1. 计算 sha256
    2. 查 documents 是否已有此 sha256 → 命中则去重返回（不写 MinIO、不插表）
    3. 未命中：先写 MinIO 原始层（幂等），再 PG 事务插 documents(status=ingested)
    4. 返回 IngestResult

顺序设计（先 MinIO 后 PG）：MinIO 写失败可重试无副作用；PG 插入是事务原子点，
插入失败时 MinIO 多留一个孤儿对象（无害，下次同内容投递会被幂等跳过）。
反向（先 PG 后 MinIO）若 MinIO 失败会留下 manifest 指向不存在的原始对象，更糟。
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.models import Document
from ingest.storage import RawStorage, raw_object_key

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class IngestResult:
    """ingest_one 的返回。deduped=True 表示 SHA256 命中已有文档。"""

    doc_id: UUID
    sha256: str
    deduped: bool
    status: str


def compute_sha256(content: bytes) -> str:
    """计算内容 sha256 十六进制摘要（去重键）。"""
    return hashlib.sha256(content).hexdigest()


def ingest_one(
    *,
    session: Session,
    storage: RawStorage,
    content: bytes,
    source: str,
    ext: str,
    mime: str | None = None,
    source_uri: str | None = None,
    tenant_id: str = "default",
    classification: int = 0,
    acl_groups: list[str] | None = None,
    parent_uri: str | None = None,
    logical_key: str | None = None,
    owner_id: str | None = None,
) -> IngestResult:
    """入库单个文档。

    Args:
        session: SQLAlchemy Session（调用方负责 commit/rollback）。
        storage: 原始层存储（RawStorage 协议）。
        content: 文档原始字节。
        source: 来源标识（如 cninfo / sec_edgar / arxiv）。
        ext: 扩展名（不含点号，如 pdf / docx / eml）。
        mime: MIME 类型。
        source_uri: 来源 URI（血缘/审计用）。
        tenant_id: 租户。
        classification: 密级 0/1/2。
        acl_groups: 初始 ACL 组（可空，ACL 赋权脚本后续补）。
        parent_uri: 血缘父 URI（邮件附件指向邮件等）。
        logical_key: 逻辑文档键（版本治理身份键）。未提供则兜底取 sha256，
            退化为现状（每行独占一逻辑文档，version=1 永不 bump）；私有化由连接器
            提供真实业务键时版本治理激活（reingest 代码另写，此处仅入库新文档）。
        owner_id: 上传者（自服务层模块 C）。连接器调用不传（None）。

    Returns:
        IngestResult：deduped=True 表示重复投递，未产生新行/新对象。
    """
    sha = compute_sha256(content)

    # 1. 去重：sha256 命中则直接返回已有 doc_id
    existing = session.scalar(select(Document).where(Document.sha256 == sha))
    if existing is not None:
        logger.debug("ingest dedup hit sha256=%s doc_id=%s", sha[:8], existing.doc_id)
        return IngestResult(
            doc_id=existing.doc_id, sha256=sha, deduped=True, status=existing.status
        )

    # 2. 写 MinIO 原始层（幂等：已存在则跳过）
    key = raw_object_key(source, sha, ext)
    storage.put_raw(key, content)

    # 3. PG 事务插 manifest
    # logical_key 兜底取 sha：未提供业务键时退化为现状（每行独占一逻辑文档）。
    # version/is_current 走列默认值（1 / true）——新文档即当前版。
    doc = Document(
        sha256=sha,
        source=source,
        uri=source_uri,
        mime=mime,
        size_bytes=len(content),
        tenant_id=tenant_id,
        classification=classification,
        acl_groups=acl_groups or [],
        status="ingested",
        parent_uri=parent_uri,
        logical_key=logical_key or sha,
        owner_id=owner_id,
    )
    session.add(doc)
    session.flush()  # 拿到 server_default 生成的 doc_id

    logger.info(
        "ingested doc_id=%s source=%s sha256=%s size=%d", doc.doc_id, source, sha[:8], len(content)
    )
    return IngestResult(doc_id=doc.doc_id, sha256=sha, deduped=False, status="ingested")


__all__ = ["IngestResult", "compute_sha256", "ingest_one"]

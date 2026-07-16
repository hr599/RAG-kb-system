"""文档删除原语（软删除/恢复/硬删除）。

软删除（下架）：只翻 is_current=False + 置 archived_at，不下架向量、不删 PG 行、不删 MinIO。
  - 检索消失靠查询期 L3 防线（authz/core.py:133 `not doc.is_current → return None`）。
  - 向量残留但不被检索（与 finalize_version_switch 的旧版下架设计一致）。
  - 恢复零成本：翻回 is_current=True + 清 archived_at，向量一直在，无需重索引。

硬删除（彻底清除）：PG 行（级联清 chunks/doc_acl/parse_failures/cleaning_discards）
  + Milvus/ES 向量（delete_by_doc）+ MinIO raw + parsed 对象。不可恢复。
  - sha256 UNIQUE（models.py:71）保证一行一 sha256，硬删 raw 不误伤其它文档（无共享）。
  - MinIO 删除失败仅 warning（向量+PG 已清，查询期不再可见，孤儿对象无害可后续 GC）。

权限由调用方（router.py 端点）校验：软删/恢复 = owner+admin；硬删 = 仅 admin。
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from uuid import UUID

from sqlalchemy.orm import Session

from ingest.models import Document
from ingest.storage import RawStorage

logger = logging.getLogger(__name__)


def soft_delete_doc(*, session: Session, doc_id: UUID, actor: str | None = None) -> bool:
    """软删除/下架文档：翻 is_current=False + 置 archived_at，不动向量/PG行/MinIO。

    检索立即消失（L3 is_current 防线）。可恢复（restore_doc）。
    返回是否执行（doc 存在且未已下架）。
    """
    doc = session.get(Document, doc_id)
    if doc is None:
        return False
    if not doc.is_current:
        # 已是候选版（版本治理）或已下架——软删除只在 current 时有意义
        logger.warning("soft_delete: doc %s is_current 已为 False（候选版/已下架），跳过", doc_id)
        return False
    doc.is_current = False
    doc.archived_at = datetime.now(UTC)
    session.commit()
    logger.info("soft_delete doc=%s by=%s", doc_id, actor)
    return True


def restore_doc(*, session: Session, doc_id: UUID, actor: str | None = None) -> bool:
    """恢复软删除的文档：翻回 is_current=True + 清 archived_at。

    向量一直在（软删时未下架），立即重新可检索，无需重索引。
    **仅恢复软删除的文档**（archived_at 非空）——审视 review B1：版本候选/已 finalize
    旧版（archived_at=NULL 但 is_current=False）不允许走 restore，否则会把旧版翻回 current，
    导致同一 logical_key 出现两个 current 撞部分唯一索引。候选版纠错走 finalize/retry 路径。
    返回是否执行（doc 存在 + 已软删除 archived_at 非空 + 当前 is_current=False）。
    """
    doc = session.get(Document, doc_id)
    if doc is None:
        return False
    if doc.is_current:
        logger.warning("restore: doc %s is_current 已为 True，无需恢复", doc_id)
        return False
    if doc.archived_at is None:
        # 候选版/已 finalize 旧版，不是软删除——拒绝（防双 current，审视 B1）
        logger.warning("restore: doc %s 非软删除（archived_at=NULL，候选版/旧版），拒绝", doc_id)
        return False
    doc.is_current = True
    doc.archived_at = None
    session.commit()
    logger.info("restore doc=%s by=%s", doc_id, actor)
    return True


def hard_delete_doc(
    *,
    session: Session,
    doc_id: UUID,
    raw_storage: RawStorage,
    parsed_storage,
    vector_store,
    fulltext_store,
    actor: str | None = None,
) -> bool:
    """硬删除/彻底清除：PG 行（级联）+ Milvus/ES 向量 + MinIO raw/parsed 对象。不可恢复。

    顺序：先下架向量（查询期立即不可见）→ 删 MinIO（失败仅 warning）→ 删 PG 行（级联清子表）。
    sha256 UNIQUE 保证 raw 对象无共享，硬删不误伤其它文档。
    返回是否执行（doc 存在）。
    """
    doc = session.get(Document, doc_id)
    if doc is None:
        return False
    sha = doc.sha256
    source = doc.source

    # 1. 下架向量（已就绪的 delete_by_doc，传 doc_id）
    #    先清向量 → 查询期立即不可见（即使后续 PG/MinIO 删除失败也不漏出）
    try:
        vector_store.delete_by_doc(str(doc_id))
    except Exception as e:
        logger.error("hard_delete: doc %s Milvus 下架失败（继续删 PG/MinIO）: %s", doc_id, e, exc_info=True)
    try:
        fulltext_store.delete_by_doc(str(doc_id))
    except Exception as e:
        logger.error("hard_delete: doc %s ES 下架失败（继续删 PG/MinIO）: %s", doc_id, e, exc_info=True)

    # 2. 删 MinIO 对象
    #    raw：按 source+sha256 前缀删（ext 不持久化，sha256 UNIQUE 保证至多一个对象）
    #    parsed：按 doc_id 前缀删 content.md/blocks.json/chunks.jsonl/assets/*
    try:
        if hasattr(raw_storage, "delete_raw_by_sha"):
            n = raw_storage.delete_raw_by_sha(source, sha)
            logger.info("hard_delete: doc %s 删除 raw 对象 %d 个", doc_id, n)
    except Exception as e:
        logger.warning("hard_delete: doc %s raw MinIO 删除失败（孤儿对象，可后续 GC）: %s", doc_id, e)
    try:
        parsed_storage.delete_doc(doc_id)
    except Exception as e:
        logger.warning("hard_delete: doc %s parsed MinIO 删除失败（孤儿对象，可后续 GC）: %s", doc_id, e)

    # 3. 删 PG 行（ORM cascade 自动清 chunks/doc_acl/parse_failures/cleaning_discards）
    session.delete(doc)
    session.commit()
    logger.info("hard_delete doc=%s sha=%s by=%s（PG+向量+MinIO 已清）", doc_id, sha[:8], actor)
    return True


__all__ = ["soft_delete_doc", "restore_doc", "hard_delete_doc"]

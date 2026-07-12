"""批处理索引编排（镜像 chunk/runner.py）。

逐文档调 index_one，聚合计数。失败率超阈值暂停（与 parse/chunk 同护栏）——索引失败
多为 embedding 服务/索引库故障，早停避免半量写坏。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy.orm import Session

from index.core import index_one, refresh_acl_one
from index.embedder import Embedder
from index.es_store import FullTextStore
from index.milvus_store import VectorStore
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)


@dataclass
class IndexBatchStats:
    total: int = 0
    indexed: int = 0
    skipped: int = 0
    failed: int = 0
    failure_rate: float = 0.0
    paused: bool = False
    total_indexed_chunks: int = 0
    failed_doc_ids: list[UUID] = field(default_factory=list)


def run_index_batch(
    *,
    session: Session,
    storage: ParsedStorage,
    embedder: Embedder,
    vector_store: VectorStore,
    fulltext_store: FullTextStore,
    doc_ids: list[UUID],
    max_failure_rate: float = 0.03,
    commit_each: bool = True,
) -> IndexBatchStats:
    """批量索引。失败率 = failed / (indexed + failed)，跳过不计入分母；≥10 后才检查阈值。"""
    stats = IndexBatchStats(total=len(doc_ids))

    # 确保索引结构就位（幂等）
    vector_store.ensure_collection()
    fulltext_store.ensure_index()

    for doc_id in doc_ids:
        try:
            r = index_one(
                session=session,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                fulltext_store=fulltext_store,
                doc_id=doc_id,
            )
        except Exception:  # noqa: BLE001 - 单文档异常不炸整批
            logger.exception("run_index_batch: doc_id=%s 索引异常", doc_id)
            stats.failed += 1
            stats.failed_doc_ids.append(doc_id)
            # 无条件 rollback（审视 I2）：index_one 抛异常前可能已改 indexed_at/status，
            # commit_each=False 时若不 rollback，循环后兜底 commit 会提交这些半完成脏数据
            # （PG 标 indexed 但 Milvus/ES 可能没写全 → 对账假绿蒙蔽）。
            # commit_each=True 时 rollback 后该文档改动丢失（符合"单文档失败不回滚其他"语义）。
            session.rollback()
            continue

        if r.skipped:
            stats.skipped += 1
        elif r.indexed:
            stats.indexed += 1
            stats.total_indexed_chunks += r.n_indexed

        if commit_each:
            session.commit()

        processed = stats.indexed + stats.failed
        if processed >= 10:
            stats.failure_rate = stats.failed / processed if processed else 0.0
            if stats.failure_rate > max_failure_rate:
                stats.paused = True
                logger.warning(
                    "批处理暂停：索引失败率 %.1f%% 超阈值 %.1f%%（%d/%d 失败）",
                    stats.failure_rate * 100,
                    max_failure_rate * 100,
                    stats.failed,
                    processed,
                )
                break

    processed = stats.indexed + stats.failed
    stats.failure_rate = stats.failed / processed if processed else 0.0
    # 兜底 commit（对齐 run_acl_refresh 的 S1 修复）：commit_each=False 时整批改动在此落库，
    # 防止 indexed_at/status 在 session 退出后丢失（与 run_acl_refresh 的 acl_version 同理）。
    if not commit_each:
        session.commit()
    logger.info(
        "索引批处理完成: total=%d indexed=%d skipped=%d failed=%d chunks=%d paused=%s",
        stats.total,
        stats.indexed,
        stats.skipped,
        stats.failed,
        stats.total_indexed_chunks,
        stats.paused,
    )
    return stats


def run_acl_refresh(
    *,
    session: Session,
    fulltext_store: FullTextStore,
    doc_ids: list[UUID],
    commit_each: bool = True,
) -> int:
    """批量把 doc.acl_groups 同步到 ES（ACL-only，不重 embed）。返回刷新的文档数。

    progress B1：ES 侧 acl_groups 曾全空（acl_seed 只写 doc_acl）；本路径把已索引文档的
    组权限刷进 ES，供 M4/M5 细粒度 ACL 过滤。ES 侧更新 acl_groups；PG 侧 refresh_acl_one
    bump acl_version（第 3 层缓存失效 key，撤销即时生效红线2）。

    ⚠ commit 语义（审视 S1 修复）：默认 commit_each=True（对齐 run_index_batch）。
    refresh_acl_one 改了 doc.acl_version（PG），必须 commit 才落库——否则第 3 层
    AclChecker 的缓存 key 不变，权限撤销无法即时生效（撞红线2）。无论 commit_each 与否，
    循环结束都有最终 commit 兜底。
    """
    fulltext_store.ensure_index()
    refreshed = 0
    for doc_id in doc_ids:
        try:
            if refresh_acl_one(session=session, fulltext_store=fulltext_store, doc_id=doc_id):
                refreshed += 1
        except Exception:  # noqa: BLE001 - 单文档异常不炸整批
            logger.exception("run_acl_refresh: doc_id=%s ACL 刷新异常", doc_id)
            if commit_each:
                session.rollback()
            continue
        if commit_each:
            session.commit()
    # 兜底 commit（审视 S1）：commit_each=False 时整批改动在此落库，
    # 防止 acl_version bump 在 session 退出后丢失。
    if not commit_each:
        session.commit()
    logger.info("ACL 刷新完成: refreshed=%d / total=%d", refreshed, len(doc_ids))
    return refreshed


__all__ = ["IndexBatchStats", "run_acl_refresh", "run_index_batch"]

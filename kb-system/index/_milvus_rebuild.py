"""Milvus 向量重建脚本（离线工具，恢复 dense 路）。

背景：Docker Desktop 重启后 Milvus collection 向量数据丢失（num_entities=0），但 PG/ES
数据完好（260,972 三方对账过）。本脚本只重建 Milvus，不碰 ES（数据完好）和 PG status/
indexed_at（只读元数据），恢复 dense 检索路。

口径对齐：选 chunk 的 where 子句与 reconcile.count_pg_indexed 完全一致——
    is_current AND indexed_at IS NOT NULL AND NOT is_parent AND NOT is_duplicate
    AND chunk_type != 'figure'
保证重建后三方（PG×ES×Milvus）对账基数对齐。

**续传模式（默认，checkpoint 文件，2026-07-13）**：本机是笔记本（i5-13500H），全量 26 万
chunk 一口气 embed 会持续满载触发过热保护自动断电（实测连关 3 次）。且 Docker 重启丢数据后
collection 卡在 "Loading 50%"、`load()` 死等——重建**不 load**（upsert 无需 load），用本地
checkpoint 文件（每行一个已完成 doc_id）记进度：中途热关机后重跑即从断点继续，配合
`_rebuild_batched.sh` 分批 + 批间降温可安全灌满。`--fresh` 先 drop + 清 checkpoint 全量重来。

流程（续传模式）：
    1. 读 checkpoint（已完成 doc_id 集合）；ensure_collection(load=False)（**不 drop、不 load**）
    2. 从 PG 读已索引文档（status=indexed AND is_current）→ checkpoint 命中则整篇跳过
    3. 未完成的：从 MinIO 读 chunk 文本（read_chunks）→ 可索引 chunk 全量 embed
    4. TEI embed（batch=32，对齐 index_embed_batch / TEI max_client_batch_size）
    5. 按文档粒度 upsert Milvus（embed 完即写，内存友好；upsert 按 chunk_id 幂等）
    6. flush 后把本轮完成的 doc_id 追加进 checkpoint（fsync 落盘，抗断电）
    7. 不碰 ES、不改 PG 状态（只读 PG 元数据 + MinIO 文本）

幂等 & 续传：可任意次重跑。默认续传（checkpoint 跳过已完成）；`--fresh` 先 drop 再全量重来。

用法：
    python -m index._milvus_rebuild                 # 续传全量重建（默认，checkpoint 跳过已完成）
    python -m index._milvus_rebuild --doc-batch 40  # 只处理 40 篇未完成的 doc 后退出（分批用）
    python -m index._milvus_rebuild --limit 100     # 只考察前 100 篇 doc（小批验证）
    python -m index._milvus_rebuild --dry-run       # 只读不写，打印待灌 chunk 数
    python -m index._milvus_rebuild --fresh         # drop + 清 checkpoint + 全量重建
"""

from __future__ import annotations

import argparse
import contextlib
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from index.core import _NON_INDEXABLE_TYPES
from index.embedder import Embedder
from index.milvus_store import MilvusVectorStore, VectorRow
from ingest.models import Chunk, Document
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)

# 续传 checkpoint 默认路径（kb-system 根下）
DEFAULT_CHECKPOINT = os.path.join(
    os.path.dirname(os.path.dirname(__file__)), ".milvus_rebuild.ckpt"
)


@dataclass
class RebuildStats:
    """重建统计（镜像 IndexBatchStats 风格）。"""

    total_docs: int = 0
    rebuilt_docs: int = 0  # 成功 embed+upsert（有缺失并处理）的文档数
    skipped_docs: int = 0  # 无可索引 chunk / MinIO 读空 的文档数
    skipped_present_docs: int = 0  # 续传：所有可索引 chunk 已在 Milvus，整篇跳过
    failed_docs: int = 0  # embed/upsert 异常的文档数
    failed_doc_ids: list[UUID] = field(default_factory=list)
    total_chunks: int = 0  # 实际 upsert 的 chunk 总数
    scanned_all: bool = True  # 是否扫完全部候选 doc（False = 被 doc_batch 提前截断）
    batch_full: bool = False  # 是否因达到 doc_batch 上限而停


def _select_indexed_doc_ids(session: Session, limit: int | None = None) -> list[UUID]:
    """选已索引文档（status=indexed AND is_current）——只重建这些，口径对齐。

    与 reconcile.count_pg_indexed 的文档侧条件一致（is_current + 已索引）。chunk 级过滤
    （indexed_at/parent/dup/figure）在 _indexable_chunks_for_rebuild 里做。
    """
    stmt = (
        select(Document.doc_id)
        .where(
            Document.is_current == True,  # noqa: E712
            Document.status == "indexed",
        )
        .order_by(Document.doc_id)
    )
    if limit is not None:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def _indexable_chunks_for_rebuild(session: Session, doc_id: UUID) -> list[Chunk]:
    """可索引 chunk（对齐 reconcile.count_pg_indexed 口径）。

    比 index.core._indexable_chunks 多一个 indexed_at IS NOT NULL 条件——重建只写
    已索引过的 chunk（indexed_at 标记是"当初 index_one 成功写过"的凭证），保证和
    PG/ES 对账基数严格一致。
    """
    stmt = (
        select(Chunk)
        .where(
            Chunk.doc_id == doc_id,
            Chunk.indexed_at.is_not(None),
            Chunk.is_parent == False,  # noqa: E712
            Chunk.is_duplicate == False,  # noqa: E712
            Chunk.chunk_type.notin_(_NON_INDEXABLE_TYPES),
        )
        .order_by(Chunk.seq)
    )
    return list(session.scalars(stmt))


def _load_checkpoint(path: str | None) -> set[str]:
    """读 checkpoint 文件（每行一个已完成 doc_id）。不存在返回空集。"""
    if not path:
        return set()
    try:
        with open(path, encoding="utf-8") as f:
            return {line.strip() for line in f if line.strip()}
    except FileNotFoundError:
        return set()


def _append_checkpoint(path: str | None, doc_ids: list[str]) -> None:
    """把本轮已 flush 的 doc_id 追加到 checkpoint（fsync 落盘，抗断电）。"""
    if not path or not doc_ids:
        return
    with open(path, "a", encoding="utf-8") as f:
        f.write("".join(d + "\n" for d in doc_ids))
        f.flush()
        os.fsync(f.fileno())


def rebuild_milvus(
    *,
    session: Session,
    storage: ParsedStorage,
    embedder: Embedder,
    vector_store: MilvusVectorStore,
    doc_limit: int | None = None,
    dry_run: bool = False,
    embed_batch: int = 32,
    progress_every: int = 50,
    fresh: bool = False,
    doc_batch: int | None = None,
    checkpoint_path: str | None = None,
) -> RebuildStats:
    """重建 Milvus 向量数据（dense 路），checkpoint 文件续传。

    默认**续传**：`ensure_collection(load=False)`（重建只 upsert，不 load——load 一个
    segment 不一致的 collection 会永久卡 "Loading 50%"，2026-07-13 实测踩坑）；按 doc 粒度
    读 checkpoint 跳过已完成的，中途热关机/中断后重跑即从断点继续（upsert 按 chunk_id 幂等）。
    `fresh=True`：先 drop + recreate + 清空 checkpoint（干净全量重来）。
    `doc_batch=N`：只处理 N 篇「未完成」的 doc（rebuilt_docs 达 N）后停，用于分批降温；
    checkpoint 里已完成的 doc 直接跳过、不计入 N。
    `checkpoint_path`：续传进度文件；None 则不续传（每次从头，仅测试用）。

    不碰 ES、不改 PG 状态（只读 PG 元数据 + MinIO 文本）。
    """
    stats = RebuildStats()
    doc_ids = _select_indexed_doc_ids(session, limit=doc_limit)
    stats.total_docs = len(doc_ids)
    done_ids = set() if fresh else _load_checkpoint(checkpoint_path)
    logger.info(
        "rebuild_milvus: %d 文档待考察（doc_limit=%s dry_run=%s fresh=%s doc_batch=%s 已完成=%d）",
        len(doc_ids),
        doc_limit,
        dry_run,
        fresh,
        doc_batch,
        len(done_ids),
    )

    if dry_run:
        # dry-run：统计「未完成」doc 的 chunk 数（不 load 不 embed 不写）
        for doc_id in doc_ids:
            if str(doc_id) in done_ids:
                continue
            chunks = _indexable_chunks_for_rebuild(session, doc_id)
            stats.total_chunks += len(chunks)
        logger.info("rebuild_milvus [dry-run]: %d chunk 待灌（不写 Milvus）", stats.total_chunks)
        return stats

    # 1. fresh 才 drop + 清 checkpoint；默认不 drop。**ensure_collection(load=False)**——
    #    重建只 upsert 无需 load，规避 "Loading 50%" 死等坑
    if fresh:
        vector_store.drop_collection()
        if checkpoint_path:
            with contextlib.suppress(FileNotFoundError):
                os.remove(checkpoint_path)
        done_ids = set()
    vector_store.ensure_collection(load=False)

    completed_this_run: list[str] = []
    t0 = time.perf_counter()
    for i, doc_id in enumerate(doc_ids, 1):
        # 分批降温：已处理够 doc_batch 篇「未完成」的 doc 就停（scanned_all=False 通知驱动还有剩）
        if doc_batch is not None and stats.rebuilt_docs >= doc_batch:
            stats.scanned_all = False
            stats.batch_full = True
            break
        # 续传：checkpoint 里已完成的整篇跳过（不 load、不查 Milvus）
        if str(doc_id) in done_ids:
            stats.skipped_present_docs += 1
            continue
        try:
            doc = session.get(Document, doc_id)
            if doc is None:
                stats.skipped_docs += 1
                continue

            chunks = _indexable_chunks_for_rebuild(session, doc_id)
            if not chunks:
                stats.skipped_docs += 1
                continue

            text_map = {r["seq"]: r.get("text", "") for r in storage.read_chunks(doc_id)}

            # 组装 (chunk, text) 对，跳过空文本
            pairs: list[tuple[Chunk, str]] = []
            for c in chunks:
                t = text_map.get(c.seq, "")
                if not t.strip():
                    continue
                pairs.append((c, t))

            if not pairs:
                stats.skipped_docs += 1
                continue

            texts = [t for _, t in pairs]
            # 2. embed（batch=32，embedder 内部按 batch 切，这里传全量由它切）
            embeddings = embedder.embed(texts)
            if len(embeddings) != len(pairs):
                raise RuntimeError(f"embed 数 {len(embeddings)} != chunk 数 {len(pairs)}")

            # 3. 组装 VectorRow + upsert（纯 dense，sparse 由 settings.index_enable_sparse=False 关）
            vrows = [
                VectorRow(
                    chunk_id=str(c.chunk_id),
                    dense=emb.dense,
                    sparse=emb.sparse,
                    doc_id=str(doc_id),
                    tenant_id=doc.tenant_id,
                    classification=doc.classification,
                )
                for (c, _), emb in zip(pairs, embeddings, strict=True)
            ]
            vector_store.upsert(vrows)
            stats.rebuilt_docs += 1
            stats.total_chunks += len(vrows)
            completed_this_run.append(str(doc_id))
        except Exception:  # noqa: BLE001 - 单文档异常不炸整批（对齐 run_index_batch）
            logger.exception("rebuild_milvus: doc_id=%s 异常", doc_id)
            stats.failed_docs += 1
            stats.failed_doc_ids.append(doc_id)
            # rollback 本身也可能抛（如 PG 连接已断——2026-07-13 踩坑：Docker 引擎宕机
            # 致连接被切，rollback 抛 OperationalError 逃逸、掀翻整个 --loop 进程）。
            # 抑制之：单文档失败不该炸整批/整循环。连接真断时本批后续 doc 也会失败，
            # 下一批用新 session（sessionmaker()）重连，Docker 恢复后自动续上。
            with contextlib.suppress(Exception):
                session.rollback()
            continue

        if i % progress_every == 0:
            elapsed = time.perf_counter() - t0
            rate = stats.total_chunks / elapsed if elapsed > 0 else 0
            logger.info(
                "rebuild_milvus 进度: %d/%d 文档 | %d chunk | %.1f chunk/s | %.0fs",
                i,
                stats.total_docs,
                stats.total_chunks,
                rate,
                elapsed,
            )

    vector_store.flush()
    # 只有 flush 成功后才记 checkpoint——保证 checkpoint 只含已落盘的 doc（进程被杀在
    # flush 前 → 本轮不写 checkpoint → 下轮整批重做，安全）
    _append_checkpoint(checkpoint_path, completed_this_run)
    elapsed = time.perf_counter() - t0
    logger.info(
        "rebuild_milvus 完成: docs=%d rebuilt / %d present / %d skipped / %d failed | "
        "chunks=%d | scanned_all=%s | %.0fs",
        stats.rebuilt_docs,
        stats.skipped_present_docs,
        stats.skipped_docs,
        stats.failed_docs,
        stats.total_chunks,
        stats.scanned_all,
        elapsed,
    )
    return stats


def main(argv: list[str] | None = None) -> int:
    """CLI 入口。退出码：0 成功 / 1 配置错误 / 2 失败率超阈值 / 3 基础设施错误。"""
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )

    parser = argparse.ArgumentParser(
        description="Milvus 向量重建（恢复 dense 路，不碰 ES/PG 状态）"
    )
    parser.add_argument("--limit", type=int, default=None, help="限制考察的文档数（小批验证用）")
    parser.add_argument("--dry-run", action="store_true", help="只读不写，打印缺失 chunk 数")
    parser.add_argument(
        "--fresh", action="store_true", help="旧行为：先 drop 再全量重建（默认续传，不 drop）"
    )
    parser.add_argument(
        "--doc-batch",
        type=int,
        default=None,
        help="只处理 N 篇未完成的 doc 后退出（分批降温用；checkpoint 已完成的不计入 N）",
    )
    parser.add_argument(
        "--checkpoint",
        default=DEFAULT_CHECKPOINT,
        help=f"续传进度文件（默认 {DEFAULT_CHECKPOINT}）",
    )
    parser.add_argument(
        "--loop",
        action="store_true",
        help="单进程内部循环分批+降温直到灌满（无需 bash 驱动，规避子壳僵尸）",
    )
    parser.add_argument("--cooldown", type=int, default=180, help="--loop 批间降温秒数（默认 180）")
    args = parser.parse_args(argv)

    from index.embedder import TEIEmbedder
    from ingest.config import get_settings
    from ingest.db import get_sessionmaker
    from parse.storage import MinioParsedStorage

    settings = get_settings()
    sessionmaker = get_sessionmaker()

    embedder = TEIEmbedder.from_settings(settings)
    vector_store = MilvusVectorStore.from_settings(settings)
    storage = MinioParsedStorage(settings)

    def _print(stats: RebuildStats) -> None:
        print(f"\n{'=' * 60}")
        print(f"Milvus 重建{'[dry-run]' if args.dry_run else ''}结果:")
        print(
            f"  文档: {stats.rebuilt_docs} rebuilt / {stats.skipped_present_docs} present / "
            f"{stats.skipped_docs} skipped / {stats.failed_docs} failed"
        )
        print(f"  本次灌入 chunk: {stats.total_chunks}")
        if stats.failed_doc_ids:
            print(f"  失败文档: {[str(d)[:8] for d in stats.failed_doc_ids[:10]]}")
        print(
            f"REBUILD_RESULT processed={stats.rebuilt_docs} present={stats.skipped_present_docs} "
            f"skipped={stats.skipped_docs} failed={stats.failed_docs} "
            f"chunks={stats.total_chunks} scanned_all={int(stats.scanned_all)}"
        )
        print(f"{'=' * 60}", flush=True)

    def _one_run(fresh: bool) -> RebuildStats:
        sess = sessionmaker()
        try:
            return rebuild_milvus(
                session=sess,
                storage=storage,
                embedder=embedder,
                vector_store=vector_store,
                doc_limit=args.limit,
                dry_run=args.dry_run,
                embed_batch=settings.index_embed_batch,
                fresh=fresh,
                doc_batch=args.doc_batch,
                checkpoint_path=args.checkpoint,
            )
        finally:
            sess.close()

    # --loop：单进程内部分批 + 降温，直到「扫到底且本批无新处理」＝灌满
    if args.loop and not args.dry_run:
        if args.doc_batch is None:
            args.doc_batch = 30  # 循环模式默认分批粒度
        fresh = args.fresh
        batch_no = 0
        while True:
            batch_no += 1
            stats = _one_run(fresh)
            fresh = False  # fresh（drop+清 checkpoint）只第一批生效
            _print(stats)
            if stats.scanned_all and stats.rebuilt_docs == 0:
                logger.info("全部灌完（无未完成 doc），退出循环。共 %d 批", batch_no)
                return 0
            logger.info("批 %d 完成，降温 %ds...", batch_no, args.cooldown)
            time.sleep(args.cooldown)

    # 单次运行（默认）
    stats = _one_run(args.fresh)
    _print(stats)

    # 失败率超 3% 视为异常（对齐 run_index_batch 阈值）
    if stats.total_docs > 0:
        processed = stats.rebuilt_docs + stats.failed_docs
        if processed >= 10:
            failure_rate = stats.failed_docs / processed
            if failure_rate > 0.03:
                logger.warning("失败率 %.1f%% 超阈值", failure_rate * 100)
                return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())

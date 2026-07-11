"""切分 CLI 入口（镜像 clean/cli.py 风格）。

用法：
    # 切分单文档
    python -m chunk.cli --doc-id <UUID>

    # 批量切分某来源已解析文档
    python -m chunk.cli --batch --source cninfo --limit 20

    # 切分所有已解析文档
    python -m chunk.cli --batch --limit 2000

    # 跨文档近似去重（C 点，所有 chunk 落地后跑；progress §7.5 R1）
    python -m chunk.cli --dedup

    # 本地 sqlite 调试（内存存储 mock）
    python -m chunk.cli --doc-id <UUID> --sqlite test.db

幂等：status=chunked/indexed 自动跳过；重切先删旧 chunks 再重建（chunk_one 内部保证）。
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from chunk.core import get_parsed_doc_ids, make_chunk_text_provider
from chunk.runner import run_chunk_batch
from chunk.splitter import ChunkConfig
from ingest.config import get_settings
from ingest.models import Base

logger = logging.getLogger(__name__)


def _setup_db_and_storage(args):  # type: ignore[no-untyped-def]
    settings = get_settings()
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        from parse.storage import InMemoryParsedStorage

        storage = InMemoryParsedStorage()
    else:
        from ingest.db import get_sessionmaker
        from parse.storage import MinioParsedStorage

        SessionLocal = get_sessionmaker()
        storage = MinioParsedStorage(settings)
    return SessionLocal, storage


def _run_dedup(session, storage, source) -> int:  # type: ignore[no-untyped-def]
    """跨文档 chunk 近似去重（C 点）。source 仅日志提示——dedup 为全库跨文档。"""
    from clean.dedup import dedup_chunks

    provider = make_chunk_text_provider(session, storage)
    if source:
        logger.info("--dedup 为全库跨文档去重，--source=%s 仅作提示不缩小范围", source)
    r = dedup_chunks(session=session, text_provider=provider)
    session.commit()
    print(
        f"chunk 去重完成: total={r.total_chunks} clusters={r.clusters} "
        f"duplicates_marked={r.duplicates_marked}"
    )
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M3 切分 CLI（六规则 parent-child）")
    parser.add_argument("--doc-id", type=UUID, help="切分单个文档")
    parser.add_argument("--batch", action="store_true", help="批量切分所有待切分文档")
    parser.add_argument("--source", type=str, help="按来源过滤")
    parser.add_argument("--limit", type=int, default=1000, help="批量最多处理数（默认 1000）")
    parser.add_argument("--dedup", action="store_true", help="跨文档 chunk 近似去重（C 点）")
    parser.add_argument("--sqlite", type=Path, help="用 sqlite 文件库（本地调试）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if not args.doc_id and not args.batch and not args.source and not args.dedup:
        parser.error("必须指定 --doc-id 或 --batch 或 --source 或 --dedup")

    SessionLocal, storage = _setup_db_and_storage(args)
    session = SessionLocal()
    try:
        if args.dedup:
            return _run_dedup(session, storage, args.source)

        cfg = ChunkConfig.from_settings(get_settings())
        if args.doc_id:
            doc_ids = [args.doc_id]
        else:
            doc_ids = get_parsed_doc_ids(session, source=args.source, limit=args.limit)

        if not doc_ids:
            print("无待切分文档")
            return 0

        stats = run_chunk_batch(session=session, storage=storage, doc_ids=doc_ids, cfg=cfg)
        print(
            f"切分完成: total={stats.total} chunked={stats.chunked} "
            f"skipped={stats.skipped} failed={stats.failed} "
            f"chunks={stats.total_chunks} tables={stats.total_tables} "
            f"figures={stats.total_figures} code={stats.total_code}"
        )
        if stats.paused:
            print(f"⚠ 因失败率 {stats.failure_rate:.1%} 超阈值暂停")
        return 0
    except Exception:
        logger.exception("切分运行失败")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())

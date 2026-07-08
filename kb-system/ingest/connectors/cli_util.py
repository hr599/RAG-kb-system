"""连接器 CLI 共用入口。

每个连接器脚本末尾只需：
    if __name__ == "__main__":
        run_cli(connector_cls=MyConnector, default_limit=400, description="...")

统一处理 --limit/--resume/--dry-run 参数、DB/storage 注入、日志、异常。
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.connectors.base import BaseConnector
from ingest.models import Base
from ingest.storage import InMemoryRawStorage, MinioRawStorage


def run_cli(
    *,
    connector_cls: type[BaseConnector],
    default_limit: int,
    description: str,
    argv: Sequence[str] | None = None,
) -> int:
    """连接器统一 CLI 入口。返回退出码。"""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--limit", type=int, default=default_limit, help=f"最多拉取数量（默认 {default_limit}）"
    )
    parser.add_argument("--resume", action="store_true", help="从断点续传")
    parser.add_argument("--dry-run", action="store_true", help="只拉取不入库")
    parser.add_argument(
        "--sqlite", type=Path, help="用 sqlite 文件库（本地调试，默认走 .env 的 DATABASE_URL）"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()

    # DB
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        storage = InMemoryRawStorage()  # sqlite 调试模式用内存存储
    else:
        from ingest.db import get_sessionmaker

        SessionLocal = get_sessionmaker()
        storage = MinioRawStorage(settings)

    connector = connector_cls(settings=settings)
    session = SessionLocal()
    try:
        stats = connector.run(
            session, storage, limit=args.limit, resume=args.resume, dry_run=args.dry_run
        )
        print(
            f"[{connector.source}] fetched={stats.fetched} "
            f"ingested={stats.ingested} deduped={stats.deduped} skipped={stats.skipped} "
            f"cursor={stats.last_cursor}"
        )
    except Exception:
        logger = logging.getLogger(connector_cls.__name__)
        logger.exception("连接器运行失败")
        return 1
    finally:
        session.close()
    return 0


__all__ = ["run_cli"]

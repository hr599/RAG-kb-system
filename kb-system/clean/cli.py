"""清洗 CLI 入口（镜像 parse/cli.py 风格，C5）。

用法：
    # 清洗单文档
    python -m clean.cli --doc-id <UUID>

    # 批量清洗某来源已解析文档
    python -m clean.cli --source cninfo --limit 100

    # 清洗所有已解析未清洗文档
    python -m clean.cli --batch --limit 2000

    # 本地 sqlite 调试（内存存储 mock）
    python -m clean.cli --doc-id <UUID> --sqlite test.db

幂等：靠 documents.cleaning_flags 的 FLAG_CLEANED 位 + cleaning_discards 记录，
重跑自动跳过已清洗/已丢弃文档（clean_document 内部保证）。
"""

from __future__ import annotations

import argparse
import logging
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine, select
from sqlalchemy.orm import Session, sessionmaker

from clean import rules
from clean.pipeline import clean_document
from ingest.config import get_settings
from ingest.models import Base, Document

logger = logging.getLogger(__name__)

# 清洗作用于已解析（含下游）状态的文档
_CLEANABLE_STATUS = ("parsed", "chunked", "indexed")


def get_uncleaned_doc_ids(
    session: Session, source: str | None = None, limit: int | None = None
) -> list[UUID]:
    """查询待清洗文档：状态可清洗且 FLAG_CLEANED 未置位。

    已丢弃（cleaning_discards 有记录但 cleaning_flags=0）的会被选出，但 clean_document
    内部 guard 会跳过——多查无害，不重复处理。
    """
    stmt = (
        select(Document.doc_id)
        .where(Document.status.in_(_CLEANABLE_STATUS))
        .where(Document.cleaning_flags.op("&")(rules.FLAG_CLEANED) == 0)
    )
    if source:
        stmt = stmt.where(Document.source == source)
    if limit:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


def _setup_db_and_storage(args):  # type: ignore[no-untyped-def]
    settings = get_settings()
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        from clean.pipeline import InMemoryParsedStorage

        storage = InMemoryParsedStorage()
    else:
        from ingest.db import get_sessionmaker
        from parse.storage import MinioParsedStorage

        SessionLocal = get_sessionmaker()
        storage = MinioParsedStorage(settings)
    return SessionLocal, storage


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2 清洗 CLI（文档级规则，B 点）")
    parser.add_argument("--doc-id", type=UUID, help="清洗单个文档")
    parser.add_argument("--batch", action="store_true", help="批量清洗所有待清洗文档")
    parser.add_argument("--source", type=str, help="按来源过滤")
    parser.add_argument("--limit", type=int, default=1000, help="批量最多处理数（默认 1000）")
    parser.add_argument("--sqlite", type=Path, help="用 sqlite 文件库（本地调试）")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")

    if not args.doc_id and not args.batch and not args.source:
        parser.error("必须指定 --doc-id 或 --batch 或 --source")

    SessionLocal, storage = _setup_db_and_storage(args)
    session = SessionLocal()
    try:
        if args.doc_id:
            doc_ids = [args.doc_id]
        else:
            doc_ids = get_uncleaned_doc_ids(session, source=args.source, limit=args.limit)

        if not doc_ids:
            print("无待清洗文档")
            return 0

        cleaned = discarded = skipped = 0
        discard_reasons: Counter[str] = Counter()
        for doc_id in doc_ids:
            r = clean_document(session=session, storage=storage, doc_id=doc_id)
            session.commit()
            if r.discarded:
                discarded += 1
                discard_reasons[r.discard_reason or "unknown"] += 1
            elif r.cleaned or (r.cleaning_flags & rules.FLAG_CLEANED):
                cleaned += 1
            else:
                skipped += 1

        print(
            f"清洗完成: total={len(doc_ids)} cleaned={cleaned} "
            f"discarded={discarded} skipped={skipped}"
        )
        if discard_reasons:
            print(f"丢弃分类: {dict(discard_reasons)}")
        return 0
    except Exception:
        logger.exception("清洗运行失败")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())

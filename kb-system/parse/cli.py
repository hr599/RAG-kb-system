"""解析 CLI 入口(照 ingest/connectors/cli_util.py 风格)。

用法:
    # 单文档解析(连云 GPU,真实跑)
    python -m parse.cli --doc-id <UUID>

    # 批量解析某来源的待解析文档
    python -m parse.cli --source cninfo --limit 20

    # 解析所有待解析文档(status=ingested)
    python -m parse.cli --batch --limit 50

    # 仅路由判定(不实际解析,看路由分布)
    python -m parse.cli --batch --route-only --limit 100

    # 本地 sqlite 调试(不连 PG/MinIO,内存 mock)
    python -m parse.cli --doc-id <UUID> --sqlite test.db
"""

from __future__ import annotations

import argparse
import logging
from collections.abc import Sequence
from pathlib import Path
from uuid import UUID

from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from ingest.config import get_settings
from ingest.models import Base, Document
from parse.core import get_ingested_doc_ids, parse_one
from parse.parsers import Parser
from parse.router import ParseRoute, route_document
from parse.runner import run_parse_batch
from parse.storage import InMemoryParsedStorage, MinioParsedStorage, ParsedStorage

logger = logging.getLogger(__name__)


def _build_parser_map(settings) -> dict[ParseRoute, Parser]:  # type: ignore[no-untyped-def]
    """构建路由→解析器映射。

    FAST:本机 CPU(PyMuPDF 提取文本层),数字原生 PDF 秒级完成
    VLM:云 GPU(MinerU),扫描件/复杂版面走此路
    """
    from parse.parsers.direct import DirectParser
    from parse.parsers.fast import FastParser
    from parse.parsers.native import NativeParser
    from parse.parsers.vlm import VlmParser

    fast = FastParser()
    vlm = VlmParser(
        ssh_host=settings.parse_ssh_host,
        remote_workdir=settings.parse_remote_workdir,
        timeout_sec=settings.parse_doc_timeout_sec,
    )
    direct = DirectParser()
    native = NativeParser()
    return {
        ParseRoute.FAST: fast,
        ParseRoute.VLM: vlm,
        ParseRoute.DIRECT: direct,
        ParseRoute.NATIVE: native,
    }


def _setup_db_and_storage(args):  # type: ignore[no-untyped-def]
    """根据 --sqlite 决定 DB + 存储实现。"""
    settings = get_settings()
    if args.sqlite:
        engine = create_engine(f"sqlite:///{args.sqlite}", future=True)
        Base.metadata.create_all(engine)
        SessionLocal = sessionmaker(bind=engine, expire_on_commit=False, future=True)
        storage: ParsedStorage = InMemoryParsedStorage()
    else:
        from ingest.db import get_sessionmaker

        SessionLocal = get_sessionmaker()
        storage = MinioParsedStorage(settings)
    return SessionLocal, storage, settings


def _route_only_check(session, doc_ids: list[UUID], storage) -> int:  # type: ignore[no-untyped-def]
    """仅路由判定,打印分布,不实际解析。

    PDF 需读原始字节做文本层检测(fast vs VLM),从 storage(raw 桶)取。
    """
    from collections import Counter

    from ingest.storage import raw_object_key

    counts: Counter[str] = Counter()
    no_raw = 0
    for doc_id in doc_ids:
        doc = session.get(Document, doc_id)
        if doc is None:
            continue
        ext = _infer_ext(doc)
        # PDF 需要 content_sample 做文本层检测
        content_sample = None
        if ext == "pdf" and hasattr(storage, "read_raw_by_key"):
            raw_key = raw_object_key(doc.source, doc.sha256, ext)
            content_sample = storage.read_raw_by_key(raw_key)
        elif ext == "pdf" and hasattr(storage, "read_raw"):
            content_sample = storage.read_raw(doc_id)
        if ext == "pdf" and content_sample is None:
            no_raw += 1
        route = route_document(
            ext=ext, mime=doc.mime, content_sample=content_sample, source=doc.source
        )
        counts[str(route)] += 1
    print("=== 路由分布 ===")
    for route, n in counts.most_common():
        print(f"  {route}: {n}")
    print(f"  合计: {sum(counts.values())}")
    if no_raw:
        print(f"  (其中 {no_raw} 份 PDF 未能读 raw,保守判 VLM)")
    return 0


def _infer_ext(doc: Document) -> str:
    """与 parse.core._ext_from_mime 一致的 ext 推断。"""
    if doc.mime:
        mime_map = {"application/pdf": "pdf", "message/rfc822": "eml", "text/html": "html"}
        if doc.mime in mime_map:
            return mime_map[doc.mime]
    if doc.uri:
        tail = doc.uri.rsplit(".", 1)
        if len(tail) == 2 and tail[1]:
            return tail[1].lower()
    if doc.source == "office_synth":
        return "docx"
    return "bin"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="M2 解析 CLI(SSH 驱动云 GPU 跑 MinerU)")
    parser.add_argument("--doc-id", type=UUID, help="解析单个文档(指定 doc_id)")
    parser.add_argument("--batch", action="store_true", help="批量解析所有 status=ingested 文档")
    parser.add_argument("--source", type=str, help="按来源过滤(如 cninfo / arxiv)")
    parser.add_argument("--limit", type=int, default=20, help="批量模式最多处理数量(默认 20)")
    parser.add_argument("--route-only", action="store_true", help="仅判定路由分布,不实际解析")
    parser.add_argument(
        "--sqlite", type=Path, help="用 sqlite 文件库(本地调试,默认走 .env 的 DATABASE_URL)"
    )
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = get_settings()

    if not args.doc_id and not args.batch:
        parser.error("必须指定 --doc-id 或 --batch")

    SessionLocal, storage, settings = _setup_db_and_storage(args)
    session = SessionLocal()

    try:
        # 确定待解析 doc_ids
        if args.doc_id:
            doc_ids = [args.doc_id]
        else:
            doc_ids = get_ingested_doc_ids(session, source=args.source, limit=args.limit)

        if not doc_ids:
            print("无待解析文档")
            return 0

        # 仅路由判定
        if args.route_only:
            return _route_only_check(session, doc_ids, storage)

        # 实际解析
        parser_map = _build_parser_map(settings)
        if args.doc_id:
            # 单文档模式
            result = parse_one(
                session=session, storage=storage, doc_id=args.doc_id, parser_map=parser_map
            )
            session.commit()
            status = "parsed" if result.parsed else "failed" if result.failed else "skipped"
            print(
                f"doc_id={args.doc_id} → {status} route={result.route} error={result.error_class}"
            )
            return 0 if (result.parsed or result.skipped) else 1
        else:
            # 批量模式
            stats = run_parse_batch(
                session=session,
                storage=storage,
                doc_ids=doc_ids,
                parser_map=parser_map,
                max_failure_rate=settings.parse_max_failure_rate,
            )
            print(
                f"批量解析完成: total={stats.total} parsed={stats.parsed} "
                f"failed={stats.failed} skipped={stats.skipped} "
                f"failure_rate={stats.failure_rate:.1%} paused={stats.paused}"
            )
            if stats.error_classes:
                print(f"失败分类: {stats.error_classes}")
            return 0 if not stats.paused else 2
    except Exception:
        logger.exception("解析运行失败")
        return 1
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())

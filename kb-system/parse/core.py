"""解析核心逻辑(v2 §3,设计文档 §4)。

parse_one() = 单文档解析的原子单元:
    1. 查 Document(status 非 ingested/failed 则跳过,幂等)
    2. 从 raw 桶取原始字节 → route_document 判定路由
    3. 选对应 Parser 执行解析
    4. 成功:写 content.md + blocks.json + assets → status=parsed
    5. 失败:status=failed + 插 ParseFailure(error_class 分类)

调用方负责 commit(对齐 ingest_one / clean_document 风格)。

路由与解析器的映射由调用方通过 parser_map 注入:
    {ParseRoute.VLM: VlmParser(...), ParseRoute.FAST: FastParser(...), ...}
    未提供的路由对应 Parser 缺失 → ParseError(unknown, "路由 X 暂未实现")。
本轮只注入 VLM;fast/native/mail/direct 缺失时会触发"暂未实现"失败分支,
    保证骨架完整、可测,且失败件有错误分类(M2 DoD)。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import UTC
from uuid import UUID

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.models import Document, ParseFailure
from ingest.storage import raw_object_key
from parse.parsers import ParseError, Parser
from parse.router import ParseRoute, route_document
from parse.storage import ParsedStorage

logger = logging.getLogger(__name__)


@dataclass
class ParseResult:
    """parse_one 的返回。"""

    doc_id: UUID
    parsed: bool = False  # 是否成功到 parsed
    skipped: bool = False  # 是否因状态跳过(已 parsed/非 ingested 且非 failed)
    route: ParseRoute | None = None
    failed: bool = False
    error_class: str | None = None


def _select_parser(route: ParseRoute, parser_map: dict[ParseRoute, Parser]) -> Parser:
    """按路由选解析器,缺失则抛 ParseError(unknown,暂未实现)。"""
    parser = parser_map.get(route)
    if parser is None:
        raise ParseError("unknown", f"路由 {route} 暂未实现解析器")
    return parser


def parse_one(
    *,
    session: Session,
    storage: ParsedStorage,
    doc_id: UUID,
    parser_map: dict[ParseRoute, Parser],
) -> ParseResult:
    """解析单个文档。

    Args:
        session: SQLAlchemy Session(调用方负责 commit/rollback)。
        storage: 解析层存储(ParsedStorage;读 raw + 写 parsed)。
        doc_id: 文档 ID。
        parser_map: 路由→解析器映射(调用方注入,如 {VLM: VlmParser(...)})。

    Returns:
        ParseResult:parsed/skipped/failed 三态。
    """
    result = ParseResult(doc_id=doc_id)

    doc = session.get(Document, doc_id)
    if doc is None:
        logger.warning("parse_one: doc_id=%s 不存在", doc_id)
        result.skipped = True
        return result

    # 幂等:已 parsed/chunked/indexed 跳过;failed 允许重试
    if doc.status in ("parsed", "chunked", "indexed"):
        logger.debug("parse_one: doc_id=%s status=%s,跳过", doc_id, doc.status)
        result.skipped = True
        return result

    # 取原始字节(从 raw 桶)。MinioParsedStorage 用 read_raw_by_key;内存实现用 read_raw
    raw_key = raw_object_key(doc.source, doc.sha256, _ext_from_mime(doc))
    raw_bytes = _read_raw(storage, raw_key, doc_id)
    if raw_bytes is None:
        # 原始对象缺失 → 失败
        _record_failure(session, doc, "corrupted", f"raw 桶未找到原始对象 key={raw_key}")
        result.failed = True
        result.error_class = "corrupted"
        logger.error("parse_one: doc_id=%s 原始对象缺失 key=%s", doc_id, raw_key)
        return result

    # 路由判定
    route = route_document(
        ext=_ext_from_mime(doc), mime=doc.mime, content_sample=raw_bytes, source=doc.source
    )
    result.route = route
    logger.info("parse_one: doc_id=%s route=%s ext=%s", doc_id, route, _ext_from_mime(doc))

    # 解析
    try:
        parser = _select_parser(route, parser_map)
        output = parser.parse(doc_id, raw_bytes, _ext_from_mime(doc))
    except ParseError as e:
        _record_failure(session, doc, e.error_class, e.message)
        result.failed = True
        result.error_class = e.error_class
        logger.warning("parse_one: doc_id=%s 解析失败 %s", doc_id, e)
        return result
    except TimeoutError as e:
        _record_failure(session, doc, "timeout", str(e))
        result.failed = True
        result.error_class = "timeout"
        logger.warning("parse_one: doc_id=%s 超时", doc_id)
        return result
    except Exception as e:  # noqa: BLE001 - 未预期错误统一记 unknown
        _record_failure(session, doc, "unknown", f"{type(e).__name__}: {e}")
        result.failed = True
        result.error_class = "unknown"
        logger.exception("parse_one: doc_id=%s 未预期错误", doc_id)
        return result

    # 成功:写解析产出 + status=parsed
    storage.write_content_md(doc_id, output.content_md)
    if output.blocks:
        storage.write_blocks(doc_id, output.blocks)
    for name, asset_bytes in output.assets.items():
        storage.write_asset(doc_id, name, asset_bytes)

    doc.status = "parsed"
    result.parsed = True
    logger.info("parse_one: doc_id=%s 解析成功 route=%s", doc_id, route)
    return result


def _ext_from_mime(doc: Document) -> str:
    """从 Document 取 ext。优先用 mime 推断,否则用 uri 后缀,兜底 'bin'。"""
    # Document 没存 ext 字段,从 mime 或 uri 推断
    if doc.mime:
        # 简单映射常见 mime → ext
        mime_map = {
            "application/pdf": "pdf",
            "message/rfc822": "eml",
            "text/html": "html",
        }
        if doc.mime in mime_map:
            return mime_map[doc.mime]
    if doc.uri:
        # uri 后缀兜底
        tail = doc.uri.rsplit(".", 1)
        if len(tail) == 2 and tail[1]:
            return tail[1].lower()
    # source 启发:office_synth 的 doc 默认 docx
    if doc.source == "office_synth":
        return "docx"
    return "bin"


def _read_raw(storage: ParsedStorage, raw_key: str, doc_id: UUID) -> bytes | None:
    """从 raw 桶读原始字节。兼容 Minio(按 key)和内存(按 doc_id)两种实现。"""
    # MinioParsedStorage 提供 read_raw_by_key;InMemoryParsedStorage 提供 read_raw(doc_id)
    if hasattr(storage, "read_raw_by_key"):
        return storage.read_raw_by_key(raw_key)  # type: ignore[no-any-return]
    # 内存实现:测试用 set_raw(doc_id) 造数据
    return storage.read_raw(doc_id)  # type: ignore[no-any-return]


def _record_failure(session: Session, doc: Document, error_class: str, error_msg: str) -> None:
    """记录解析失败到 parse_failures 表。

    若已有记录则更新 last_failed_at + retry_count(重试场景);否则新建。
    """
    existing = session.get(ParseFailure, doc.doc_id)
    if existing is not None:
        existing.retry_count += 1
        existing.last_failed_at = func_now()
        if error_msg:
            existing.error_msg = error_msg
        existing.error_class = error_class
    else:
        session.add(
            ParseFailure(
                doc_id=doc.doc_id,
                error_class=error_class,
                error_msg=error_msg,
            )
        )
    doc.status = "failed"


def func_now():  # type: ignore[no-untyped-def]
    """datetime.now(UTC),避免模块级导入循环。"""
    from datetime import datetime

    return datetime.now(UTC)


def get_ingested_doc_ids(
    session: Session, source: str | None = None, limit: int | None = None
) -> list[UUID]:
    """查询待解析文档(status=ingested),供批处理 runner 用。

    Args:
        source: 按来源过滤(如 "cninfo"),None 表示全部。
        limit: 最多返回多少个。
    """
    stmt = select(Document.doc_id).where(Document.status == "ingested")
    if source:
        stmt = stmt.where(Document.source == source)
    if limit:
        stmt = stmt.limit(limit)
    return list(session.scalars(stmt))


__all__ = ["ParseResult", "get_ingested_doc_ids", "parse_one"]

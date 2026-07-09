"""清洗管线编排（串接 rules + 丢弃判定 + 标志位记录）。

clean_document(doc_id) 是主入口：
    1. 读 parsed/{doc_id}/content.md
    2. 依次跑 rules（去页眉页脚→去乱码→规整标题→去重复段落→繁简归一）
    3. 规则4 判定：清洗后过短 → 丢弃（写 cleaning_discards）
    4. 覆盖写回 content.md
    5. documents.cleaning_flags 置位
    返回 CleanResult

幂等：cleaning_flags 非 0 表示已清洗，重跑直接跳过。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from sqlalchemy.orm import Session

from clean import rules
from ingest.models import CleaningDiscard, Document

logger = logging.getLogger(__name__)


@runtime_checkable
class ParsedStorage(Protocol):
    """解析层存储协议（读写 parsed/{doc_id}/content.md）。"""

    def read_content_md(self, doc_id: UUID) -> str:
        """读取 content.md 全文。"""
        ...

    def write_content_md(self, doc_id: UUID, content: str) -> None:
        """覆盖写回 content.md。"""
        ...


class InMemoryParsedStorage:
    """内存实现，供单测使用。"""

    def __init__(self) -> None:
        self._docs: dict[UUID, str] = {}

    def set(self, doc_id: UUID, content: str) -> None:
        self._docs[doc_id] = content

    def read_content_md(self, doc_id: UUID) -> str:
        return self._docs.get(doc_id, "")

    def write_content_md(self, doc_id: UUID, content: str) -> None:
        self._docs[doc_id] = content


@dataclass
class CleanResult:
    """clean_document 的返回。"""

    doc_id: UUID
    cleaned: bool = False  # 是否实际清洗
    discarded: bool = False  # 是否被丢弃
    discard_reason: str | None = None
    cleaning_flags: int = 0  # 置位的标志位
    removed_lines: int = 0
    rule_stats: list[rules.RuleStats] = field(default_factory=list)


def clean_document(
    *,
    session: Session,
    storage: ParsedStorage,
    doc_id: UUID,
    min_chars: int = rules.MIN_CONTENT_CHARS,
) -> CleanResult:
    """清洗单个文档（解析后、chunking 前，B 点）。

    Args:
        session: DB session（调用方负责 commit）
        storage: 解析层存储（读写 content.md）
        doc_id: 文档 ID
        min_chars: 规则4 过短阈值

    Returns:
        CleanResult
    """
    result = CleanResult(doc_id=doc_id)

    doc = session.get(Document, doc_id)
    if doc is None:
        logger.warning("clean_document: doc_id=%s 不存在", doc_id)
        return result

    # 幂等：已清洗则跳过
    if doc.cleaning_flags != 0:
        logger.debug("clean_document: doc_id=%s 已清洗(flags=%d)，跳过", doc_id, doc.cleaning_flags)
        result.cleaning_flags = doc.cleaning_flags
        return result

    # 读取 content.md
    md = storage.read_content_md(doc_id)
    if not md:
        # 无 content.md（未解析或解析失败），记录为空文档丢弃
        result.discarded = True
        result.discard_reason = "empty"
        session.add(
            CleaningDiscard(doc_id=doc_id, discard_reason="empty", detail="content.md 为空或不存在")
        )
        logger.info("clean_document: doc_id=%s 内容为空，丢弃", doc_id)
        return result

    # 依次跑文档级规则（顺序：去页眉→去乱码→规整标题→去重复段→繁简）
    rule_fns = [
        rules.remove_header_footer,
        rules.remove_garbled_chars,
        rules.normalize_headings,
        rules.remove_duplicate_paragraphs,
        rules.traditional_to_simplified,
    ]

    flags = 0
    for rule_fn in rule_fns:
        md, stats = rule_fn(md)
        result.rule_stats.append(stats)
        if stats.changed:
            result.cleaned = True
            flags |= stats.flag
            result.removed_lines += stats.removed_lines

    # 规则4：清洗后过短判定（整文档丢弃）
    if rules.is_too_short(md, min_chars=min_chars):
        result.discarded = True
        result.discard_reason = "too_short"
        result.cleaning_flags = flags
        session.add(
            CleaningDiscard(
                doc_id=doc_id,
                discard_reason="too_short",
                detail=f"清洗后正文 < {min_chars} 字符",
            )
        )
        # 仍写回清洗后的内容（即使丢弃，保留清洗痕迹），但不置 cleaning_flags
        # （cleaning_flags=0 + cleaning_discards 记录表示"清洗后丢弃"）
        storage.write_content_md(doc_id, md)
        logger.info("clean_document: doc_id=%s 清洗后过短，丢弃", doc_id)
        return result

    # 正常完成：写回 + 置标志位
    storage.write_content_md(doc_id, md)
    doc.cleaning_flags = flags
    result.cleaning_flags = flags
    logger.info(
        "clean_document: doc_id=%s 清洗完成 flags=%d removed_lines=%d",
        doc_id,
        flags,
        result.removed_lines,
    )
    return result


def is_cleaned(session: Session, doc_id: UUID) -> bool:
    """查询某文档是否已清洗（cleaning_flags 非 0 或在 cleaning_discards 中）。"""
    doc = session.get(Document, doc_id)
    if doc and doc.cleaning_flags != 0:
        return True
    discard = session.get(CleaningDiscard, doc_id)
    return discard is not None


__all__ = ["CleanResult", "InMemoryParsedStorage", "ParsedStorage", "clean_document", "is_cleaned"]

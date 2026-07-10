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


# 来源分档（C2/C4）：代码类只做最小清洗；公式类不做 NFKC/繁简
_CODE_SOURCES = {"github"}
_FORMULA_SOURCES = {"arxiv"}


def _rules_for_source(source: str) -> list:  # type: ignore[type-arg]
    """按来源返回规则函数列表（C2）。

    统一顺序：去页眉→去页码→去乱码→规整标题→去重复段→繁简；按来源裁剪/调参。
    """
    if source in _CODE_SOURCES:
        # 代码：仅去控制字符，不折全角、不压空白（缩进敏感，保 grep 精确匹配与代码原貌）；
        # 不去页眉页脚/段落去重（代码合法重复、缩进敏感）
        return [
            lambda md: rules.remove_garbled_chars(
                md, normalize_fullwidth=False, squeeze_whitespace=False
            )
        ]
    if source in _FORMULA_SOURCES:
        # 公式：不折全角（保 math 符号/上下标）、不繁简；保留结构类规则
        return [
            rules.remove_header_footer,
            rules.remove_page_furniture,
            lambda md: rules.remove_garbled_chars(md, normalize_fullwidth=False),
            rules.normalize_headings,
            rules.remove_duplicate_paragraphs,
        ]
    # 中文默认：全量（折全角 alnum + 繁简有益；中文标点保全角）
    return [
        rules.remove_header_footer,
        rules.remove_page_furniture,
        rules.remove_garbled_chars,
        rules.normalize_headings,
        rules.remove_duplicate_paragraphs,
        rules.traditional_to_simplified,
    ]


def _min_chars_for_source(source: str, default: int) -> int:
    """按来源返回过短阈值（C4）：代码短文件合法，阈值放宽到 1（仅挡真空文件）。"""
    if source in _CODE_SOURCES:
        return 1
    return default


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

    # 幂等：已清洗（FLAG_CLEANED 置位）或已丢弃（cleaning_discards 有记录）则跳过。
    # 注意：不能用 cleaning_flags != 0 判定——normalize_headings/去重复段/繁简的 flag=0，
    # "清洗后无规则命中"的干净文档会一直被当作未清洗（C1 修复）。
    if doc.cleaning_flags & rules.FLAG_CLEANED or session.get(CleaningDiscard, doc_id) is not None:
        logger.debug("clean_document: doc_id=%s 已清洗，跳过", doc_id)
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

    # 按来源选规则集与阈值（C2/C4）：
    #   代码(github)：只去控制字符，不 NFKC/不繁简/不动结构（保 grep 精确匹配与代码原貌）
    #   公式(arxiv)：不 NFKC（保 math-italic/上下标）、不繁简；保留结构类规则
    #   中文(cninfo/office_synth 等)：全量（NFKC 全角→半角、繁→简有益）
    rule_fns = _rules_for_source(doc.source)
    eff_min_chars = _min_chars_for_source(doc.source, min_chars)

    flags = 0
    for rule_fn in rule_fns:
        md, stats = rule_fn(md)
        result.rule_stats.append(stats)
        if stats.changed:
            result.cleaned = True
            flags |= stats.flag
            result.removed_lines += stats.removed_lines

    # 规则4：清洗后过短判定（整文档丢弃）
    if rules.is_too_short(md, min_chars=eff_min_chars):
        result.discarded = True
        result.discard_reason = "too_short"
        result.cleaning_flags = flags
        session.add(
            CleaningDiscard(
                doc_id=doc_id,
                discard_reason="too_short",
                detail=f"清洗后正文 < {eff_min_chars} 字符",
            )
        )
        # 仍写回清洗后的内容（即使丢弃，保留清洗痕迹）；幂等靠 cleaning_discards 记录
        storage.write_content_md(doc_id, md)
        logger.info("clean_document: doc_id=%s 清洗后过短，丢弃", doc_id)
        return result

    # 正常完成：写回 + 置标志位（含 FLAG_CLEANED，无条件标记已清洗，C1）
    storage.write_content_md(doc_id, md)
    flags |= rules.FLAG_CLEANED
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

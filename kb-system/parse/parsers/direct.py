"""direct path 解析器 —— 纯文本/代码/markdown 直接透传(零开销)。

适用于 txt/md/py/js/json/yaml/html 等已是文本格式的文件。
不需要任何外部依赖或 GPU。
"""

from __future__ import annotations

import logging
from uuid import UUID

from parse.parsers import ParsedOutput, ParseError
from parse.router import ParseRoute

logger = logging.getLogger(__name__)

_TEXT_ENCODINGS = ["utf-8", "gbk", "gb2312", "latin-1"]


class DirectParser:
    """direct path：原文透传为 content_md。"""

    route = ParseRoute.DIRECT

    def parse(self, doc_id: UUID, raw_bytes: bytes, ext: str) -> ParsedOutput:
        for enc in _TEXT_ENCODINGS:
            try:
                text = raw_bytes.decode(enc)
                break
            except (UnicodeDecodeError, LookupError):
                continue
        else:
            raise ParseError("corrupted", f"无法解码文本文件(尝试了 {_TEXT_ENCODINGS})")

        if not text.strip():
            raise ParseError("corrupted", "文件内容为空")

        logger.info("DirectParser: doc_id=%s ext=%s chars=%d", doc_id, ext, len(text))
        return ParsedOutput(content_md=text)


__all__ = ["DirectParser"]

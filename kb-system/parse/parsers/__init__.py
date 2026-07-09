"""解析器协议 + 输出数据类。

每条路由路径(fast/native/mail/direct/vlm)实现为同协议的 Parser。
本轮 VLM path 落地(parse/parsers/vlm.py),其余路径后续补。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable
from uuid import UUID

from parse.router import ParseRoute


@dataclass
class ParsedOutput:
    """单文档解析产出(对应 MinIO parsed/{doc_id}/)。

    content_md: 解析后的 markdown 正文(grep 文件树基础 + chunking 输入)。
    blocks: 版面块级 JSON(bbox/type/页码,引用溯源定位)。
    assets: 提取的图片/表格截图 {name: bytes}(VLM path 产出,其他路径通常空)。
    """

    content_md: str
    blocks: dict = field(default_factory=dict)
    assets: dict[str, bytes] = field(default_factory=dict)


@runtime_checkable
class Parser(Protocol):
    """解析器协议。每条路径实现此协议,被 parse.core.parse_one 调用。"""

    route: ParseRoute

    def parse(self, doc_id: UUID, raw_bytes: bytes, ext: str) -> ParsedOutput:
        """解析单个文档。

        Args:
            doc_id: 文档 ID(日志/远端路径用)。
            raw_bytes: 原始文档字节(从 raw 桶取)。
            ext: 扩展名(路由已判过,这里供具体解析器参考,如 lang 标注)。

        Returns:
            ParsedOutput

        Raises:
            ParseError: 解析失败(携带 error_class 分类)。
        """
        ...


class ParseError(Exception):
    """解析失败异常,携带错误分类(parse_failures.error_class 枚举)。

    error_class 取值:encrypted_pdf / corrupted / oversized / timeout / unknown。
    """

    def __init__(self, error_class: str, message: str = "") -> None:
        self.error_class = error_class
        self.message = message
        super().__init__(f"[{error_class}] {message}" if message else error_class)


__all__ = ["ParseError", "ParsedOutput", "Parser"]

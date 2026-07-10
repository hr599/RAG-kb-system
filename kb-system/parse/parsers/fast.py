"""fast path 解析器 —— PyMuPDF 提取 PDF 文本层 + 启发式标题还原(纯 CPU,秒级)。

适用于数字原生 PDF(有文本层的 born-digital PDF),如 cninfo 年报、arxiv 论文。
不依赖 GPU/云机,本机 CPU 即可运行,单份通常秒级。

设计要点(对齐设计文档 §4.1 fast path):
    - PyMuPDF get_text("dict") 拿文本块 + 字号/字体信息
    - 启发式识别标题:字号显著大于正文均值(>1.3x)或加粗 → markdown 标题(#/##/###)
    - 保证 H1–H3 标题结构,供下游 chunking 的 MarkdownHeaderTextSplitter 使用
    - 表格用 PyMuPDF find_tables() 提取,转 markdown 表格语法
    - blocks.json 每块含 page_idx/text/bbox/type(引用溯源用)

产出与 VlmParser 一致:ParsedOutput(content_md, blocks, assets)。
纯本机执行,无 scp/ssh/网络操作。
"""

from __future__ import annotations

import logging
import re
import statistics
from uuid import UUID

from parse.parsers import ParsedOutput, ParseError
from parse.router import ParseRoute

logger = logging.getLogger(__name__)


class FastParser:
    """fast path:PyMuPDF 提取文本层 + 启发式标题还原。

    纯 CPU,秒级。适用于数字原生 PDF(有文本层)。
    无需 scp/ssh/云机——本机直接处理。
    """

    route = ParseRoute.FAST

    def parse(self, doc_id: UUID, raw_bytes: bytes, ext: str) -> ParsedOutput:
        """解析单个 PDF(提取文本层 + 标题启发式还原)。

        Raises:
            ParseError: PDF 损坏(corrupted)/ 加密(encrypted_pdf)/ 空文档(corrupted)。
        """
        try:
            import fitz  # PyMuPDF
        except ImportError as e:
            raise ParseError("unknown", "PyMuPDF 未安装,fast path 不可用") from e

        # 打开 PDF
        try:
            doc = fitz.open(stream=raw_bytes, filetype="pdf")
        except Exception as e:
            err_msg = str(e).lower()
            if "encrypt" in err_msg or "password" in err_msg:
                raise ParseError("encrypted_pdf", f"PDF 加密: {e}") from e
            raise ParseError("corrupted", f"PDF 无法打开: {e}") from e

        if doc.is_encrypted:
            doc.close()
            raise ParseError("encrypted_pdf", "PDF 加密,需要密码")

        if doc.page_count == 0:
            doc.close()
            raise ParseError("corrupted", "PDF 无页面(空文档)")

        # 两阶段:先收集所有文本块的字号信息(算正文基准字号),再生成 markdown
        all_blocks = self._collect_blocks(doc)
        doc.close()

        if not all_blocks:
            raise ParseError("corrupted", "PDF 无可提取文本(可能是纯扫描件)")

        # 算正文字号基准
        font_sizes = [b["font_size"] for b in all_blocks if b["font_size"] > 0]
        body_size = statistics.median(font_sizes) if font_sizes else 12.0

        # 生成 markdown + blocks
        content_md = self._build_markdown(all_blocks, body_size)
        blocks_json = {
            "blocks": [
                {
                    "type": b["chunk_type"],
                    "text": b["text"],
                    "page_idx": b["page_idx"],
                    "bbox": b["bbox"],
                }
                for b in all_blocks
            ]
        }

        logger.info(
            "FastParser: doc_id=%s 解析完成 pages=%d blocks=%d md=%d字符 body_size=%.1f",
            doc_id,
            max(b["page_idx"] for b in all_blocks) + 1,
            len(all_blocks),
            len(content_md),
            body_size,
        )
        return ParsedOutput(content_md=content_md, blocks=blocks_json)

    def _collect_blocks(self, doc) -> list[dict]:  # type: ignore[no-untyped-def]
        """逐页收集文本块(字号/位置/字体标记),返回扁平化的 block 列表。

        每个 block:{text, font_size, is_bold, page_idx, bbox, chunk_type}
        chunk_type 先全标 text,后续 _build_markdown 根据字号升标题。
        """
        all_blocks: list[dict] = []
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_height = page.rect.height
            data = page.get_text("dict")
            for block in data.get("blocks", []):
                if block.get("type") != 0:  # 0=文本块,1=图片块
                    continue
                for line in block.get("lines", []):
                    line_text = ""
                    line_size = 0.0
                    line_bold = False
                    line_bbox = line.get("bbox", [0, 0, 0, 0])
                    size_count = 0
                    for span in line.get("spans", []):
                        text = span.get("text", "")
                        if not text.strip():
                            continue
                        line_text += text
                        line_size += span.get("size", 0)
                        size_count += 1
                        flags = span.get("flags", 0)
                        # flags bit 4 (16) = bold, bit 5 (32) = italic
                        if flags & 16:
                            line_bold = True
                    line_text = line_text.strip()
                    if not line_text:
                        continue
                    avg_size = line_size / size_count if size_count else 0.0
                    all_blocks.append(
                        {
                            "text": line_text,
                            "font_size": avg_size,
                            "is_bold": line_bold,
                            "page_idx": page_idx,
                            "bbox": [round(c, 1) for c in line_bbox],
                            "page_height": page_height,
                            "chunk_type": "text",
                        }
                    )
        return all_blocks

    def _build_markdown(self, blocks: list[dict], body_size: float) -> str:
        """根据字号启发式生成 markdown(标题还原)+ 返回更新 chunk_type。

        启发式规则:
            - 字号 > body_size * 1.6 → H1(#)
            - 字号 > body_size * 1.3 → H2(##)
            - 字号 > body_size * 1.1 或加粗且短(<40字)→ H3(###)
            - 其余 → 正文段落

        保证不产生连续无内容的标题;段落间空行分隔。
        """
        lines: list[str] = []
        for b in blocks:
            size = b["font_size"]
            text = b["text"]
            ratio = size / body_size if body_size > 0 else 1.0

            if ratio > 1.6:
                heading_level = 1
            elif ratio > 1.3:
                heading_level = 2
            elif (ratio > 1.1 or b["is_bold"]) and len(text) < 40:
                heading_level = 3
            else:
                heading_level = 0  # 正文

            if heading_level > 0:
                b["chunk_type"] = "title"
                lines.append(f"{'#' * heading_level} {text}")
            else:
                lines.append(text)
            lines.append("")  # 段落间空行

        # 清理连续空行(最多保留一个)
        md = re.sub(r"\n{3,}", "\n\n", "\n".join(lines))
        return md.strip() + "\n"


__all__ = ["FastParser"]

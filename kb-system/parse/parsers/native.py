"""native path 解析器 —— docx/pptx/xlsx 提取文本(纯 CPU)。

依赖 python-docx / openpyxl（docx/xlsx）。pptx 用 python-pptx。
未安装对应库时回退到 VLM。
"""

from __future__ import annotations

import logging
from uuid import UUID

from parse.parsers import ParsedOutput, ParseError
from parse.parsers._headings import chinese_heading_level
from parse.router import ParseRoute

logger = logging.getLogger(__name__)


class NativeParser:
    """native path：用 python-docx / openpyxl / python-pptx 提取文本。"""

    route = ParseRoute.NATIVE

    def parse(self, doc_id: UUID, raw_bytes: bytes, ext: str) -> ParsedOutput:
        ext = ext.lower().lstrip(".")
        if ext == "docx":
            return self._parse_docx(doc_id, raw_bytes)
        if ext == "xlsx":
            return self._parse_xlsx(doc_id, raw_bytes)
        if ext == "pptx":
            return self._parse_pptx(doc_id, raw_bytes)
        raise ParseError("unknown", f"native path 不支持 ext={ext}")

    def _parse_docx(self, doc_id: UUID, raw_bytes: bytes) -> ParsedOutput:
        try:
            from docx import Document
        except ImportError as e:
            raise ParseError("unknown", "python-docx 未安装") from e

        from io import BytesIO

        try:
            doc = Document(BytesIO(raw_bytes))
        except Exception as e:
            raise ParseError("corrupted", f"docx 无法打开: {e}") from e

        parts: list[str] = []
        for para in doc.paragraphs:
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style else ""
            if "heading 1" in style or "标题 1" in style:
                parts.append(f"# {text}")
            elif "heading 2" in style or "标题 2" in style:
                parts.append(f"## {text}")
            elif "heading 3" in style or "标题 3" in style:
                parts.append(f"### {text}")
            else:
                # 无 Heading 样式时兜底：中文序号标题（一、/第X章/第X节）
                cn_level = chinese_heading_level(text)
                if cn_level is not None:
                    parts.append(f"{'#' * cn_level} {text}")
                else:
                    parts.append(text)

        for table in doc.tables:
            rows = []
            for row in table.rows:
                cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
                rows.append("| " + " | ".join(cells) + " |")
            if rows:
                header_sep = "| " + " | ".join(["---"] * len(table.rows[0].cells)) + " |"
                rows.insert(1, header_sep)
                parts.append("\n".join(rows))

        content_md = "\n\n".join(parts).strip() + "\n"
        if len(content_md) < 10:
            raise ParseError("corrupted", "docx 内容为空")

        logger.info("NativeParser(docx): doc_id=%s chars=%d paras=%d", doc_id, len(content_md), len(parts))
        return ParsedOutput(content_md=content_md)

    def _parse_xlsx(self, doc_id: UUID, raw_bytes: bytes) -> ParsedOutput:
        try:
            from openpyxl import load_workbook
        except ImportError as e:
            raise ParseError("unknown", "openpyxl 未安装") from e

        from io import BytesIO

        try:
            wb = load_workbook(BytesIO(raw_bytes), read_only=True, data_only=True)
        except Exception as e:
            raise ParseError("corrupted", f"xlsx 无法打开: {e}") from e

        parts: list[str] = []
        for ws in wb.worksheets:
            parts.append(f"## {ws.title}")
            rows = []
            for row in ws.iter_rows(values_only=True):
                cells = [str(c) if c is not None else "" for c in row]
                if any(cells):
                    rows.append("| " + " | ".join(cells) + " |")
            if rows:
                first_row_cells = rows[0].count("|") - 1
                header_sep = "| " + " | ".join(["---"] * max(first_row_cells, 1)) + " |"
                rows.insert(1, header_sep)
                parts.append("\n".join(rows))
        wb.close()

        content_md = "\n\n".join(parts).strip() + "\n"
        logger.info("NativeParser(xlsx): doc_id=%s chars=%d sheets=%d", doc_id, len(content_md), len(wb.sheetnames))
        return ParsedOutput(content_md=content_md)

    def _parse_pptx(self, doc_id: UUID, raw_bytes: bytes) -> ParsedOutput:
        try:
            from pptx import Presentation
        except ImportError as e:
            raise ParseError("unknown", "python-pptx 未安装") from e

        from io import BytesIO

        try:
            prs = Presentation(BytesIO(raw_bytes))
        except Exception as e:
            raise ParseError("corrupted", f"pptx 无法打开: {e}") from e

        parts: list[str] = []
        for i, slide in enumerate(prs.slides, 1):
            texts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for para in shape.text_frame.paragraphs:
                        t = para.text.strip()
                        if t:
                            texts.append(t)
            if texts:
                parts.append(f"## Slide {i}")
                parts.extend(texts)

        content_md = "\n\n".join(parts).strip() + "\n"
        if len(content_md) < 10:
            raise ParseError("corrupted", "pptx 内容为空")

        logger.info("NativeParser(pptx): doc_id=%s chars=%d slides=%d", doc_id, len(content_md), len(prs.slides))
        return ParsedOutput(content_md=content_md)


__all__ = ["NativeParser"]

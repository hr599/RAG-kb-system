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
from parse.parsers._headings import chinese_heading_level
from parse.router import ParseRoute

logger = logging.getLogger(__name__)


# 页码/版面家具识别：这些是布局元素不是正文，FastParser 直接丢弃。
# 背景：年报每页有页码，PyMuPDF 常把大字号页码("1 / 264")误判成大字号
# → 升成 ### 标题，污染 chunking 依赖的 H1–H3 结构（实测 ~40% cninfo 年报中招，
# 每份 100–291 个假标题）。MinerU 版面分析会自动排除这类家具；fast path 无位置
# 信息，靠模式匹配兜住最典型的几种。运行页眉（"XX公司2024年年度报告"重复 N 次）
# 不在此处理——交给 clean 规则1 按跨页频率去重。
_PAGE_FURNITURE_RE = re.compile(
    r"^\s*(?:"
    r"\d{1,4}\s*/\s*\d{1,4}"  # "1 / 264"（被误判成 ### 标题的元凶）
    r"|第\s*\d{1,4}\s*页(?:\s*/?\s*共\s*\d{1,4}\s*页)?"  # "第 3 页" / "第3页/共264页"
    r"|[-—]\s*\d{1,4}\s*[-—]"  # "- 3 -" 居中页码
    r")\s*$"
)


def _is_page_furniture(text: str) -> bool:
    """判定整行是否为页码/版面家具（应丢弃，不进正文也不升标题）。

    只匹配「整行即页码」的情况（$ 锚定），不会误伤正文里含 "3/4" 的句子。
    """
    return bool(_PAGE_FURNITURE_RE.match(text))


def _line_center_in_tables(line_bbox: list[float], table_bboxes: list[tuple]) -> bool:
    """文本行中心点是否落在任一表格区域内（用于剔除表内散落文本，避免与表格重复）。"""
    x0, y0, x1, y1 = line_bbox
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return any(tx0 <= cx <= tx1 and ty0 <= cy <= ty1 for tx0, ty0, tx1, ty1 in table_bboxes)


def _table_to_markdown(tab) -> str:  # type: ignore[no-untyped-def]
    """把 PyMuPDF Table 转 markdown 表格（None 单元格→空，单元格内换行→空格）。"""
    rows = tab.extract()
    if not rows or len(rows) < 2:
        return ""
    out: list[str] = []
    ncol = max(len(r) for r in rows)
    for i, row in enumerate(rows):
        cells = [(str(c).replace("\n", " ").strip() if c is not None else "") for c in row]
        cells += [""] * (ncol - len(cells))  # 补齐列数
        out.append("| " + " | ".join(cells) + " |")
        if i == 0:
            out.append("| " + " | ".join(["---"] * ncol) + " |")
    return "\n".join(out)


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
        """逐页收集文本块 + 表格,按垂直位置交错,返回扁平化 block 列表。

        每个 block:{text, font_size, is_bold, page_idx, bbox, chunk_type}
        chunk_type：text（正文，后续 _build_markdown 按字号升 title）/ table（表格）。
        表格用 PyMuPDF find_tables() 检测（有线框/列结构的表），转 markdown；
        落在表格区域内的散落文本行剔除，避免"孤儿单元格 + 表格"重复。
        表格与文本按 bbox 顶端 y 排序交错，保持阅读顺序。
        """
        all_blocks: list[dict] = []
        for page_idx in range(doc.page_count):
            page = doc.load_page(page_idx)
            page_height = page.rect.height

            # 1. 检测表格（≥2 行 ≥2 列才算），拿 bbox 用于剔除表内文本
            tables = []
            try:
                for tab in page.find_tables().tables:
                    if tab.row_count >= 2 and tab.col_count >= 2:
                        tables.append(tab)
            except Exception:  # noqa: BLE001 - find_tables 对个别页可能抛异常，降级为无表
                tables = []
            table_bboxes = [tuple(t.bbox) for t in tables]

            # 2. 收集本页元素（文本行 + 表格），带 y_top 供排序
            page_elems: list[tuple[float, dict]] = []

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
                    if _is_page_furniture(line_text):
                        continue  # 丢弃页码版面家具（否则会被升成假标题）
                    if _line_center_in_tables(line_bbox, table_bboxes):
                        continue  # 表内文本交给表格还原，不重复输出
                    avg_size = line_size / size_count if size_count else 0.0
                    page_elems.append(
                        (
                            line_bbox[1],
                            {
                                "text": line_text,
                                "font_size": avg_size,
                                "is_bold": line_bold,
                                "page_idx": page_idx,
                                "bbox": [round(c, 1) for c in line_bbox],
                                "page_height": page_height,
                                "chunk_type": "text",
                            },
                        )
                    )

            # 3. 表格作为整块（type=table），bbox 顶端 y 用于排序
            for tab in tables:
                md = _table_to_markdown(tab)
                if not md:
                    continue
                page_elems.append(
                    (
                        tab.bbox[1],
                        {
                            "text": md,
                            "font_size": 0.0,
                            "is_bold": False,
                            "page_idx": page_idx,
                            "bbox": [round(c, 1) for c in tab.bbox],
                            "page_height": page_height,
                            "chunk_type": "table",
                        },
                    )
                )

            # 4. 按垂直位置排序后追加，保持阅读顺序
            page_elems.sort(key=lambda e: e[0])
            all_blocks.extend(b for _, b in page_elems)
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
            # 表格块：直接输出 markdown 表格，不参与标题启发式
            if b["chunk_type"] == "table":
                lines.append(b["text"])
                lines.append("")
                continue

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

            # 字号判为正文时，兜底看中文序号标题（一、/第X章/第X节），带长度护栏
            if heading_level == 0:
                cn_level = chinese_heading_level(text)
                if cn_level is not None:
                    heading_level = cn_level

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

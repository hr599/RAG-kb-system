"""FastParser 单测(fast.py,纯 CPU PyMuPDF 提取)。

用 PyMuPDF 构造有文本层的测试 PDF(不同字号),验证:
    - 文本提取正确
    - 标题启发式识别(大字号 → #/##/###)
    - blocks 构造(page_idx/bbox/type)
    - 加密/损坏 PDF → ParseError 分类
不依赖外部服务,纯本机。
"""

from __future__ import annotations

from uuid import uuid4

import pytest

# pymupdf 在 [parse] 可选依赖组（CI 装 --extra parse）。未装时 skip 整个文件
# 而非 collection error 中断 pytest（审视第 2 轮：CI 首次接入踩到）。
fitz = pytest.importorskip("fitz")

from parse.parsers import ParsedOutput, ParseError  # noqa: E402
from parse.parsers.fast import FastParser, _is_page_furniture  # noqa: E402
from parse.router import ParseRoute  # noqa: E402


def _make_pdf(blocks: list[dict]) -> bytes:
    """用 PyMuPDF 构造测试 PDF。

    blocks: [{text, size, bold(bool), x, y}]
    返回 PDF bytes。
    """
    doc = fitz.open()
    page = doc.new_page()
    for b in blocks:
        fontname = "hebo" if b.get("bold") else "helv"
        page.insert_text(
            (b.get("x", 72), b.get("y", 72)),
            b["text"],
            fontsize=b.get("size", 12),
            fontname=fontname,
        )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


# ── 基本文本提取 ──────────────────────────────────────────────────


def test_fast_parser_route_is_fast() -> None:
    """FastParser.route == FAST。"""
    assert FastParser.route == ParseRoute.FAST


def test_fast_parser_extracts_text() -> None:
    """正确提取 PDF 文本层内容。"""
    pdf = _make_pdf(
        [
            {"text": "Hello World Document", "size": 12, "y": 100},
            {"text": "This is body text content.", "size": 12, "y": 130},
        ]
    )
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    assert isinstance(output, ParsedOutput)
    assert "Hello World Document" in output.content_md
    assert "This is body text content." in output.content_md


def test_fast_parser_blocks_have_page_idx() -> None:
    """blocks 含 page_idx 字段。"""
    pdf = _make_pdf([{"text": "Page one text", "size": 12, "y": 100}])
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    blocks = output.blocks.get("blocks", [])
    assert len(blocks) > 0
    assert all("page_idx" in b for b in blocks)
    assert all("bbox" in b for b in blocks)
    assert all("type" in b for b in blocks)


# ── 标题启发式识别 ────────────────────────────────────────────────


def test_fast_parser_identifies_large_font_as_heading() -> None:
    """大字号(>1.6x 正文)→ H1 标题。"""
    pdf = _make_pdf(
        [
            {"text": "Big Title Here", "size": 24, "y": 100},  # 2x 正文
            {"text": "Normal body text here.", "size": 12, "y": 140},
        ]
    )
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    # 大字号行应被标记为标题(# 开头)
    assert "# Big Title Here" in output.content_md
    # 正文不应有 # 前缀
    lines = output.content_md.split("\n")
    body_lines = [line for line in lines if "Normal body" in line]
    assert body_lines and not body_lines[0].lstrip().startswith("#")


def test_fast_parser_identifies_medium_font_as_h2() -> None:
    """中字号(1.3-1.6x 正文)→ H2。"""
    pdf = _make_pdf(
        [
            {"text": "Section Heading", "size": 18, "y": 100},  # 1.5x 正文
            {"text": "Body text paragraph.", "size": 12, "y": 140},
        ]
    )
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    assert "## Section Heading" in output.content_md


def test_fast_parser_bold_short_line_as_h3() -> None:
    """加粗短行(<40字)→ H3。"""
    pdf = _make_pdf(
        [
            {"text": "Bold Note", "size": 12, "bold": True, "y": 100},
            {"text": "Normal text paragraph here.", "size": 12, "y": 130},
        ]
    )
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    assert "### Bold Note" in output.content_md


# ── 多页 ──────────────────────────────────────────────────────────


def test_fast_parser_multi_page() -> None:
    """多页 PDF 正确提取,blocks 含不同 page_idx。"""
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_text((72, 100), "Page 1 content", fontsize=12)
    page2 = doc.new_page()
    page2.insert_text((72, 100), "Page 2 content", fontsize=12)
    pdf = doc.tobytes()
    doc.close()

    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    blocks = output.blocks.get("blocks", [])
    page_indices = set(b["page_idx"] for b in blocks)
    assert page_indices == {0, 1}


# ── 页码版面家具丢弃(修复"### N / 264"假标题污染 chunking)──────────


@pytest.mark.parametrize(
    "text",
    [
        "1 / 264",  # 最典型:被误判成 ### 标题的元凶
        "12 / 264",
        "3/4",  # 紧凑写法
        "第 3 页",
        "第3页/共264页",
        "第 3 页 / 共 264 页",
        "- 5 -",  # 居中页码
        "— 12 —",  # em dash
    ],
)
def test_is_page_furniture_positive(text: str) -> None:
    """整行页码/版面家具应被识别。"""
    assert _is_page_furniture(text)


@pytest.mark.parametrize(
    "text",
    [
        "2024 年年度报告",  # 运行页眉(交给 clean 规则1,不是 furniture)
        "公司持有 3/4 的股份",  # 正文里含分数,非整行 → 不误伤
        "第一节 重要提示",  # 中文章节标题
        "3. 主营业务",  # 编号小节
        "营业收入 118,479.29 万元",
        "1024",  # 纯数字(保守:不当 furniture,避免误伤年份/金额)
    ],
)
def test_is_page_furniture_negative(text: str) -> None:
    """正文/标题不应被误判为页码家具。"""
    assert not _is_page_furniture(text)


def test_fast_parser_drops_page_number_headings() -> None:
    """页码行不进正文、不升标题(回归:实测 cninfo 年报每页注入 ### N / 264)。"""
    pdf = _make_pdf(
        [
            {"text": "1 / 264", "size": 16, "bold": True, "y": 60},  # 大字号页码,原会升 ###
            {"text": "Real Heading", "size": 20, "y": 100},
            {"text": "Body text paragraph here.", "size": 12, "y": 140},
            {"text": "2 / 264", "size": 16, "bold": True, "y": 180},
        ]
    )
    parser = FastParser()
    output = parser.parse(uuid4(), pdf, "pdf")

    # 页码既不出现在正文,也不出现为标题
    assert "1 / 264" not in output.content_md
    assert "2 / 264" not in output.content_md
    assert "# 1 / 264" not in output.content_md
    # 真标题与正文保留
    assert "Real Heading" in output.content_md
    assert "Body text paragraph here." in output.content_md
    # blocks 里也不含页码(content.md ↔ blocks.json 一致)
    block_texts = [b["text"] for b in output.blocks.get("blocks", [])]
    assert "1 / 264" not in block_texts


# ── 表格还原（find_tables → markdown）──────────────────────────────


def _make_pdf_with_table() -> bytes:
    """构造带线框表格 + 正文的 PDF（模拟财务表结构）。

    注意：PyMuPDF 内置字体不含中文字形，测试夹具用 ASCII 文本；
    真实 cninfo PDF 内嵌中文字体，中文表格还原已由探针在真实数据上验证。
    """
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 60), "Financial Summary", fontsize=18)  # 标题
    # 画一个 3 行 3 列的线框表
    x0, y0, cw, rh = 72, 100, 120, 30
    headers = ["Item", "FY2024", "FY2023"]
    data = [["Revenue", "13936", "33133"], ["Profit", "-271", "-56"]]
    rows = [headers, *data]
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            rect = fitz.Rect(x0 + c * cw, y0 + r * rh, x0 + (c + 1) * cw, y0 + (r + 1) * rh)
            page.draw_rect(rect)  # 线框
            page.insert_text((rect.x0 + 4, rect.y0 + 20), val, fontsize=11)
    page.insert_text((72, 260), "Notes on the financial data above.", fontsize=11)
    pdf = doc.tobytes()
    doc.close()
    return pdf


def test_fast_parser_restores_ruled_table() -> None:
    """有线框的表格还原为 markdown 表格，单元格对齐正确。"""
    parser = FastParser()
    output = parser.parse(uuid4(), _make_pdf_with_table(), "pdf")

    # content.md 含 markdown 表格（管道符 + 分隔行）
    assert "| Item | FY2024 | FY2023 |" in output.content_md
    assert "| --- |" in output.content_md
    assert "Revenue" in output.content_md and "13936" in output.content_md
    # blocks 里有 type=table 块
    types = {b["type"] for b in output.blocks.get("blocks", [])}
    assert "table" in types


def test_fast_parser_no_orphan_cells_from_table() -> None:
    """表内单元格不再作为散落文本行重复出现（避免"孤儿单元格 + 表格"）。"""
    parser = FastParser()
    output = parser.parse(uuid4(), _make_pdf_with_table(), "pdf")

    # "Revenue" 应只出现在表格行里，不再有独立成行的裸单元格
    lines = [ln.strip() for ln in output.content_md.splitlines()]
    assert "Revenue" not in lines  # 只在 "| Revenue | ... |" 中，不单独成行
    # 表格外正文保留
    assert "Notes on the financial data above." in output.content_md


# ── 错误处理 ──────────────────────────────────────────────────────


def test_fast_parser_corrupted_pdf() -> None:
    """损坏的 PDF 字节 → ParseError(corrupted)。"""
    parser = FastParser()
    with pytest.raises(ParseError) as exc_info:
        parser.parse(uuid4(), b"not a pdf at all", "pdf")
    assert exc_info.value.error_class == "corrupted"


def test_fast_parser_empty_pdf() -> None:
    """零字节/无效 PDF → ParseError(corrupted)。"""
    parser = FastParser()
    with pytest.raises(ParseError) as exc_info:
        parser.parse(uuid4(), b"", "pdf")
    assert exc_info.value.error_class == "corrupted"


def test_fast_parser_no_text_blocks() -> None:
    """PDF 有页面但无可提取文本 → ParseError(corrupted,可能是纯扫描件)。"""
    doc = fitz.open()
    doc.new_page()  # 空白页,无文本
    pdf = doc.tobytes()
    doc.close()

    parser = FastParser()
    with pytest.raises(ParseError) as exc_info:
        parser.parse(uuid4(), pdf, "pdf")
    assert exc_info.value.error_class == "corrupted"

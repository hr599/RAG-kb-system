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

import fitz
import pytest

from parse.parsers import ParsedOutput, ParseError
from parse.parsers.fast import FastParser
from parse.router import ParseRoute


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

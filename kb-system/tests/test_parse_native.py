"""NativeParser 单测（docx 文本/表格提取 + 中文序号标题兜底）。

docx 用 python-docx 现构造；不涉及字体渲染，中文可正常存取。
"""

from __future__ import annotations

from io import BytesIO
from uuid import uuid4

import pytest

from parse.parsers import ParsedOutput, ParseError
from parse.parsers.native import NativeParser
from parse.router import ParseRoute


def _make_docx(paragraphs: list[tuple[str, str | None]]) -> bytes:
    """paragraphs: [(text, style_or_None)]。"""
    from docx import Document as Docx

    d = Docx()
    for text, style in paragraphs:
        if style:
            d.add_paragraph(text, style=style)
        else:
            d.add_paragraph(text)
    buf = BytesIO()
    d.save(buf)
    return buf.getvalue()


def test_native_route_is_native() -> None:
    assert NativeParser.route == ParseRoute.NATIVE


def test_native_docx_extracts_text() -> None:
    pdf = _make_docx([("这是第一段正文。", None), ("这是第二段正文。", None)])
    out = NativeParser().parse(uuid4(), pdf, "docx")
    assert isinstance(out, ParsedOutput)
    assert "这是第一段正文。" in out.content_md
    assert "这是第二段正文。" in out.content_md


def test_native_docx_heading_style() -> None:
    """docx Heading 样式 → markdown 标题。"""
    pdf = _make_docx([("总体介绍", "Heading 1"), ("正文内容。", None)])
    out = NativeParser().parse(uuid4(), pdf, "docx")
    assert "# 总体介绍" in out.content_md


def test_native_docx_chinese_enumeration_heading() -> None:
    """无 Heading 样式的「一、二、」中文序号 → 兜底升为标题（office_synth 场景）。"""
    pdf = _make_docx(
        [
            ("会议纪要", None),
            ("一、会议主题", None),
            ("讨论 KB-0032 项目进度。", None),
            ("二、会议内容", None),
            ("各部门汇报工作。", None),
            ("三、会议总结", None),
        ]
    )
    out = NativeParser().parse(uuid4(), pdf, "docx")
    assert "## 一、会议主题" in out.content_md
    assert "## 二、会议内容" in out.content_md
    assert "## 三、会议总结" in out.content_md
    # 正文不被误升
    assert "## 讨论" not in out.content_md


def test_native_unsupported_ext() -> None:
    with pytest.raises(ParseError) as exc:
        NativeParser().parse(uuid4(), b"x", "rtf")
    assert exc.value.error_class == "unknown"

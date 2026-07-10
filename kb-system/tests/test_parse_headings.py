"""中文序号标题识别单测（parse/parsers/_headings.py）+ FastParser 集成。"""

from __future__ import annotations

from uuid import uuid4

import pytest

from parse.parsers._headings import chinese_heading_level
from parse.parsers.fast import FastParser


@pytest.mark.parametrize(
    ("text", "level"),
    [
        ("第一章 总则", 1),
        ("第1篇 概述", 1),
        ("第二编 分则", 1),
        ("第一节 重要提示", 2),
        ("第3节 财务概况", 2),
        ("一、会议主题", 2),
        ("二、会议内容", 2),
        ("十、公司未来发展的展望", 2),
        ("三．项目总结", 2),  # 全角点
    ],
)
def test_chinese_heading_positive(text: str, level: int) -> None:
    assert chinese_heading_level(text) == level


@pytest.mark.parametrize(
    "text",
    [
        "一、本公司董事会、监事会及董事、监事、高级管理人员保证年度报告内容的真实性、准确性、完整性，并承担法律责任。",  # 长条款，非标题
        "1. 项目进度汇报",  # 阿拉伯序号=列表项，不认
        "（1）李明负责跟进需求分析",  # 括号阿拉伯=列表项
        "营业收入 118,479.29 万元",  # 普通正文
        "这是一段普通的正文内容。",
        "一二三四五六",  # 无顿号
        "",
    ],
)
def test_chinese_heading_negative(text: str) -> None:
    assert chinese_heading_level(text) is None


def test_chinese_heading_length_guard() -> None:
    """恰好超长的带序号行不算标题（长度护栏）。"""
    short = "一、" + "标" * 10  # 12 字，标题
    long = "一、" + "标" * 50  # 52 字，长条款
    assert chinese_heading_level(short) == 2
    assert chinese_heading_level(long) is None


def test_fast_parser_build_markdown_promotes_cn_heading() -> None:
    """字号判为正文的中文序号行，被兜底升为标题（绕过 PDF，直接测 _build_markdown）。

    PyMuPDF 生成的 PDF 无法渲染中文字形，故中文路径直接测 _build_markdown。
    """
    blocks = [
        {
            "text": "一、项目背景",
            "font_size": 12.0,
            "is_bold": False,
            "page_idx": 0,
            "bbox": [0, 0, 0, 0],
            "page_height": 800,
            "chunk_type": "text",
        },
        {
            "text": "这是正文段落，字号与标题相同，仅靠序号识别。",
            "font_size": 12.0,
            "is_bold": False,
            "page_idx": 0,
            "bbox": [0, 0, 0, 0],
            "page_height": 800,
            "chunk_type": "text",
        },
        {
            "text": "二、项目目标",
            "font_size": 12.0,
            "is_bold": False,
            "page_idx": 0,
            "bbox": [0, 0, 0, 0],
            "page_height": 800,
            "chunk_type": "text",
        },
    ]
    md = FastParser()._build_markdown(blocks, body_size=12.0)
    assert "## 一、项目背景" in md
    assert "## 二、项目目标" in md
    # 正文不被误升
    assert "## 这是正文段落" not in md


def test_fast_parser_cn_heading_does_not_override_fontsize() -> None:
    """字号已判为标题的行不被中文兜底降级（大字号 H1 仍是 H1）。"""
    _ = uuid4()
    blocks = [
        {
            "text": "第一章 总则",
            "font_size": 24.0,
            "is_bold": False,
            "page_idx": 0,
            "bbox": [0, 0, 0, 0],
            "page_height": 800,
            "chunk_type": "text",
        },
    ]
    md = FastParser()._build_markdown(blocks, body_size=12.0)
    assert "# 第一章 总则" in md  # 24/12=2.0 → 字号判 H1，保持

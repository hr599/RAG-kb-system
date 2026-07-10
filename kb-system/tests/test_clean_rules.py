"""清洗规则单测（rules.py，6 条纯函数规则）。

不依赖外部服务。构造含页眉/乱码/空文档的 markdown 样本验证。
"""

from __future__ import annotations

from clean.rules import (
    is_too_short,
    normalize_headings,
    remove_duplicate_paragraphs,
    remove_garbled_chars,
    remove_header_footer,
    remove_page_furniture,
    traditional_to_simplified,
)


# ── 规则 1：去重复页眉页脚 ──────────────────────────────────────
def test_remove_header_footer_basic() -> None:
    """跨页重复的页眉行（≥3次）只保留首次。"""
    header = "XX科技股份有限公司2024年年度报告"  # 16字符，≥8
    md = f"{header}\n正文A\n{header}\n正文B\n{header}\n正文C\n{header}"
    out, stats = remove_header_footer(md)
    assert stats.changed
    assert stats.removed_lines == 3  # 删除3次重复
    assert out.count(header) == 1  # 只保留1次


def test_remove_header_footer_keeps_short_lines() -> None:
    """短行（<8字符）不视为页眉，保留。"""
    md = "页码\nA\n页码\nB\n页码"  # "页码"仅2字符
    out, stats = remove_header_footer(md)
    assert not stats.changed
    assert out.count("页码") == 3


def test_remove_header_footer_no_repetition() -> None:
    """无重复行时不修改。"""
    md = "标题一\n内容\n标题二\n内容二"
    out, stats = remove_header_footer(md)
    assert not stats.changed
    assert out == md


def test_remove_header_footer_preserves_headings() -> None:
    """标题行（#开头）不被当作页眉删除。"""
    md = "# 第一章\n正文\n# 第二章\n正文\n# 第三章\n正文"
    out, stats = remove_header_footer(md)
    assert out.count("# 第") == 3  # 标题全保留


# ── 规则 1b：去页码版面家具（兜底）──────────────────────────────
def test_remove_page_furniture_plain_and_heading() -> None:
    """裸页码行与被误升成标题的页码行都删除，正文保留。"""
    md = "# 真标题\n正文一\n### 1 / 264\n正文二\n2 / 264\n第 3 页\n正文三"
    out, stats = remove_page_furniture(md)
    assert stats.changed
    assert stats.removed_lines == 3
    assert "1 / 264" not in out
    assert "2 / 264" not in out
    assert "第 3 页" not in out
    assert "# 真标题" in out
    assert "正文一" in out and "正文三" in out


def test_remove_page_furniture_dash_form() -> None:
    """居中页码 "- 5 -" 删除。"""
    md = "正文\n- 5 -\n更多正文"
    out, stats = remove_page_furniture(md)
    assert stats.changed
    assert "- 5 -" not in out


def test_remove_page_furniture_no_false_positive() -> None:
    """正文里含分数/编号不被误删。"""
    md = "公司持有 3/4 的股份\n3. 主营业务\n营业收入 118,479.29 万元"
    out, stats = remove_page_furniture(md)
    assert not stats.changed
    assert out == md


# ── 规则 2：去乱码/控制字符 ─────────────────────────────────────
def test_remove_garbled_chars_strips_zero_width() -> None:
    """零宽字符、控制符被删除。"""
    md = "正常文本\u200b\u0000零宽\u0085控制\u200f符"
    out, stats = remove_garbled_chars(md)
    assert stats.changed
    assert "\u200b" not in out
    assert "\u0000" not in out
    assert "\u0085" not in out
    assert "正常文本" in out


def test_remove_garbled_chars_compresses_whitespace() -> None:
    """连续空格压缩、连续空行压缩。"""
    md = "a      b\n\n\n\n\nc"  # 6空格 + 5空行
    out, _ = remove_garbled_chars(md)
    assert "      " not in out  # 不再有6连空格
    assert "\n\n\n\n" not in out  # 不再有4+连空行


def test_remove_garbled_chars_preserves_normal_text() -> None:
    """正常中文/英文/标点不被破坏。"""
    md = "这是一段正常的中文文本，with English, and 标点！？。"
    out, _ = remove_garbled_chars(md)
    assert "中文文本" in out
    assert "English" in out


# ── 规则 3：规整标题层级 ────────────────────────────────────────
def test_normalize_headings_adds_space() -> None:
    """#与文字间无空格 → 补空格。"""
    md = "#标题\n正文"
    out, _ = normalize_headings(md)
    assert "# 标题" in out


def test_normalize_headings_preserves_correct() -> None:
    """已正确的标题（# 后有空格）不被破坏。"""
    md = "# 正确标题\n\n正文"
    out, _ = normalize_headings(md)
    assert "# 正确标题" in out


# ── 规则 4：过短判定 ────────────────────────────────────────────
def test_is_too_short_empty() -> None:
    assert is_too_short("")


def test_is_too_short_markdown_only() -> None:
    """只有标题/表格标记、无实质正文 → 过短。"""
    assert is_too_short("# 标题\n| 表头 |\n| --- |")


def test_is_too_short_normal_doc() -> None:
    """正常长度文档不过短。"""
    assert not is_too_short("正文内容" * 50)


def test_is_too_short_custom_threshold() -> None:
    """自定义阈值生效。"""
    assert is_too_short("短文本", min_chars=100)
    assert not is_too_short("够长的文本" * 20, min_chars=50)


# ── 规则 5：去重复段落 ──────────────────────────────────────────
def test_remove_duplicate_paragraphs_basic() -> None:
    """重复段落保留首处。"""
    para = "这是一段足够长的重复段落内容用于测试去重功能是否生效"  # ≥20字符
    md = f"{para}\n\n{para}\n\n第二段独有内容"
    out, stats = remove_duplicate_paragraphs(md)
    assert stats.changed
    assert out.count(para) == 1
    assert "第二段独有内容" in out


def test_remove_duplicate_paragraphs_keeps_short() -> None:
    """短段落（<20字符）不参与去重，重复也保留。"""
    md = "短.\n\n短.\n\n独有"
    out, stats = remove_duplicate_paragraphs(md)
    assert not stats.changed  # 短段不处理


def test_remove_duplicate_paragraphs_no_dup() -> None:
    """无重复段落不修改。"""
    md = "第一段独有内容\n\n第二段独有内容"
    out, stats = remove_duplicate_paragraphs(md)
    assert not stats.changed


# ── 规则 6：繁简归一（可选，opencc 未装时跳过）─────────────────
def test_traditional_to_simplified_runs_without_error() -> None:
    """无论 opencc 是否安装，都不报错（装了则转换，未装则跳过）。"""
    md = "測試繁體字轉換"
    out, stats = traditional_to_simplified(md)
    # 不断言结果（取决于 opencc 是否装），只确保不抛异常
    assert isinstance(out, str)
    _ = stats

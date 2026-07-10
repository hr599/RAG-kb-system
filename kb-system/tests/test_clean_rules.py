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


def test_remove_header_footer_preserves_long_repeated_content() -> None:
    """长度 > MAX_LEN 的高频重复行是实质内容（会计政策/附注/表格），不被删。

    回归：实跑发现全文频次去重会误删年报里合法重复的会计政策长句与表格行。
    """
    policy = "本公司依据信用风险特征将其余金融工具划分为若干组合在组合基础上确定预期信用损失情况说明"  # >40 字
    assert len(policy) > 40
    md = f"甲附注\n{policy}\n乙附注\n{policy}\n丙附注\n{policy}"
    out, stats = remove_header_footer(md)
    assert out.count(policy) == 3  # 三处全保留（长句受长度上限保护）
    assert not stats.changed


def test_remove_header_footer_skips_html_table_rows() -> None:
    """<table>/<tr> 等 markup 行不参与频次去重（保表格完整）。"""
    row = "<table><tr><td>项目</td><td>本期金额</td><td>上期金额</td></tr></table>"
    md = f"表一\n{row}\n表二\n{row}\n表三\n{row}"
    out, stats = remove_header_footer(md)
    assert out.count(row) == 3  # markup 行不去重
    assert not stats.changed


def test_remove_header_footer_removes_short_furniture() -> None:
    """短的高频重复行（页眉/表单样板，8≤len≤40）仍按页眉页脚去重。"""
    marker = "XX科技股份有限公司2024年年度报告"  # ~19 字，在 [8,40] 区间
    md = f"{marker}\n正文A\n{marker}\n正文B\n{marker}\n正文C"
    out, stats = remove_header_footer(md)
    assert stats.changed
    assert out.count(marker) == 1  # 只保留首处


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


def test_remove_garbled_chars_preserves_code_indentation() -> None:
    """squeeze_whitespace=False（代码档）：≥3 空格缩进原样保留，仅去控制字符。

    回归：github 代码曾被 [ \\t]{3,}→2空格 压平缩进，伤 grep 精确匹配（M4 DoD）。
    """
    code = "def f():\n    if x:\n        return 1​\n"  # 4/8 空格缩进 + 零宽字符
    out, stats = remove_garbled_chars(code, normalize_fullwidth=False, squeeze_whitespace=False)
    assert "​" not in out  # 零宽字符仍被删
    assert "    if x:" in out  # 4 空格缩进保留
    assert "        return 1" in out  # 8 空格缩进保留
    assert stats.changed  # 删了零宽字符


def test_remove_garbled_chars_squeeze_default_on() -> None:
    """默认 squeeze_whitespace=True：连续空格仍被压缩（中文/公式档行为不变）。"""
    out, _ = remove_garbled_chars("a        b")  # 8 空格
    assert "        " not in out


def test_remove_garbled_chars_folds_fullwidth_alnum_keeps_punct() -> None:
    """全角字母/数字折半角，但中文全角标点保留（不用 NFKC 的关键区别）。

    回归：NFKC 会把 `，：；（）` 折成 `,:;()`，与保留全角的 `。、` 混用、破坏中文
    行文一致性；这里只折 alnum。
    """
    md = "营业收入ＡＢＣ１２３万元，同比下降：（含税）。研发、测试；完成！"
    out, stats = remove_garbled_chars(md)
    assert "ABC123" in out  # 全角字母数字已折半角
    assert "ＡＢＣ" not in out
    # 中文全角标点全部保留
    for punct in "，：（）。、；！":
        assert punct in out
    # 未混入半角标点
    assert "," not in out and ":" not in out and "(" not in out
    assert stats.changed


def test_remove_garbled_chars_no_fold_keeps_fullwidth_alnum() -> None:
    """normalize_fullwidth=False（代码/公式档）：全角字母数字也原样保留。"""
    out, _ = remove_garbled_chars("ＡＢＣ１２３", normalize_fullwidth=False)
    assert "ＡＢＣ１２３" in out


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


def test_normalize_headings_keeps_both_adjacent_headings() -> None:
    """相邻标题只规整间距，两个标题都保留（不删任何标题，保 H1–H3 结构）。"""
    md = "\n## 标题A\n\n\n## 标题B\n正文"
    out, _ = normalize_headings(md)
    assert "## 标题A" in out
    assert "## 标题B" in out  # 第二个标题未被删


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


def test_remove_duplicate_paragraphs_keeps_duplicate_headings() -> None:
    """重复的长标题段不被去重（保 H1–H3 结构，chunking 依赖）。

    回归：跨 section 合法重复的 ≥20 字符标题若被当作重复段删掉，会破坏标题树。
    """
    heading = "## 第二节 报告期内主要经营情况分析与讨论说明"  # ≥20 字符标题
    md = f"{heading}\n\n甲部分正文内容\n\n{heading}\n\n乙部分正文内容"
    out, stats = remove_duplicate_paragraphs(md)
    assert out.count(heading) == 2  # 两处标题都保留
    # 非标题的重复正文仍会被去重（下例佐证豁免只针对标题）
    para = "这是一段足够长的普通重复正文用于对照验证去重仍然生效"
    md2 = f"{para}\n\n{para}\n\n独有"
    out2, stats2 = remove_duplicate_paragraphs(md2)
    assert out2.count(para) == 1
    assert stats2.changed


# ── 规则 6：繁简归一（可选，opencc 未装时跳过）─────────────────
def test_traditional_to_simplified_runs_without_error() -> None:
    """无论 opencc 是否安装，都不报错（装了则转换，未装则跳过）。"""
    md = "測試繁體字轉換"
    out, stats = traditional_to_simplified(md)
    # 不断言结果（取决于 opencc 是否装），只确保不抛异常
    assert isinstance(out, str)
    _ = stats

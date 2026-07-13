"""_mine_golden 抽取函数单测（纯函数，不连栈）。"""

from __future__ import annotations

from eval._mine_golden import (
    allocate_by_source,
    extract_information_query,
    extract_navigation_query,
    extract_table_query,
    extract_title_from_content_md,
    is_heading,
)


def test_is_heading_markdown_and_cn_clauses() -> None:
    assert is_heading("# 标题")
    assert is_heading("### 第三章")
    assert is_heading("第一条 为规范公司知识管理")
    assert is_heading("1、报告期末政府补助")
    assert is_heading("3. Order Domain Structure")
    assert not is_heading("本公司以浮动利率计息的银行借款人民币88,200,000元")


# ── extract_title_from_content_md（导航首选：content.md 顶部最长 H1）──


def test_title_picks_longest_top_h1() -> None:
    # cninfo 顶部多 H1：最长者=公司全名（distinctive），非股票代码/"年度报告"
    md = "# 科达自控\n# 831832\n# 山西科达自控股份有限公司\n# 年度报告\n## 官微二维码\n正文...\n"
    assert extract_title_from_content_md(md) == "山西科达自控股份有限公司"


def test_title_arxiv_paper_title() -> None:
    md = "# Fast n-point correlation functions and lensing\nLucy Zhang <sup>a</sup>\n"
    assert extract_title_from_content_md(md) == "Fast n-point correlation functions and lensing"


def test_title_only_considers_top_headings() -> None:
    # 顶部 8 个 H1 之后的长标题不参与（标题总在开头）
    top = "\n".join(f"# 短H{i}" for i in range(8))
    md = top + "\n正文\n# 这是一个出现在正文很靠后位置的超长小节标题不应被选为文档标题\n"
    # 顶部 8 个都是"短H{i}"（3-4 字符 <4? "短H0"=3 <4 被过滤）→ 无合规 → None
    assert extract_title_from_content_md(md) is None


def test_title_none_without_h1() -> None:
    md = "## 只有二级标题\n正文内容\n"
    assert extract_title_from_content_md(md) is None


# ── extract_navigation_query（兜底：首 chunk 首行）──


def test_extract_navigation_uses_first_content_line() -> None:
    text = "\n\n## ACME-KB 科技有限公司 知识管理系统管理制度\n第一条 ...\n"
    q = extract_navigation_query(text)
    assert q == "ACME-KB 科技有限公司 知识管理系统管理制度"  # 去 ## + 首个有内容行


def test_extract_navigation_skips_symbol_and_short_lines() -> None:
    text = "---\n#\nAB\n山西杏花村汾酒厂股份有限公司2024年年度报告\n"
    q = extract_navigation_query(text)
    assert q == "山西杏花村汾酒厂股份有限公司2024年年度报告"


def test_extract_navigation_caps_length() -> None:
    long_title = "标" * 200
    q = extract_navigation_query(long_title)
    assert q is not None and len(q) == 80  # _MAX_QUERY_LEN


# ── extract_information_query（reflow 段落 + 按句号切）──


def test_extract_information_prefers_digit_bearing_sentence() -> None:
    # 两句均完整（都以 。 收尾）：含数字者（更 distinctive）优先，即使不是最长
    text = "这是一段没有数字的相对较长的说明性文字内容足够长。本公司浮动利率借款人民币88200000元。"
    q = extract_information_query(text)
    assert q is not None
    assert "88200000" in q  # 同为完整句时含数字者优先


def test_extract_information_prefers_complete_sentence_over_fragment() -> None:
    # 完整句（以 。 收尾）优先于末尾残片，即使残片含数字更长
    text = "本公司主营业务为软件开发服务。业收入合计人民币1234567890元及其他各项杂项收入明细"
    q = extract_information_query(text)
    assert q == "本公司主营业务为软件开发服务"  # 完整句胜过含数字的末尾残片


def test_extract_information_skips_inline_markdown_marker() -> None:
    # 含残留 markdown 标记（## 72）的句段被跳过
    text = "具有完整的业务体系及面向市场独立经营的能力具体情况如下 ## 72\n\n本公司报告期内实现营业收入增长"
    q = extract_information_query(text)
    assert q is not None
    assert "#" not in q
    assert q == "本公司报告期内实现营业收入增长"


def test_extract_information_longest_when_no_digit() -> None:
    # 两段（空行分隔）无数字：取最长
    text = "短句子内容\n\n这是明显更长的一段说明性文字用于测试最长优先的选择逻辑"
    q = extract_information_query(text)
    assert q == "这是明显更长的一段说明性文字用于测试最长优先的选择逻辑"


def test_extract_information_reflows_wrapped_cjk_line() -> None:
    # 段内 PDF 硬换行（句中 \n）应接上，得完整句而非断词碎片
    text = "本公司根据市场环境决定固定利率与浮动利\n率金融工具的比例并维持适当组合"
    q = extract_information_query(text)
    assert q == "本公司根据市场环境决定固定利率与浮动利率金融工具的比例并维持适当组合"
    assert "\n" not in q


def test_extract_information_skips_headings_and_short() -> None:
    text = (
        "# 大标题\n\n第一条 太短\n\nabc\n\n本公司根据市场环境决定固定利率与浮动利率金融工具的比例"
    )
    q = extract_information_query(text)
    assert q == "本公司根据市场环境决定固定利率与浮动利率金融工具的比例"


def test_extract_information_none_when_all_unusable() -> None:
    text = "# 标题\n\n## 副标题\n\n短\n\n!!!\n"
    assert extract_information_query(text) is None


def test_extract_information_respects_max_len() -> None:
    text = "本" * 200  # 单段超长且无句号 → 超 _MAX_QUERY_LEN 被过滤
    assert extract_information_query(text) is None


# ── extract_table_query ──


def test_extract_table_picks_longest_digit_row() -> None:
    text = "项目 | 金额\n货币资金 | 88,200,000.00\n表头无数字行\n应收账款 | 12,300\n"
    q = extract_table_query(text)
    assert q is not None
    assert "88,200,000.00" in q  # 含数字最长行，竖线折成空格
    assert "|" not in q


def test_extract_table_none_without_digit_rows() -> None:
    text = "项目 | 说明\n货币资金 | 现金及等价物\n"
    assert extract_table_query(text) is None


# ── allocate_by_source ──


def test_allocate_by_source_ratio_and_truncation() -> None:
    alloc = allocate_by_source(
        100, {"cninfo": 999, "arxiv": 999, "github": 999, "office_synth": 999}
    )
    assert alloc == {"cninfo": 40, "arxiv": 25, "github": 25, "office_synth": 10}
    # 某源不足 → 截断到可用
    alloc2 = allocate_by_source(
        100, {"cninfo": 5, "arxiv": 999, "github": 999, "office_synth": 999}
    )
    assert alloc2["cninfo"] == 5

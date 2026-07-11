"""六规则切分单测（chunk.splitter，纯函数）。"""

from __future__ import annotations

from chunk.splitter import ChunkConfig, ChunkSpec, split_document
from chunk.tokenizer import estimate_tokens


def _by_type(specs: list[ChunkSpec], t: str) -> list[ChunkSpec]:
    return [s for s in specs if s.chunk_type == t]


def test_empty_returns_empty() -> None:
    assert split_document("", source="cninfo") == []
    assert split_document("   \n\n  ", source="cninfo") == []


def test_seq_contiguous_and_parents_before_children() -> None:
    """seq 从 0 连续；child 的 parent_seq 指向更早的 seq。"""
    md = "# 标题\n\n## 节一\n\n" + ("正文。" * 200)
    specs = split_document(md, source="cninfo", ext="pdf")
    assert [s.seq for s in specs] == list(range(len(specs)))
    for s in specs:
        if s.parent_seq is not None:
            assert s.parent_seq < s.seq


def test_small_section_is_leaf_no_duplicate_child() -> None:
    """小 section（正文 ≤1 child、无表图）只出一个叶子块，不造重复 child。"""
    md = "## 简短一节\n\n就一句话。"
    specs = split_document(md, source="cninfo", ext="pdf")
    assert len(specs) == 1
    assert specs[0].parent_seq is None
    assert specs[0].chunk_type == "text"


def test_large_section_parent_plus_children_with_overlap() -> None:
    """大 section 出 parent + 多 child；child 目标粒度受控，相邻 child 有重叠。"""
    body = "这是第一句话。这是第二句话。这是第三句话。" * 60
    md = f"## 大节\n\n{body}"
    cfg = ChunkConfig(child_target_tokens=200, child_overlap_ratio=0.15)
    specs = split_document(md, source="cninfo", ext="pdf", cfg=cfg)
    parents = [s for s in specs if s.parent_seq is None]
    children = [s for s in specs if s.parent_seq is not None]
    assert len(parents) == 1
    assert len(children) >= 2
    # child 大小大致受控（允许一定超出，因整句不拆）
    for c in children:
        assert c.token_count <= 200 * 2
    # 重叠：相邻 child 文本首尾有公共子串
    a, b = children[0].text, children[1].text
    assert any(a[-k:] in b for k in range(20, 5, -1))


def test_parent_capped_at_max_tokens() -> None:
    """超大 section 的 parent 文本被截断到上限附近。"""
    body = "内容。" * 3000
    md = f"## 巨节\n\n{body}"
    cfg = ChunkConfig(parent_max_tokens=500, child_target_tokens=200)
    specs = split_document(md, source="cninfo", ext="pdf", cfg=cfg)
    parent = next(s for s in specs if s.parent_seq is None)
    assert estimate_tokens(parent.text) <= 550  # 上限 + 少量余量


def test_pipe_table_is_whole_chunk_not_split() -> None:
    """竖线表整块成 table chunk，不拆行。"""
    md = (
        "## 财务\n\n下表为指标：\n\n"
        "| 项目 | 2023 | 2024 |\n| --- | --- | --- |\n| 收入 | 100 | 120 |\n| 利润 | 10 | 15 |\n\n结束。"
    )
    specs = split_document(md, source="cninfo", ext="pdf")
    tables = _by_type(specs, "table")
    assert len(tables) == 1
    # 表格行都在同一 chunk 内
    assert "| 收入 | 100 | 120 |" in tables[0].text
    assert "| 利润 | 10 | 15 |" in tables[0].text
    # caption（前一行文本）被带上
    assert "下表为指标" in tables[0].text


def test_html_table_is_whole_chunk() -> None:
    md = "## 表\n\n<table>\n<tr><td>a</td><td>1</td></tr>\n<tr><td>b</td><td>2</td></tr>\n</table>"
    specs = split_document(md, source="cninfo", ext="pdf")
    tables = _by_type(specs, "table")
    assert len(tables) == 1
    assert "<table>" in tables[0].text and "</table>" in tables[0].text


def test_large_table_split_by_rows_repeats_header() -> None:
    """超大竖线表按行分块，每块重复表头。"""
    rows = "\n".join(f"| 行{i} | {i} | {i * 2} |" for i in range(100))
    md = f"## 大表\n\n| 名称 | A | B |\n| --- | --- | --- |\n{rows}"
    cfg = ChunkConfig(table_max_tokens=100)
    specs = split_document(md, source="cninfo", ext="pdf", cfg=cfg)
    tables = _by_type(specs, "table")
    assert len(tables) >= 2  # 被拆成多块
    for t in tables:
        assert "| 名称 | A | B |" in t.text  # 每块都含表头


def test_figure_chunk() -> None:
    """图片引用成 figure chunk，含 asset 路径。"""
    md = "## 图\n\n如图所示：\n\n![利润趋势](assets/fig1.png)\n\n可见增长。"
    specs = split_document(md, source="arxiv", ext="pdf")
    figs = _by_type(specs, "figure")
    assert len(figs) == 1
    assert "assets/fig1.png" in figs[0].text
    assert "利润趋势" in figs[0].text


def test_no_heading_falls_back_to_single_section() -> None:
    """无标题文档（direct txt）→ 单一隐式 section，正文照常切。"""
    md = "纯文本没有任何标题。" * 100
    specs = split_document(md, source="github", ext="txt")
    assert len(specs) >= 1
    assert all(s.chunk_type == "text" for s in specs)


def test_code_split_by_boundaries() -> None:
    """代码按顶格 def/class 边界切，chunk_type=code。"""
    code = (
        "import os\n\n"
        "def foo():\n    return 1\n\n"
        "def bar():\n    return 2\n\n"
        "class Baz:\n    def m(self):\n        pass\n"
    )
    specs = split_document(code, source="github", ext="py")
    assert specs, "应产出代码块"
    assert all(s.chunk_type == "code" for s in specs)
    # def foo / def bar / class Baz 至少切成多块
    assert len(specs) >= 3
    joined = "\n".join(s.text for s in specs)
    assert "def foo" in joined and "class Baz" in joined


def test_code_without_boundaries_falls_back() -> None:
    """无函数边界的代码回退递归切，仍为 code 类型。"""
    code = "x = 1\ny = 2\nz = 3\n" * 100
    specs = split_document(code, source="github", ext="py")
    assert specs
    assert all(s.chunk_type == "code" for s in specs)


def test_token_count_populated() -> None:
    specs = split_document("## 节\n\n" + "内容。" * 100, source="cninfo", ext="pdf")
    assert all(s.token_count > 0 for s in specs)


# ── 硬化：合并迷你 section + 表格 ≥2 行门槛（progress §5.9）──────────────
def test_tiny_sections_merged() -> None:
    """一堆迷你标题 section 被合并——治过度分段（不再每个标题一个碎块）。"""
    md = "\n\n".join(f"## 小节{i}\n\n短句{i}。" for i in range(20))
    specs = split_document(md, source="cninfo", ext="pdf")
    # 未硬化会产出 ~20 个迷你 chunk；合并后应显著更少
    assert len(specs) < 8, f"迷你 section 未被有效合并：{len(specs)} 块"
    # 合并后 chunk 不应全是极小块
    assert max(s.token_count for s in specs) >= 50


def test_tiny_sections_not_merged_when_large() -> None:
    """正常大小 section 不被合并——只治迷你块，不误伤。"""
    big = "这是一段足够长的正文内容。" * 40  # 远超 min_section_tokens
    md = f"## 甲\n\n{big}\n\n## 乙\n\n{big}"
    specs = split_document(md, source="cninfo", ext="pdf")
    parents = [s for s in specs if s.parent_seq is None]
    # 两个大 section 各自独立成 parent，不被并成一个
    assert len(parents) >= 2


def test_single_cell_html_table_folds_to_text() -> None:
    """单行 <tr> 伪表折回正文，不产出 table 块（剔除解析垃圾表）。"""
    md = "## 节\n\n<table><tr><td>项目 年末余额</td></tr></table>\n\n" + ("正文。" * 60)
    specs = split_document(md, source="cninfo", ext="pdf")
    assert not _by_type(specs, "table"), "单行伪表不应成为 table 块"


def test_single_row_pipe_table_folds_to_text() -> None:
    """只有 1 数据行的竖线伪表折回正文。"""
    md = "## 节\n\n| 项目 |\n| --- |\n\n" + ("正文内容。" * 60)
    specs = split_document(md, source="cninfo", ext="pdf")
    assert not _by_type(specs, "table")


def test_two_row_table_still_table() -> None:
    """表头 + ≥1 数据行的真表仍整块保留为 table。"""
    md = "## 节\n\n| 项 | 值 |\n| --- | --- |\n| a | 1 |\n| b | 2 |\n\n结束。"
    specs = split_document(md, source="cninfo", ext="pdf")
    tables = _by_type(specs, "table")
    assert len(tables) == 1
    assert "| a | 1 |" in tables[0].text and "| b | 2 |" in tables[0].text


# ── H1：面包屑标题前缀到可索引单元（progress §7.5 H1）────────────────────
def test_breadcrumb_prefixed_to_small_section_leaf() -> None:
    """小 section 叶子块（被 embed 的单元）带上其 section 标题。"""
    md = "## 第二节 公司治理结构\n\n本公司设立董事会，下设审计委员会。"
    specs = split_document(md, source="cninfo", ext="pdf")
    assert len(specs) == 1
    assert specs[0].text.startswith("第二节 公司治理结构")
    assert "本公司设立董事会" in specs[0].text


def test_breadcrumb_prefixed_to_children() -> None:
    """大 section 的每个 child（被 embed 的单元）都带 section 标题。"""
    body = "市场风险与信用风险需持续管理。" * 60
    md = f"## 第三节 风险因素\n\n{body}"
    cfg = ChunkConfig(child_target_tokens=200)
    specs = split_document(md, source="cninfo", ext="pdf", cfg=cfg)
    children = [s for s in specs if s.parent_seq is not None]
    assert children
    assert all(c.text.startswith("第三节 风险因素") for c in children)


def test_breadcrumb_prefixed_to_table() -> None:
    """table chunk 带上 section 标题（检索信号）。"""
    md = "## 合并资产负债表\n\n| 项 | 值 |\n| --- | --- |\n| a | 1 |\n| b | 2 |"
    specs = split_document(md, source="cninfo", ext="pdf")
    tables = _by_type(specs, "table")
    assert len(tables) == 1
    assert tables[0].text.startswith("合并资产负债表")


def test_no_heading_no_breadcrumb() -> None:
    """无标题 section 不加面包屑（不产生空前缀行）。"""
    md = "纯文本没有任何标题。" * 100
    specs = split_document(md, source="github", ext="txt")
    assert all(not s.text.startswith("\n") for s in specs)


# ── H3：超大 HTML 表按 <tr> 分块重复表头（progress §7.5 H3）──────────────
def test_large_html_table_split_by_rows_repeats_header() -> None:
    """超大 HTML 表按 <tr> 分块，每块重复首行表头。"""
    header = "<tr><td>科目</td><td>金额</td></tr>"
    rows = "".join(f"<tr><td>科目{i}</td><td>{i * 1000}</td></tr>" for i in range(200))
    md = f"## 大表\n\n<table>{header}{rows}</table>"
    cfg = ChunkConfig(table_max_tokens=100)
    specs = split_document(md, source="cninfo", ext="pdf", cfg=cfg)
    tables = _by_type(specs, "table")
    assert len(tables) >= 2, f"超大 HTML 表未被拆分：{len(tables)} 块"
    for t in tables:
        assert "<td>科目</td><td>金额</td>" in t.text  # 每块都含表头
        assert t.text.strip().startswith("大表")  # 面包屑仍在


def test_small_html_table_not_split() -> None:
    """小 HTML 表整块保留（不误拆）。"""
    md = "## 表\n\n<table><tr><td>a</td><td>1</td></tr><tr><td>b</td><td>2</td></tr></table>"
    specs = split_document(md, source="cninfo", ext="pdf")
    tables = _by_type(specs, "table")
    assert len(tables) == 1

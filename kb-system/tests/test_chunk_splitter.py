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

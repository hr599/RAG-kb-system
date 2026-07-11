"""六规则切分核心（设计文档 §4.4 / v2 §3.2），纯函数、无 DB/IO。

输入已清洗的 content.md，输出 parent-child ChunkSpec 列表。切分器是稳定接口背后的
内部实现——下游（chunks 表 / index / dedup）只消费 ChunkSpec，不关心切分算法。

六规则：
    1. MarkdownHeaderTextSplitter 按 H1–H3 切 section → parent chunk（上限 3000 token）
    2. section 内 RecursiveCharacterTextSplitter → child chunk（目标 512 token，overlap 15%）
    3. 表格：整表 + 上下各 1 行 caption 作独立 chunk（type=table），不拆行；超大表按行分块每块重复表头
    4. 图片：![](assets/..) → chunk（type=figure），关联 assets 路径
    5. 代码：按函数/类边界启发式切（type=code）
    6. child 记 parent_seq → parent_chunk_id 回填上下文

实现说明：规则1/2 是 **LangChain MarkdownHeaderTextSplitter / RecursiveCharacterTextSplitter
的忠实等价手写实现**（设计 §4.4 点名这两个类）。手写而非引入 langchain 的理由：切分器对
下游零影响（产物一致）、算法简单可离线单测、契合本仓零外部依赖风格。token 度量走
`chunk.tokenizer.estimate_tokens`（CJK 感知启发式）。规则5 的 tree-sitter 精确 AST 边界
**延后**——本实现用顶格关键字启发式，对课题 1000 份 github 代码足够（README 标注）。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from chunk.tokenizer import estimate_tokens

# ── 配置 ──────────────────────────────────────────────────────────────
DEFAULT_PARENT_MAX_TOKENS = 3000
DEFAULT_CHILD_TARGET_TOKENS = 512
DEFAULT_CHILD_OVERLAP_RATIO = 0.15
DEFAULT_TABLE_MAX_TOKENS = 512
# 硬化：token 数 < 此值的 section 合并进相邻 section（治 cninfo fast-path 过度分段，
# 碎块率 47.7%→目标 <15%）。见 progress §5.9。
DEFAULT_MIN_SECTION_TOKENS = 200
# 硬化：竖线/HTML 表至少 2 行（表头+≥1 数据行）才算独立 table，否则折回正文——
# 剔除解析产出的单行/单格"伪表"（如 <table><tr><td>项目</td></tr></table>）。
MIN_TABLE_ROWS = 2

# 递归字符切分的分隔符优先级（忠实复刻 langchain：先段、后行、再中英句界、再词、最后逐字）
_RECURSIVE_SEPARATORS = ["\n\n", "\n", "。", "！", "？", "; ", ". ", " ", ""]

# 走"代码路径"的扩展名（规则5）。其余 direct 文本/markdown 走普通 text 路径。
_CODE_EXTS = {
    "py",
    "js",
    "ts",
    "jsx",
    "tsx",
    "java",
    "go",
    "rs",
    "c",
    "h",
    "cpp",
    "hpp",
    "cc",
    "cs",
    "rb",
    "php",
    "swift",
    "kt",
    "scala",
    "sh",
    "bash",
    "sql",
    "r",
}

# 顶格（无缩进）代码边界关键字（规则5 启发式，替代 tree-sitter）
_CODE_BOUNDARY_RE = re.compile(
    r"^(?:"
    r"def |async def |class |func |function |"
    r"public |private |protected |static |export |"
    r"const |var |let |type |interface |struct |enum |impl |fn |"
    r"module |package "
    r")"
)

# markdown 竖线表格行：以 | 开头结尾（去空白后）
_PIPE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
# markdown 表分隔行：| --- | --- |
_PIPE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{2,}.*$")
# 图片引用：![alt](path)
_IMAGE_RE = re.compile(r"!\[(?P<alt>[^\]]*)\]\((?P<path>[^)]*)\)")
# H1–H3 标题行
_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+?)\s*$")
# HTML 表行（<tr>...</tr>），H3 超大 HTML 表按行分块用
_HTML_TR_RE = re.compile(r"<tr\b.*?</tr>", re.IGNORECASE | re.DOTALL)


def _breadcrumb(heading: str | None) -> str:
    """从 section 标题行派生面包屑前缀（去 # 标记）；无标题返回空串。

    H1（§7.5 审视）：section 标题不进 body_lines，若不显式前缀到 child/leaf/table，
    实际被 embed 的单元就丢了最强查询信号（如「风险因素」「合并资产负债表」）。
    仅取直接 section 标题；祖先链 H1>H2>H3 记为后续增强。
    """
    if not heading:
        return ""
    return heading.lstrip("#").strip()


def _with_breadcrumb(crumb: str, text: str) -> str:
    """把面包屑标题前缀到 chunk 文本（crumb 为空则原样返回）。"""
    return f"{crumb}\n{text}" if crumb else text


@dataclass
class ChunkConfig:
    """切分参数（从 Settings 取，或用默认）。"""

    parent_max_tokens: int = DEFAULT_PARENT_MAX_TOKENS
    child_target_tokens: int = DEFAULT_CHILD_TARGET_TOKENS
    child_overlap_ratio: float = DEFAULT_CHILD_OVERLAP_RATIO
    table_max_tokens: int = DEFAULT_TABLE_MAX_TOKENS
    min_section_tokens: int = DEFAULT_MIN_SECTION_TOKENS

    @classmethod
    def from_settings(cls, settings) -> ChunkConfig:  # type: ignore[no-untyped-def]
        """从 ingest.config.Settings 构造（字段缺省则回退默认，向后兼容）。"""
        return cls(
            parent_max_tokens=getattr(
                settings, "chunk_parent_max_tokens", DEFAULT_PARENT_MAX_TOKENS
            ),
            child_target_tokens=getattr(
                settings, "chunk_child_target_tokens", DEFAULT_CHILD_TARGET_TOKENS
            ),
            child_overlap_ratio=getattr(
                settings, "chunk_child_overlap_ratio", DEFAULT_CHILD_OVERLAP_RATIO
            ),
            table_max_tokens=getattr(settings, "chunk_table_max_tokens", DEFAULT_TABLE_MAX_TOKENS),
            min_section_tokens=getattr(
                settings, "chunk_min_section_tokens", DEFAULT_MIN_SECTION_TOKENS
            ),
        )


@dataclass
class ChunkSpec:
    """单个 chunk 规格（切分产物，不含 uuid/doc_id —— 那是 core 层的事）。

    seq: 文档内序号（0 起）。parent_seq: 父 chunk 的 seq，None 表示自身即顶层/叶子。
    chunk_type: text/table/figure/code。token_count: 估算 token 数。
    """

    seq: int
    parent_seq: int | None
    text: str
    chunk_type: str
    token_count: int


# ── 内部：section 结构 ────────────────────────────────────────────────
@dataclass
class _Section:
    """一个 H1–H3 section：标题行（可空）+ 正文行（不含标题）。"""

    heading: str | None  # 完整标题行，如 "## 第二节 公司简介"；无标题段为 None
    body_lines: list[str]

    @property
    def full_text(self) -> str:
        parts = ([self.heading] if self.heading else []) + self.body_lines
        return "\n".join(parts).strip()


def _split_sections(md: str) -> list[_Section]:
    """规则1 前半：按 H1–H3 标题把文档切成 section。

    标题行归入其所引导的 section。首个标题前的内容归入一个 heading=None 的前导 section。
    """
    sections: list[_Section] = []
    current = _Section(heading=None, body_lines=[])
    started = False  # 前导 section 是否已有内容/是否需要保留

    for line in md.splitlines():
        if _HEADING_RE.match(line.strip()):
            # 遇到标题：结束当前 section（若非空），开新 section
            if current.heading is not None or current.body_lines:
                sections.append(current)
            current = _Section(heading=line.strip(), body_lines=[])
            started = True
        else:
            current.body_lines.append(line)
            started = True

    if started and (current.heading is not None or any(x.strip() for x in current.body_lines)):
        sections.append(current)

    # 全空文档 → 无 section
    return [s for s in sections if s.heading is not None or any(x.strip() for x in s.body_lines)]


def _merge_tiny_sections(sections: list[_Section], floor: int) -> list[_Section]:
    """硬化：贪心合并 token 数 < floor 的迷你 section（治过度分段）。

    根因：fast.py 字号/序号启发式把大量短行升成标题 → 每个标题一个迷你 section →
    迷你叶子 chunk（cninfo 碎块率 47.7%）。这里在切 chunk 前把连续小 section 合并到
    ≥ floor：被并入的 section 标题作为普通行保留在正文里（不丢结构、不再单独成块）。

    行为：正常大小的 section（≥floor）原样保留、不被合并；只有小 section 才向后攒、
    攒够 floor 即成一段；末尾残余小段并入前一段。
    """
    if not sections:
        return sections
    merged: list[_Section] = []
    buf: _Section | None = None
    for sec in sections:
        if buf is None:
            buf = _Section(heading=sec.heading, body_lines=list(sec.body_lines))
        else:
            # 把 sec 追加进 buf：其标题降级为正文里的一行（保留可读结构）
            add = ([sec.heading] if sec.heading else []) + sec.body_lines
            buf.body_lines.extend(["", *add])
        if estimate_tokens(buf.full_text) >= floor:
            merged.append(buf)
            buf = None
    if buf is not None:
        if merged and estimate_tokens(buf.full_text) < floor:
            prev = merged[-1]
            add = ([buf.heading] if buf.heading else []) + buf.body_lines
            prev.body_lines.extend(["", *add])
        else:
            merged.append(buf)
    return merged


# ── 内部：从 section body 分离表格 / 图片 / 正文 ─────────────────────
@dataclass
class _Block:
    kind: str  # "text" / "table" / "figure"
    text: str


def _extract_blocks(body_lines: list[str]) -> list[_Block]:
    """规则3/4：把 body 顺序切成 text / table / figure 块。

    - 竖线表：连续的 | ... | 行（含 --- 分隔行）聚成一个 table 块，带前后各 1 行 caption。
    - HTML 表：<table> ... </table> 之间聚成一个 table 块。
    - 图片行：![](..) 独占一 figure 块。
    - 其余：累积为 text 块（遇到表/图边界断开）。
    """
    blocks: list[_Block] = []
    text_buf: list[str] = []
    i = 0
    n = len(body_lines)

    def flush_text() -> None:
        if text_buf:
            joined = "\n".join(text_buf).strip()
            if joined:
                blocks.append(_Block("text", joined))
            text_buf.clear()

    while i < n:
        line = body_lines[i]
        stripped = line.strip()

        # 图片行（整行仅一个图片引用）
        if stripped and _IMAGE_RE.fullmatch(stripped):
            flush_text()
            m = _IMAGE_RE.fullmatch(stripped)
            assert m is not None
            alt = m.group("alt").strip()
            path = m.group("path").strip()
            cap = f"[图片] {alt}".strip() if alt else "[图片]"
            blocks.append(_Block("figure", f"{cap} (asset: {path})"))
            i += 1
            continue

        # HTML 表格
        if stripped.lower().startswith("<table"):
            tbl_start = i
            tbl = []
            while i < n and "</table>" not in body_lines[i].lower():
                tbl.append(body_lines[i])
                i += 1
            if i < n:  # 收尾 </table> 行
                tbl.append(body_lines[i])
                i += 1
            tbl_text = "\n".join(tbl)
            # 硬化：<2 个 <tr>（无数据行的伪表）折回正文，不单独成 table 块
            if tbl_text.lower().count("<tr") < MIN_TABLE_ROWS:
                text_buf.extend(body_lines[tbl_start:i])
            else:
                flush_text()
                blocks.append(_Block("table", tbl_text.strip()))
            continue

        # 竖线表格（至少一行 | ... |，通常紧跟 --- 分隔行）
        if _PIPE_ROW_RE.match(line):
            tbl_start = i
            tbl = []
            while i < n and _PIPE_ROW_RE.match(body_lines[i]):
                tbl.append(body_lines[i].rstrip())
                i += 1
            # 硬化：数据行（非 --- 分隔行）< 2 的伪表折回正文
            data_rows = [r for r in tbl if not _PIPE_SEP_RE.match(r.strip())]
            if len(data_rows) < MIN_TABLE_ROWS:
                text_buf.extend(body_lines[tbl_start:i])
                continue
            # caption：往回找最近的非空文本行（跳过空行）
            caption_before = next((t.strip() for t in reversed(text_buf) if t.strip()), "")
            flush_text()
            # caption：往后找最近的非空非表格行（跳过空行）
            caption_after = ""
            j = i
            while j < n and not body_lines[j].strip():
                j += 1
            if j < n and not _PIPE_ROW_RE.match(body_lines[j]):
                caption_after = body_lines[j].strip()
            table_text = "\n".join(tbl).strip()
            if caption_before:
                table_text = f"{caption_before}\n{table_text}"
            if caption_after:
                table_text = f"{table_text}\n{caption_after}"
            blocks.append(_Block("table", table_text))
            continue

        text_buf.append(line)
        i += 1

    flush_text()
    return blocks


# ── 内部：递归字符切分（忠实等价 langchain RecursiveCharacterTextSplitter）──
def _split_by_separator(text: str, sep: str) -> list[str]:
    if sep == "":
        return list(text)
    # 保留分隔符语义：按 sep 切，过滤空片
    return [p for p in text.split(sep) if p != ""]


def _merge_splits(splits: list[str], sep: str, size: int, overlap: int) -> list[str]:
    """把小片按 sep 合并成 ≤ size 的块，块间保留 overlap（复刻 langchain _merge_splits）。"""
    sep_len = estimate_tokens(sep)
    docs: list[str] = []
    current: list[str] = []
    total = 0
    for d in splits:
        dlen = estimate_tokens(d)
        # 加入 d 会超 size 且当前非空 → 收束当前块，按 overlap 回退
        if current and total + dlen + (sep_len if current else 0) > size:
            docs.append(sep.join(current))
            while current and total > overlap:
                total -= estimate_tokens(current[0]) + (sep_len if len(current) > 1 else 0)
                current.pop(0)
        current.append(d)
        total += dlen + (sep_len if len(current) > 1 else 0)
    if current:
        docs.append(sep.join(current))
    return [d for d in docs if d.strip()]


def _recursive_split(text: str, size: int, overlap: int, separators: list[str]) -> list[str]:
    """递归字符切分：选首个命中的分隔符切分，超大片用后续分隔符递归。"""
    # 选分隔符
    sep = separators[-1]
    remaining = separators[-1:]
    for i, s in enumerate(separators):
        if s == "":
            sep = s
            remaining = []
            break
        if s in text:
            sep = s
            remaining = separators[i + 1 :]
            break

    splits = _split_by_separator(text, sep)

    final: list[str] = []
    good: list[str] = []  # 累积可直接合并的小片
    for piece in splits:
        if estimate_tokens(piece) <= size:
            good.append(piece)
        else:
            if good:
                final.extend(_merge_splits(good, sep, size, overlap))
                good = []
            if remaining:
                final.extend(_recursive_split(piece, size, overlap, remaining))
            else:
                final.append(piece)  # 无更细分隔符，只能整片保留（罕见超长 token 串）
    if good:
        final.extend(_merge_splits(good, sep, size, overlap))
    return final


def _truncate_tokens(text: str, max_tokens: int) -> str:
    """把文本截断到约 max_tokens（parent 上限）。CJK 逐字、其余按 4 字符/token 估算。"""
    if estimate_tokens(text) <= max_tokens:
        return text
    # 线性累积到上限
    acc = 0
    out: list[str] = []
    for ch in text:
        acc += estimate_tokens(ch)
        if acc > max_tokens:
            break
        out.append(ch)
    return "".join(out).rstrip()


# ── 内部：表格超大按行分块（规则3 后半）──────────────────────────────
def _split_large_html_table(table_text: str, size: int) -> list[str]:
    """H3：超大 HTML 表按 <tr> 分块，每块重复首行（表头）。

    MinerU 财报 HTML 表可达数千 token——作单个 dense 向量是劣质检索单元。首个 <tr>
    视为表头行，随后数据行按 size 攒块、每块用 `<table>{表头}{数据行}</table>` 包裹。
    无法解析出 ≥3 行则整块返回（不误拆）。
    """
    rows = _HTML_TR_RE.findall(table_text)
    if len(rows) < 3:
        return [table_text]
    header = rows[0]
    header_tokens = estimate_tokens(header)
    wrap = lambda body_rows: f"<table>{header}{''.join(body_rows)}</table>"  # noqa: E731
    out: list[str] = []
    cur: list[str] = []
    cur_tokens = header_tokens
    for row in rows[1:]:
        rtok = estimate_tokens(row)
        if cur and cur_tokens + rtok > size:
            out.append(wrap(cur))
            cur = []
            cur_tokens = header_tokens
        cur.append(row)
        cur_tokens += rtok
    if cur:
        out.append(wrap(cur))
    return out


def _split_large_table(table_text: str, size: int) -> list[str]:
    """超大表按行分块，每块重复表头。竖线表按 | 行、HTML 表按 <tr>；非标准表整块返回。"""
    if estimate_tokens(table_text) <= size:
        return [table_text]
    # H3：HTML 表走 <tr> 分块
    if "<table" in table_text.lower():
        return _split_large_html_table(table_text, size)
    lines = table_text.splitlines()
    pipe_rows = [ln for ln in lines if _PIPE_ROW_RE.match(ln)]
    if len(pipe_rows) < 3:
        return [table_text]  # 非标准竖线表或太小，不拆
    # 表头：首行 +（若第二行是分隔行）分隔行
    header = [pipe_rows[0]]
    data_start = 1
    if len(pipe_rows) > 1 and _PIPE_SEP_RE.match(pipe_rows[1].strip()):
        header.append(pipe_rows[1])
        data_start = 2
    header_text = "\n".join(header)
    header_tokens = estimate_tokens(header_text)

    out: list[str] = []
    cur: list[str] = []
    cur_tokens = header_tokens
    for row in pipe_rows[data_start:]:
        rtok = estimate_tokens(row) + 1
        if cur and cur_tokens + rtok > size:
            out.append(header_text + "\n" + "\n".join(cur))
            cur = []
            cur_tokens = header_tokens
        cur.append(row)
        cur_tokens += rtok
    if cur:
        out.append(header_text + "\n" + "\n".join(cur))
    return out


# ── 内部：代码按边界切（规则5 启发式）────────────────────────────────
def _split_code(text: str, size: int, overlap: int) -> list[str]:
    """按顶格函数/类边界切代码；无边界回退递归字符切。"""
    lines = text.splitlines()
    boundaries = [i for i, ln in enumerate(lines) if _CODE_BOUNDARY_RE.match(ln)]
    if not boundaries:
        return _recursive_split(text, size, overlap, _RECURSIVE_SEPARATORS)

    # 首个边界前的前导（import/注释等）归第一块
    segments: list[str] = []
    starts = boundaries[:]
    if starts[0] != 0:
        starts = [0, *starts]
    for idx, start in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        seg = "\n".join(lines[start:end]).strip()
        if seg:
            segments.append(seg)
    return segments


# ── 主入口 ────────────────────────────────────────────────────────────
def split_document(
    content_md: str,
    *,
    source: str,
    ext: str | None = None,
    cfg: ChunkConfig | None = None,
) -> list[ChunkSpec]:
    """把 content.md 切成 parent-child ChunkSpec 列表（六规则）。

    Args:
        content_md: 已清洗的 markdown 正文。
        source: 来源（cninfo/arxiv/github/office_synth），用于路径判定。
        ext: 扩展名（判代码路径；None 则按 markdown 处理）。
        cfg: 切分参数（None 用默认）。

    Returns:
        ChunkSpec 列表，seq 连续从 0；parent 在其 child 之前。空文档返回 []。
    """
    cfg = cfg or ChunkConfig()
    size = cfg.child_target_tokens
    overlap = max(1, int(size * cfg.child_overlap_ratio))

    if not content_md or not content_md.strip():
        return []

    specs: list[ChunkSpec] = []
    seq = 0

    def emit(text: str, chunk_type: str, parent_seq: int | None) -> int:
        nonlocal seq
        text = text.strip()
        spec = ChunkSpec(
            seq=seq,
            parent_seq=parent_seq,
            text=text,
            chunk_type=chunk_type,
            token_count=estimate_tokens(text),
        )
        specs.append(spec)
        seq += 1
        return spec.seq

    # 规则5：代码路径（direct 的代码文件）——整档按边界切，不做 header/section
    if ext and ext.lower() in _CODE_EXTS:
        for seg in _split_code(content_md, size, overlap):
            emit(seg, "code", None)
        return specs

    # 规则1：按 H1–H3 切 section，再硬化合并迷你 section（治过度分段）
    sections = _split_sections(content_md)
    sections = _merge_tiny_sections(sections, cfg.min_section_tokens)
    if not sections:
        return specs

    for section in sections:
        blocks = _extract_blocks(section.body_lines)
        text_body = "\n\n".join(b.text for b in blocks if b.kind == "text").strip()
        children_texts = (
            _recursive_split(text_body, size, overlap, _RECURSIVE_SEPARATORS) if text_body else []
        )
        # H1：面包屑标题——前缀到实际被 embed 的单元（child/leaf/table），figure 不索引不加，
        # parent 用 full_text（本就含标题）不重复加。
        crumb = _breadcrumb(section.heading)

        has_media = any(b.kind in ("table", "figure") for b in blocks)
        multi_child = len(children_texts) > 1

        if multi_child or has_media:
            # 大 section 或含表/图：建 section parent（capped）+ 子块
            parent_seq = emit(
                _truncate_tokens(section.full_text, cfg.parent_max_tokens), "text", None
            )
            # 规则2：正文 child（前缀面包屑标题）
            for ct in children_texts:
                emit(_with_breadcrumb(crumb, ct), "text", parent_seq)
            # 规则3/4：表格 / 图片（按 body 出现顺序）
            for b in blocks:
                if b.kind == "table":
                    for piece in _split_large_table(b.text, cfg.table_max_tokens):
                        emit(_with_breadcrumb(crumb, piece), "table", parent_seq)
                elif b.kind == "figure":
                    emit(b.text, "figure", parent_seq)
        else:
            # 小 section（正文 ≤1 child、无表图）：parent 即叶子，不再造重复 child
            if children_texts:
                leaf_text = _with_breadcrumb(crumb, children_texts[0])
            else:
                leaf_text = section.full_text  # 仅标题无正文：full_text 已含标题，不重复前缀
            emit(leaf_text, "text", None)

    return specs


__all__ = [
    "ChunkConfig",
    "ChunkSpec",
    "split_document",
]

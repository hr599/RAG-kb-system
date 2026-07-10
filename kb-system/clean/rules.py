"""文档级清洗规则（作用于解析产出的 content.md）。

每条规则是纯函数：输入 markdown 字符串，返回 (cleaned, RuleStats)。
不依赖外部服务，可独立单测。

设计约束：所有规则不得破坏 H1–H3 标题结构（下游 chunking 规则1 依赖）。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

# 清洗标志位（与 documents.cleaning_flags 对应）
FLAG_HEADER_FOOTER = 1  # 去页眉页脚
FLAG_GARBLED = 2  # 去乱码
FLAG_EMPTY_BLOCK = 4  # 过滤空块
FLAG_DEDUP_KEEP = 8  # 近似去重保留（dedup 模块用）
FLAG_CLEANED = 16  # 已清洗标记（无条件置位，与"命中了哪些规则"解耦，用于幂等判定）

# 默认阈值（可配置，实际数据复核后调参）
MIN_CONTENT_CHARS = 100  # 规则4：正文 < 此值则整文档丢弃
HEADER_FOOTER_MIN_REPEAT = 3  # 规则1：行重复出现 ≥ 此值视为页眉页脚
# 规则1：只有 8 ≤ 长度 ≤ 此上限的重复行才算页眉页脚候选。上限护栏是实跑复核后加的——
# 年报里会计政策句/附注/表格行本就合法重复（解析后无"页"概念，频次去重会误删），
# 长行几乎必是实质内容而非版面家具，故设长度上限保护它们。
HEADER_FOOTER_MAX_LEN = 40
DUP_PARA_MIN_LEN = 20  # 规则5：段落长度 ≥ 此值才参与去重（太短的重复保留）


@dataclass
class RuleStats:
    """单条规则的清洗统计。"""

    rule_name: str
    flag: int = 0  # 对应的 cleaning_flags 位
    changed: bool = False  # 是否实际修改了内容
    removed_lines: int = 0
    removed_chars: int = 0
    detail: dict[str, int] = field(default_factory=dict)


def _split_lines(md: str) -> list[str]:
    """按行切分，保留行尾标识以便重组。"""
    return md.splitlines(keepends=True)


def _join_lines(lines: list[str]) -> str:
    return "".join(lines)


# ──────────────────────────────────────────────────────────────────
# 规则 1：去重复页眉页脚
# ──────────────────────────────────────────────────────────────────
def remove_header_footer(md: str) -> tuple[str, RuleStats]:
    """检测跨页高频重复行（年报页眉页脚特征），保留首次出现，后续删除。

    判定：非空非标题行，在文档中出现次数 ≥ HEADER_FOOTER_MIN_REPEAT。
    典型场景：cninfo 年报每页都有的"XX公司 2024年年度报告"页眉、页码行。
    """
    stats = RuleStats(rule_name="remove_header_footer", flag=FLAG_HEADER_FOOTER)
    lines = _split_lines(md)

    # 统计每行（去空白后）出现次数
    line_counts: Counter[str] = Counter()
    for line in lines:
        stripped = line.strip()
        # 跳过空行、标题行（# 开头）、markdown/HTML 表格行（|、<）、代码围栏
        if (
            not stripped
            or stripped.startswith("#")
            or stripped.startswith("|")
            or stripped.startswith("<")
            or stripped.startswith("```")
        ):
            continue
        # 只统计"版面家具"长度区间的行（避免误杀短词；上限保护会计政策句/附注/表格等
        # 合法重复的长实质内容——实跑复核发现全文频次去重会误删它们）
        if HEADER_FOOTER_MAX_LEN >= len(stripped) >= 8:
            line_counts[stripped] += 1

    # 找出高频重复行（页眉页脚候选）
    repeated = {line for line, cnt in line_counts.items() if cnt >= HEADER_FOOTER_MIN_REPEAT}
    if not repeated:
        return md, stats

    # 保留首次出现，后续删除
    seen: set[str] = set()
    cleaned: list[str] = []
    for line in lines:
        stripped = line.strip()
        if stripped in repeated:
            if stripped in seen:
                stats.removed_lines += 1
                continue  # 跳过重复的
            seen.add(stripped)
        cleaned.append(line)

    stats.changed = stats.removed_lines > 0
    stats.detail["repeated_patterns"] = len(repeated)
    return _join_lines(cleaned), stats


# ──────────────────────────────────────────────────────────────────
# 规则 1b：去页码版面家具（兜底）
# ──────────────────────────────────────────────────────────────────
# 整行页码/页码标题。FastParser 已在源头（parse/parsers/fast.py）丢弃这类家具，
# 本规则是兜底：VLM 产出的残留、其他页码格式、以及非本项目解析器的产物。
# 兼容 markdown 标题前缀（#{0,3}）——历史产出里页码曾被误升成 ### 标题。
_PAGE_FURNITURE_LINE_RE = re.compile(
    r"^#{0,3}\s*(?:"
    r"\d{1,4}\s*/\s*\d{1,4}"  # "1 / 264"
    r"|第\s*\d{1,4}\s*页(?:\s*/?\s*共\s*\d{1,4}\s*页)?"  # "第 3 页" / "第3页/共264页"
    r"|[-—]\s*\d{1,4}\s*[-—]"  # "- 5 -" 居中页码
    r")\s*$"
)


def remove_page_furniture(md: str) -> tuple[str, RuleStats]:
    """删除整行页码/页码标题（版面家具，无检索价值且污染标题结构）。

    与规则1（跨页高频重复行）互补：页码每页不同、频率去重抓不住，需模式匹配。
    只删「整行即页码」的行（$ 锚定），不误伤正文里含 "3/4" 的句子。
    """
    stats = RuleStats(rule_name="remove_page_furniture", flag=FLAG_HEADER_FOOTER)
    lines = _split_lines(md)
    cleaned: list[str] = []
    for line in lines:
        if _PAGE_FURNITURE_LINE_RE.match(line.strip()):
            stats.removed_lines += 1
            continue
        cleaned.append(line)
    stats.changed = stats.removed_lines > 0
    return _join_lines(cleaned), stats


# ──────────────────────────────────────────────────────────────────
# 规则 2：去乱码 / 控制字符
# ──────────────────────────────────────────────────────────────────
# 允许的 Unicode 类别：字母/数字/标点/符号/空格。过滤控制符、格式符、零宽字符等。
_GARBLED_CHAR_RE = re.compile(
    "["  # noqa: E501
    "\u0000-\u0008\u000b\u000c\u000e-\u001f"  # C0 控制符（除 tab/newline）
    "\u007f-\u009f"  # DEL + C1 控制符
    "\u200b-\u200f"  # 零宽字符（零宽空格/连字/不连字/左右标记）
    "\u2028\u2029"  # 行/段分隔符
    "\ufeff"  # BOM / 零宽不换行空格
    "]"
)


# 全角 ASCII 区（U+FF01–FF5E）到半角的码位偏移
_FULLWIDTH_OFFSET = 0xFEE0


def _fold_fullwidth_alnum(s: str) -> str:
    """只把全角字母/数字/全角空格折成半角，保留中文标点原样。

    刻意不用 unicodedata.normalize("NFKC")：NFKC 会把全角 ASCII 区的标点
    `，：；（）％！？`（U+FF01–FF5E）也折成半角 `,:;()%!?`，但 CJK 标点
    `。、《》""`（U+3000 区）保持全角 → 中文句子里 `,` 与 `。、` 混用，
    既不自然、又在引用展示时显得坏掉。这里只折 alnum + 全角空格。
    """
    out: list[str] = []
    for ch in s:
        o = ord(ch)
        if 0xFF21 <= o <= 0xFF3A or 0xFF41 <= o <= 0xFF5A or 0xFF10 <= o <= 0xFF19:
            out.append(chr(o - _FULLWIDTH_OFFSET))  # 全角 A-Z / a-z / 0-9 → 半角
        elif o == 0x3000:  # 全角空格 → 半角空格
            out.append(" ")
        else:
            out.append(ch)
    return "".join(out)


def remove_garbled_chars(
    md: str, normalize_fullwidth: bool = True, squeeze_whitespace: bool = True
) -> tuple[str, RuleStats]:
    """过滤非打印字符、控制符、零宽字符（OCR/PDF 提取常见噪声）。

    保留：tab(\t)、换行(\n)、回车(\r)、常用标点、中文、字母数字。
    典型场景：arxiv/cninfo PDF 提取出的零宽字符、损坏文本层的乱码占位。

    Args:
        normalize_fullwidth: 是否把全角字母/数字/空格折成半角（ＡＢＣ１２３→ABC123）。
            中文文档开（字母数字归一有益）；代码（伤全角字面量/grep）与公式
            （改写 math-italic/上下标）关闭。注意：不用 NFKC——NFKC 会连中文全角
            标点 `，：；（）` 一起折成 ASCII，与保留全角的 `。、《》` 混用、破坏中文
            行文一致性（见 _fold_fullwidth_alnum）。这里只折字母数字，保标点。
        squeeze_whitespace: 是否压缩连续空白（多空格→2、多空行→3）。
            代码档必须关（缩进敏感：Python/YAML/嵌套块的 ≥3 空格缩进会被压平，
            既伤可读率也伤 M4 grep 精确匹配）。仅去控制/零宽字符时传 False。
    """
    stats = RuleStats(rule_name="remove_garbled_chars", flag=FLAG_GARBLED)
    original_len = len(md)

    # 1. 删除控制/零宽字符（所有来源都做，无副作用）
    cleaned = _GARBLED_CHAR_RE.sub("", md)

    # 2. 全角字母/数字/空格 → 半角（只折 alnum，保留中文标点）——按来源可关
    if normalize_fullwidth:
        cleaned = _fold_fullwidth_alnum(cleaned)

    # 3. 清理连续空白（被删除字符留下的空隙）——代码档关闭以保缩进原貌
    if squeeze_whitespace:
        cleaned = re.sub(r"[ \t]{3,}", "  ", cleaned)  # 连续空格压缩为2个
        cleaned = re.sub(r"\n{4,}", "\n\n\n", cleaned)  # 连续空行压缩为3个

    stats.removed_chars = original_len - len(cleaned)
    # 按内容是否变化判定，而非仅长度差：全角→半角折叠是等长替换（removed_chars=0），
    # 若只看长度会漏判 changed、GARBLED 标志不置位。
    stats.changed = cleaned != md
    return cleaned, stats


# ──────────────────────────────────────────────────────────────────
# 规则 3：规整标题层级
# ──────────────────────────────────────────────────────────────────
# 修复破碎的 markdown 标题，保证 chunking 规则1（MarkdownHeaderTextSplitter）可用
# 标题后紧跟空行修复（标题与正文间应有空行）
_HEADING_NO_NEWLINE = re.compile(r"(^(#{1,3})\s+.+?)\n(?=[^\n#])", re.MULTILINE)


def normalize_headings(md: str) -> tuple[str, RuleStats]:
    """规整 H1–H3 标题：确保标题后有空行、修复 # 与文字间无空格。

    保证 MarkdownHeaderTextSplitter 能正确按 H1–H3 切 section。
    """
    stats = RuleStats(rule_name="normalize_headings", flag=0)  # 不单独置位（结构性修复）
    original = md

    # 1. 修复 "#标题"（# 与文字间无空格）→ "# 标题"
    md = re.sub(r"^(#{1,3})([^\s#])", r"\1 \2", md, flags=re.MULTILINE)

    # 2. 标题行后确保空行（标题与紧跟的非标题正文间补空行）
    md = _HEADING_NO_NEWLINE.sub(r"\1\n\n", md)

    # 3. 相邻标题间空行规整（## A 后紧跟 ## B 时，压掉多余空行为单一空行）。
    #    注意：两个标题都保留——这里只规整间距，不删除任何标题（删标题会破坏
    #    chunking 依赖的 H1–H3 结构）。
    md = re.sub(
        r"(\n#{1,3}\s+[^\n]+\n)\s*(\n#{1,3}\s+[^\n]+\n)",
        r"\1\2",
        md,
    )

    stats.changed = md != original
    return md, stats


# ──────────────────────────────────────────────────────────────────
# 规则 4：过滤空/过短文档（判定函数，不修改内容）
# ──────────────────────────────────────────────────────────────────
def is_too_short(md: str, min_chars: int = MIN_CONTENT_CHARS) -> bool:
    """判定文档清洗后正文是否过短（应丢弃）。

    计算逻辑：去除 markdown 语法标记（#、|、*、代码围栏）后的纯文本字符数。
    典型场景：github 空 README、单行配置文件、仅含页眉的文档。
    """
    # 去除标题标记、表格分隔、列表符号、代码围栏、链接 URL
    text = re.sub(r"^#{1,6}\s+", "", md, flags=re.MULTILINE)  # 标题 #
    text = re.sub(r"^\s*[\|\-\*\+]\s*", "", text, flags=re.MULTILINE)  # 表格/列表
    text = re.sub(r"```[^\n]*", "", text)  # 代码围栏
    text = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", text)  # 链接 [text](url) → text
    text = re.sub(r"\s+", "", text)  # 所有空白
    return len(text) < min_chars


# ──────────────────────────────────────────────────────────────────
# 规则 5：去重复段落
# ──────────────────────────────────────────────────────────────────
def remove_duplicate_paragraphs(md: str) -> tuple[str, RuleStats]:
    """文档内重复段落保留首处（免责声明、模板段重复）。

    判定：长度 ≥ DUP_PARA_MIN_LEN 的段落，在文档中出现 >1 次。
    典型场景：office_synth 重复模板段、cninfo 重复免责声明。
    """
    stats = RuleStats(rule_name="remove_duplicate_paragraphs", flag=0)
    # 按空行切段落
    paragraphs = re.split(r"\n\s*\n", md)
    if len(paragraphs) <= 1:
        return md, stats

    seen: set[str] = set()
    cleaned: list[str] = []
    for para in paragraphs:
        normalized = para.strip()
        # 豁免标题段：跨 section 合法重复的长标题若被删，会破坏 chunking 依赖的
        # H1–H3 结构（与 remove_header_footer 的 `#` 豁免保持一致）。
        if len(normalized) >= DUP_PARA_MIN_LEN and not normalized.startswith("#"):
            if normalized in seen:
                stats.removed_lines += normalized.count("\n") + 1
                continue  # 跳过重复段落
            seen.add(normalized)
        cleaned.append(para)

    result = "\n\n".join(cleaned)
    stats.changed = result != md
    stats.detail["unique_paragraphs"] = len(seen)
    return result, stats


# ──────────────────────────────────────────────────────────────────
# 规则 6：繁简归一（可选，懒导入 opencc）
# ──────────────────────────────────────────────────────────────────
_OPCONVERTER = None


def traditional_to_simplified(md: str) -> tuple[str, RuleStats]:
    """繁→简转换（opencc-python-reimplemented），中文 BM25 质量杠杆。

    可选规则：依赖 opencc，未安装时跳过（返回原文，不报错）。
    典型场景：cninfo 国标/政策文件可能含繁体。
    """
    stats = RuleStats(rule_name="traditional_to_simplified", flag=0)
    global _OPCONVERTER
    try:
        if _OPCONVERTER is None:
            from opencc import OpenCC  # type: ignore[import-untyped]

            _OPCONVERTER = OpenCC("t2s")  # 繁→简
        cleaned = _OPCONVERTER.convert(md)
        stats.changed = cleaned != md
        return cleaned, stats
    except ImportError:
        # opencc 未安装，跳过（可选规则）
        stats.detail["skipped"] = 1
        return md, stats


__all__ = [
    "DUP_PARA_MIN_LEN",
    "FLAG_CLEANED",
    "FLAG_DEDUP_KEEP",
    "FLAG_EMPTY_BLOCK",
    "FLAG_GARBLED",
    "FLAG_HEADER_FOOTER",
    "HEADER_FOOTER_MAX_LEN",
    "HEADER_FOOTER_MIN_REPEAT",
    "MIN_CONTENT_CHARS",
    "RuleStats",
    "is_too_short",
    "normalize_headings",
    "remove_duplicate_paragraphs",
    "remove_garbled_chars",
    "remove_header_footer",
    "remove_page_furniture",
    "traditional_to_simplified",
]

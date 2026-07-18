"""grep 确定性路由器（设计 §5.3 触发策略①：路由器规则，不靠模型自觉）。

识别三类"精确匹配信号"，命中则建议走 ES match_phrase grep 路径（而非 BM25 分词召回）：
    1. 引号包裹串（中文「」/英文""）——用户明确要精确匹配的内容
    2. 代码标识符（snake_case / camelCase / dotted.path）——BM25 分词后打散，召回弱
    3. 字母数字混合编号（RTX4050、IPv6、ERR-4021、ISO-9001）——同上，分词器处理不好

纯函数、无 IO。设计 §5.3 的 agent tool-calling 形态（@tool grep_documents）经调研确认有
轻量替代：确定性路由 + ES match_phrase 即可覆盖 M4 DoD（编号类 50 条 ≥95%），不依赖
LLM function calling（deepseek-v4-pro 推理模型 FC 行为未验证，风险高）。

grep 结果与 BM25+dense 并列进 RRF 融合（retrieval/core.py），三层 ACL 由 search_phrase
的同款 filter 继承（不绕过）。
"""

from __future__ import annotations

import re

# ── 信号正则（should_grep + extract_phrase 共用，审视 N1 去重）──

# 引号串：英文 "..." 或中文 「...」（内容非空，至少 2 字符避免误吞单引号撇号）
# 第一捕获组 = 引号内内容（extract 用）
_QUOTED_RE = re.compile(r'["\u300c\u300d""]([^"\u300c\u300d""]{2,})["\u300c\u300d""]')

# 代码标识符：含下划线的 snake_case / 混合大小写的 camelCase / dotted.path
# 至少 2 段（下划线/点/混合大小写），避免误吞普通英文单词
_CODE_IDENT_RE = re.compile(r"[a-zA-Z][a-zA-Z0-9]*(?:[_.][a-zA-Z0-9]+|[a-z][A-Z])+[a-zA-Z0-9]*")

# 字母数字混合编号：字母+数字组合，支持连字符（审视 B1：ERR-4021/ISO-9001 是设计 §5.3
# 点名的典型格式 `[A-Z]{2,}-\d+`，原正则缺连字符导致 should_grep 返回 False）
# 形态：字母段 [- 字母段]* 数字段 [- 字母数字段]*，如 ERR-4021 / ISO-9001 / CVE-2024-1234
# / RTX4050 / IPv6。纯数字（2024）/纯字母（research）不触发——编号须含字母+数字
_ALPHANUM_CODE_RE = re.compile(
    r"\b[a-zA-Z]+(?:-[a-zA-Z]+)*-\d+(?:-[a-zA-Z0-9]+)*\b"  # 含连字符编号（CVE-2024-1234）
    r"|[a-zA-Z]+\d+[a-zA-Z0-9]*\b"  # 无连字符编号（RTX4050、IPv6）
)


def should_grep(query: str) -> bool:
    """判断 query 是否含精确匹配信号（引号串/代码标识符/字母数字编号）。

    纯语义查询（如"公司研发费用"）不触发——grep 是低频高价值补充，不进主链路常开。
    """
    if not query or len(query.strip()) < 2:
        return False
    return bool(
        _QUOTED_RE.search(query) or _CODE_IDENT_RE.search(query) or _ALPHANUM_CODE_RE.search(query)
    )


def extract_phrase(query: str) -> str:
    """从 query 提取要 grep 的精确串。

    优先级：引号串 > 代码标识符 > 字母数字编号。无信号返回空串（调用方应先 should_grep 守卫）。
    多个匹配取首个（用户通常只 grep 一个目标）。
    """
    if not query:
        return ""
    # 优先引号串（用户最明确的精确匹配意图）
    m = _QUOTED_RE.search(query)
    if m:
        return m.group(1).strip()
    # 其次代码标识符
    m = _CODE_IDENT_RE.search(query)
    if m:
        return m.group(0)
    # 最后字母数字编号
    m = _ALPHANUM_CODE_RE.search(query)
    if m:
        return m.group(0)
    return ""


__all__ = ["extract_phrase", "should_grep"]

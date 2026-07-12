"""grep 路由器纯函数测试（Phase 2b：grep 确定性路由）。

should_grep 识别三类精确匹配信号：引号串 / 编号错误码 / 代码标识符。
extract_phrase 从 query 提取要 grep 的精确串。纯函数无 IO，可离线单测。
"""

from __future__ import annotations

from retrieval.grep_router import extract_phrase, should_grep

# ── should_grep：三类信号触发 ──


def test_should_grep_quoted_string() -> None:
    """引号包裹串（中文引号「」/英文引号）→ 触发 grep。"""
    assert should_grep("请解释「ERR_CONNECTION_REFUSED」这个错误")
    assert should_grep('文档里的 "ISO-9001 质量手册" 在哪')


def test_should_grep_code_identifier() -> None:
    """代码标识符（snake_case / camelCase 含下划线或混合大小写）→ 触发 grep。"""
    assert should_grep("transformers.AutoModelForCausalLM 怎么用")
    assert should_grep("请问 config.yaml 里的 max_model_len 参数")
    assert should_grep("get_or_create 方法的行为")


def test_should_grep_alphanumeric_code() -> None:
    """字母数字混合编号（如 RTX4050、IPv6、HTTP2）→ 触发 grep。

    注意：纯数字（如 "2024 年报告"）不应触发——编号类须含字母+数字组合。
    """
    assert should_grep("RTX4050 显存多少")
    assert should_grep("支持 IPv6 协议吗")


def test_should_grep_hyphenated_code() -> None:
    """连字符编号（审视 B1：ERR-4021/ISO-9001/CVE-2024-xxxx）→ 触发 grep。

    设计 §5.3 点名的典型格式 `[A-Z]{2,}-\\d+`。原正则缺连字符导致 should_grep 返回 False，
    核心编号场景失效（假绿：测试通过只因 BM25 空格分词恰好命中，grep 路径根本没走）。
    """
    assert should_grep("ERR-4021 是什么错误")
    assert should_grep("ISO-9001 标准在哪")
    assert should_grep("国标 GB-2024 怎么查")
    assert should_grep("CVE-2024-1234 漏洞")


def test_extract_phrase_hyphenated_code() -> None:
    """提取连字符编号完整串（审视 B1）。"""
    assert extract_phrase("ERR-4021 是什么错误") == "ERR-4021"
    assert extract_phrase("ISO-9001 标准在哪") == "ISO-9001"
    assert extract_phrase("CVE-2024-1234 漏洞") == "CVE-2024-1234"


def test_should_grep_plain_semantic_query_not_triggered() -> None:
    """普通语义查询（无引号/无编号/无代码标识）→ 不触发 grep。"""
    assert not should_grep("公司去年的研发费用是多少")
    assert not should_grep("请总结这份年报的主要风险因素")
    assert not should_grep("neural network training 的基本原理")
    assert not should_grep("如何理解这个概念")


def test_should_grep_empty_or_short_query() -> None:
    """空/极短 query 不触发。"""
    assert not should_grep("")
    assert not should_grep("a")
    assert not should_grep("是")


def test_should_grep_pure_number_not_triggered() -> None:
    """纯数字（年份/金额）不触发——避免对年报类查询误判为编号。"""
    assert not should_grep("2024 年的研发费用")
    assert not should_grep("营收 100 万")


# ── extract_phrase：从 query 提取 grep 串 ──


def test_extract_phrase_from_quotes() -> None:
    """从引号中提取被包裹的精确串（去引号，保留引号内完整内容）。"""
    assert extract_phrase('查找 "ERR_CONNECTION_REFUSED" 的文档') == "ERR_CONNECTION_REFUSED"
    # 引号内完整内容被提取（用户引号包裹的就是要精确匹配的整串）
    assert extract_phrase("解释「ISO-9001」") == "ISO-9001"
    assert extract_phrase('查找 "max_model_len" 参数') == "max_model_len"


def test_extract_phrase_code_identifier() -> None:
    """无引号时提取代码标识符 token。"""
    assert extract_phrase("transformers.AutoModelForCausalLM 怎么用") == (
        "transformers.AutoModelForCausalLM"
    )
    assert extract_phrase("max_model_len 参数") == "max_model_len"


def test_extract_phrase_alphanumeric_code() -> None:
    """提取字母数字混合编号 token。"""
    assert extract_phrase("RTX4050 显存") == "RTX4050"


def test_extract_phrase_plain_query_returns_empty() -> None:
    """无 grep 信号的 query → 返回空串（调用方 should_grep 已守卫）。"""
    assert extract_phrase("公司研发费用") == ""

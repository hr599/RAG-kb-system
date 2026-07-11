"""token 估算单测（chunk.tokenizer，CJK 感知启发式）。"""

from __future__ import annotations

from chunk.tokenizer import estimate_tokens


def test_empty_is_zero() -> None:
    assert estimate_tokens("") == 0


def test_cjk_one_token_per_char() -> None:
    """CJK 字符逐字成 token。"""
    assert estimate_tokens("中文测试") == 4
    assert estimate_tokens("你好") == 2


def test_latin_four_chars_per_token() -> None:
    """拉丁按 ~4 字符/token 向上取整。"""
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2  # ceil(5/4)
    assert estimate_tokens("a") == 1  # 向上取整：即便 1 字符也算 1 token


def test_mixed_cjk_and_latin() -> None:
    """混合文本：CJK 逐字 + 非 CJK 按 4 字符/token。"""
    # "中文abcd" → 2 CJK + 4 latin(=1 token) = 3
    assert estimate_tokens("中文abcd") == 3


def test_kana_counted_as_cjk() -> None:
    """日文假名也按 CJK 逐字计。"""
    assert estimate_tokens("ひらがな") == 4


def test_monotonic_growth() -> None:
    """更长文本 token 不减少。"""
    short = estimate_tokens("这是一段短文本")
    long = estimate_tokens("这是一段短文本" * 10)
    assert long > short

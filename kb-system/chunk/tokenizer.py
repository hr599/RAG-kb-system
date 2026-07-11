"""Token 估算（CJK 感知启发式）。

chunk 的 parent(3000)/child(512) token 上限需要一个 token 计数器。设计文档 §4.4
用 BGE-M3 真实 tokenizer，但那需要 transformers/tokenizers 重依赖 + 下载权重 + 变慢。
chunk 大小本就是**软目标**（切分只需大致均匀），故这里用零依赖的 CJK 感知启发式：

    - CJK 表意字符 / 假名 ≈ 1 token/字（BGE-M3 对中日文基本逐字成 token）
    - 其余（拉丁字母/数字/标点/空白）≈ 4 字符/token（BPE 平均经验值）

单一入口 `estimate_tokens`，可插拔——后续若需与 embedding 精确对齐，替换本函数为
真实 BGE tokenizer 即可，调用方不动。
"""

from __future__ import annotations

import re

# CJK 相关码区：CJK 统一表意（含扩展 A）、兼容表意、日文假名、半角假名。
# 命中的字符按 1 token/字计；其余走 4 字符/token。
_CJK_RE = re.compile(
    r"[぀-ヿ"  # 平假名 + 片假名
    r"㐀-䶿"  # CJK 扩展 A
    r"一-鿿"  # CJK 统一表意
    r"豈-﫿"  # CJK 兼容表意
    r"ｦ-ﾟ]"  # 半角片假名
)

# 每 token 平均字符数（非 CJK 部分）。BGE-M3 的 BPE 对英文约 3.5–4.5 字符/token。
_CHARS_PER_TOKEN = 4


def estimate_tokens(text: str) -> int:
    """估算文本的 token 数（CJK 感知）。

    空串返回 0。CJK 字符逐字计 token，其余按 4 字符/token 向上取整。
    """
    if not text:
        return 0
    cjk = len(_CJK_RE.findall(text))
    other = len(text) - cjk
    # 向上取整：即便只有 1 个非 CJK 字符也算 1 token
    other_tokens = -(-other // _CHARS_PER_TOKEN)  # ceil(other / 4)
    return cjk + other_tokens


__all__ = ["estimate_tokens"]

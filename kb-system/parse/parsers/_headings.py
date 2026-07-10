"""中文序号标题识别（FastParser / NativeParser 共享）。

背景：合成 Office 文档、部分 PDF 用「一、二、」「第一章」「第一节」这类中文序号
分节，而不用 docx Heading 样式或大字号。字号/样式启发式识别不到，导致标题层级缺失
（M2 抽检 office_synth 仅 27/50 有标题）。本模块用模式匹配补上。

关键护栏——只认「短行」为标题：
    年报里「一、本公司董事会…承担个别和连带的法律责任。」是**带序号的长条款**，不是标题。
    用长度上限（默认 40 字）挡住，避免把长句误升成标题。

只认高置信、低歧义的中文序号：
    第X章/篇/编 → H1；第X节 + 一、二、 → H2。
    不认阿拉伯「1.」「（1）」——它们更多是**列表项**（office_synth 会议纪要即用其分点），
    误判会把列表项升成标题，得不偿失。
"""

from __future__ import annotations

import re

_CN_NUM = "一二三四五六七八九十百千零〇两"

# 第一章 / 第1篇 / 第二编 → H1
_H1_RE = re.compile(rf"^第\s*[{_CN_NUM}\d]+\s*[章篇编]")
# 第一节 / 第3节 → H2
_H2_JIE_RE = re.compile(rf"^第\s*[{_CN_NUM}\d]+\s*节")
# 一、 二、 …（中文数字 + 顿号/点）→ H2；顿号后需有标题文字
_H2_CN_RE = re.compile(rf"^[{_CN_NUM}]+\s*[、．.]\s*\S")

# 标题长度上限：超过视为带序号的长条款/句子，不算标题
MAX_HEADING_LEN = 40


def chinese_heading_level(text: str) -> int | None:
    """判断整行是否为中文序号标题，返回层级 1/2/3，否则 None。

    只对「短行」生效（≤ MAX_HEADING_LEN 字），挡住带序号的长条款。
    """
    t = text.strip()
    if not t or len(t) > MAX_HEADING_LEN:
        return None
    if _H1_RE.match(t):
        return 1
    if _H2_JIE_RE.match(t) or _H2_CN_RE.match(t):
        return 2
    return None


__all__ = ["MAX_HEADING_LEN", "chinese_heading_level"]

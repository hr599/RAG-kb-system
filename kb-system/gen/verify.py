"""引用后校验（设计 §5.6 / v2 §5.4）。

对 LLM 答案中带 [n] 编号的事实句，逐句校验其是否可由引用的 chunk 支持：
    1. 一级校验（字符级重叠，纯 Python ms 级）：char 3-gram Jaccard 相似度 ≥ 阈值则通过。
    2. 二级校验（chat-cheap NLI，仅对一级未通过的句触发）：判 entailment，是则撤销降级。

未通过的句子在答案中降级为"根据检索结果无法确认[原句]"，并记 ClaimCheck。

设计 §5.6："对每个被引句与对应 chunk 做字符级重叠 + 轻量 NLI 判定，未通过的句子降级"。
二级 NLI 控成本：只对重叠不达标的句调 LLM（多数句靠重叠即判定）。
"""

from __future__ import annotations

import html
import logging
import re
from dataclasses import dataclass, field
from typing import Protocol

from gen.prompt import order_hits
from retrieval.types import RetrievedChunk

logger = logging.getLogger(__name__)

# 重叠阈值（char 3-gram Jaccard）：低于此触发 NLI 二级校验
DEFAULT_OVERLAP_THRESHOLD = 0.3
# parent containment 独立阈值（审视 A2：containment 对篡改 claim 给高分，需更严）
# child Jaccard 0.3 合适（claim 与 child 长度相近）；parent containment 默认 0.7
# ——挡住大部分低重叠篡改，忠实逐字引用（1.0）不受影响。
# 字面重叠对单字反义篡改（"最大"→"最小"）天生无力，根本防御靠 NLI 二级（待接 chat-cheap）。
DEFAULT_PARENT_CONTAINMENT_THRESHOLD = 0.7

# 匹配编号引用：支持 [1]、[1,2]、[1-3]、[1, 2]、[1，2]（审视 S4）
_CITATION_RE = re.compile(r"\[(\d+(?:\s*[,\-，]\s*\d+)*)\]")
# 分句：按中文句末标点/换行分（审视 rev1：不含英文句点——金融文本含小数 100.5、
# 百分比 12.5%、版本号 v1.2，英文句点会把 "营收100.5万[1]。" 误切成 "营收100" + ".5万"，
# 后半段重叠骤降导致忠实引用被误降级。本系统 SYSTEM_PROMPT 为中文，句末由 。！？ 覆盖）
#
# 已知局限（审视 rev2）：纯英文多句答案（"Revenue grew[1]. Foo bar[2]."）会因无中文句末
# 标点被合并成单个 claim（refs=[1,2]），削弱逐句校验精度。本系统目标场景是中文金融/企业
# 知识库，非英文整段答案，故不改正则（改正则需区分句点后空白，会误伤小数/版本号/e.g.）。
# 若未来接入英文场景，应在 SYSTEM_PROMPT 强制中文句末或引入更精细的分句器。
_SENTENCE_SPLIT = re.compile(r"[。！？\n]")
# 剥除编号 token（审视 F6：编号 token 污染 n-gram 计算）
_CITATION_STRIP_RE = re.compile(r"\[\d+(?:\s*[,\-，]\s*\d+)*\]")


def _expand_refs(group: str) -> list[int]:
    """解析编号组 → ref_id 列表（审视 S4）。

    支持：'1' → [1]；'1,2' → [1,2]；'1-3' → [1,2,3]；'1，2' → [1,2]（中文逗号）。
    去重保序。负数/乱序区间安全处理（如 '3-1' → [3,2,1]）。
    """
    nums: list[int] = []
    # 按逗号（中英）切分
    for part in re.split(r"[,，]", group):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) == 2 and all(b.strip().isdigit() for b in bounds):
                lo, hi = int(bounds[0].strip()), int(bounds[1].strip())
                if lo <= hi:
                    nums.extend(range(lo, hi + 1))
                else:
                    nums.extend(range(lo, hi - 1, -1))
            continue
        if part.isdigit():
            nums.append(int(part))
    # 去重保序
    seen: set[int] = set()
    uniq: list[int] = []
    for n in nums:
        if n not in seen:
            seen.add(n)
            uniq.append(n)
    return uniq


@dataclass
class ClaimCheck:
    """单条引用句的校验结果。"""

    sentence: str  # 原句（含编号）
    refs: list[int]  # 引用的编号列表（如 [1,3]）
    passed: bool  # 是否通过校验（重叠或 NLI 任一通过即 True）
    reason: str = ""  # overlap_pass / nli_pass / degraded
    overlap_score: float = 0.0  # 最高重叠分（跨所引 chunk）


@dataclass
class VerifyResult:
    """引用后校验整体结果。"""

    answer: str  # 降级后的答案（未通过句已替换）
    claims: list[ClaimCheck] = field(default_factory=list)
    n_degraded: int = 0


class NliJudge(Protocol):
    """NLI 判定器：句是否可由 chunk text 推出（entailment）。"""

    def entailed(self, sentence: str, chunk_text: str) -> bool: ...


class FakeNliJudge:
    """离线 NLI 替身：句与 chunk 有任意 3-gram 重叠即判 entail（确定性，零网络）。

    与一级重叠互补：FakeNliJudge 比 char 重叠更宽松（任意 3-gram 即可），用于测试
    "重叠不达标但 NLI 挽回"的场景。生产用 chat-cheap 当 judge。
    """

    def entailed(self, sentence: str, chunk_text: str) -> bool:
        grams_s = _char_ngrams(sentence, 3)
        grams_c = _char_ngrams(chunk_text, 3)
        return bool(grams_s & grams_c)


def _char_ngrams(text: str, n: int = 3) -> set[str]:
    """字符级 n-gram 集合（去空白，中文按字符）。"""
    cleaned = re.sub(r"\s+", "", text)
    if len(cleaned) < n:
        return {cleaned} if cleaned else set()
    return {cleaned[i : i + n] for i in range(len(cleaned) - n + 1)}


def char_overlap(sentence: str, chunk_text: str, n: int = 3) -> float:
    """字符级 n-gram Jaccard 相似度（纯函数，可单测）。

    适合长度相近的文本对（如 claim vs child chunk）。对称度量。
    """
    grams_s = _char_ngrams(sentence, n)
    grams_c = _char_ngrams(chunk_text, n)
    if not grams_s or not grams_c:
        return 0.0
    return len(grams_s & grams_c) / len(grams_s | grams_c)


def char_containment(sentence: str, source: str, n: int = 3) -> float:
    """字符级 n-gram 包含度：sentence 的 n-gram 有多少比例出现在 source 中（审视 R2）。

    非对称：衡量"sentence 是否被 source 支持"。适合 claim（短）vs parent（长）场景——
    Jaccard 会因 source 长而稀释分母，containment 只看 sentence 的覆盖率，不受 source 长度惩罚。
    空输入返 0.0（无除零）。
    """
    grams_s = _char_ngrams(sentence, n)
    grams_c = _char_ngrams(source, n)
    if not grams_s or not grams_c:
        return 0.0
    return len(grams_s & grams_c) / len(grams_s)


def _extract_claims(answer: str) -> list[tuple[str, list[int], int, int]]:
    """从答案抽取带编号的引用句 → [(sentence, [ref_ids], start, end)]（审视 S4/S7）。

    按句号/换行分句，保留含 [n] 编号的句（支持 [1,2]/[1-3]）。start/end 是该句
    在原文的字符 span（含句末标点），用于 span 偏移降级替换（消除 str.replace 子串污染）。
    """
    claims: list[tuple[str, list[int], int, int]] = []
    last_end = 0
    for m in _SENTENCE_SPLIT.finditer(answer):
        seg = answer[last_end : m.start()]
        # 分句符本身（m.group()）归入本句末尾
        seg_full = answer[last_end : m.end()]
        stripped = seg.strip()
        if stripped:
            ref_groups = _CITATION_RE.findall(stripped)
            if ref_groups:
                nums: list[int] = []
                for g in ref_groups:
                    nums.extend(_expand_refs(g))
                if nums:
                    # 去重保序
                    seen: set[int] = set()
                    uniq: list[int] = []
                    for x in nums:
                        if x not in seen:
                            seen.add(x)
                            uniq.append(x)
                    claims.append((seg_full, uniq, last_end, m.end()))
        last_end = m.end()
    # 处理末尾无分句符的残余段
    if last_end < len(answer):
        seg = answer[last_end:]
        stripped = seg.strip()
        if stripped:
            ref_groups = _CITATION_RE.findall(stripped)
            if ref_groups:
                nums: list[int] = []
                for g in ref_groups:
                    nums.extend(_expand_refs(g))
                if nums:
                    seen: set[int] = set()
                    uniq: list[int] = []
                    for x in nums:
                        if x not in seen:
                            seen.add(x)
                            uniq.append(x)
                    claims.append((seg, uniq, last_end, len(answer)))
    return claims


def verify_answer(
    answer: str,
    hits: list[RetrievedChunk],
    *,
    nli_judge: NliJudge | None = None,
    overlap_threshold: float = DEFAULT_OVERLAP_THRESHOLD,
    parent_threshold: float = DEFAULT_PARENT_CONTAINMENT_THRESHOLD,
) -> VerifyResult:
    """校验答案中带编号的引用句，未通过句降级。

    Args:
        answer: LLM 生成的答案（含 [n] 编号）。
        hits: 检索命中的 chunks（编号 [1]..[N] 对应 build_prompt 的排序）。
        nli_judge: NLI 二级校验器（None 则只做重叠一级）。
        overlap_threshold: child Jaccard 重叠阈值。
        parent_threshold: parent containment 阈值（审视 A2：独立更严，默认 0.7）。

    转义归一化（审视 B2/B3）：prompt 给 LLM 转义后的文本，LLM 可能原样回显实体
    （含实体编码编号 &#91;1&#93;）。入口对 answer + chunk 统一 html.unescape：
    ①实体编号还原成 [1] 再被抽取（否则绕过校验）②chunk 含字面实体时两侧同域。

    Phase 2a 局限（审视 A2）：字面重叠（Jaccard/containment）衡量"文字覆盖"非"语义正确"，
    对单字反义篡改（"最大"→"最小"）天生无力，根本防御靠 NLI 二级（生产暂关，待接 chat-cheap）。
    parent containment 阈值 0.7 挡住大部分低重叠篡改，是工程权衡非完整解。
    """
    ordered = order_hits(hits)  # 共享排序源（审视 M5），与 build_prompt 编号一致
    # B2/B3：answer 与 chunk 统一到原始语义域（入口 unescape）
    answer = html.unescape(answer)
    chunk_child: dict[int, str] = {i: html.unescape(h.text) for i, h in enumerate(ordered, 1)}
    chunk_parent: dict[int, str] = {
        i: html.unescape(h.parent_text) if h.parent_text else "" for i, h in enumerate(ordered, 1)
    }

    claims_raw = _extract_claims(answer)
    checks: list[ClaimCheck] = []
    # 降级项：(start, end, replacement)，最后按 start 倒序切片重建（审视 S7）
    degradations: list[tuple[int, int, str]] = []

    for sentence, refs, start, end in claims_raw:
        # 剥除编号 token 后再算重叠（审视 F6：编号 token 污染 3-gram）
        sentence_clean = _CITATION_STRIP_RE.sub("", sentence)

        # M2 修复：剔除越界 ref（无对应 chunk），只保留合法编号，不透传脏数据到 ClaimCheck
        valid_refs: list[int] = []
        for ref in refs:
            if ref in chunk_child:
                valid_refs.append(ref)
            else:
                logger.warning(
                    "引用编号越界：[%s] 无对应 chunk（仅有 %d 个 hit）", ref, len(ordered)
                )

        # 一级：分桶取最高重叠（审视 R2/A2）
        # child 用 Jaccard（claim 与 child 长度相近，对称度量合适），阈值 overlap_threshold
        # parent 用 containment（parent 远长于 claim，Jaccard 被稀释），独立更严阈值
        #   parent_threshold（审视 A2：0.3 对 containment 过松，放行篡改 claim）
        best_child = 0.0
        best_parent = 0.0
        for ref in valid_refs:
            child_text = chunk_child.get(ref, "")
            if child_text:
                best_child = max(best_child, char_overlap(sentence_clean, child_text))
            parent_text = chunk_parent.get(ref, "")
            if parent_text:
                best_parent = max(best_parent, char_containment(sentence_clean, parent_text))

        passed = best_child >= overlap_threshold or best_parent >= parent_threshold
        best_overlap = max(best_child, best_parent)

        if passed:
            checks.append(
                ClaimCheck(
                    sentence.strip(),
                    valid_refs,
                    passed=True,
                    reason="overlap_pass",
                    overlap_score=best_overlap,
                )
            )
            continue

        # 二级：NLI（仅对重叠不达标的句触发，控成本）
        if nli_judge is not None:
            entailed = any(
                nli_judge.entailed(sentence_clean, chunk_child[ref])
                or (
                    chunk_parent.get(ref, "")
                    and nli_judge.entailed(sentence_clean, chunk_parent[ref])
                )
                for ref in valid_refs
            )
            if entailed:
                checks.append(
                    ClaimCheck(
                        sentence.strip(),
                        valid_refs,
                        passed=True,
                        reason="nli_pass",
                        overlap_score=best_overlap,
                    )
                )
                continue

        # 未通过：降级（span 偏移，消除子串污染）
        # 全越界（valid_refs 空）时用 [?] 而非空括号
        ref_label = ",".join(str(r) for r in valid_refs) if valid_refs else "?"
        # 审视 F4：保留原句末分隔符。span end=m.end() 含句末标点（。！？\n），降级文本
        # 若不含则中间句降级会吞掉分隔符，致下一句粘连成病句。提取尾部标点拼回。
        tail_sep = answer[end - 1] if end > start and answer[end - 1] in "。！？\n" else ""
        degraded_text = f"根据检索结果无法确认[{ref_label}]{tail_sep}"
        checks.append(
            ClaimCheck(
                sentence.strip(),
                valid_refs,
                passed=False,
                reason="degraded",
                overlap_score=best_overlap,
            )
        )
        degradations.append((start, end, degraded_text))

    # 按起点倒序切片重建 answer（后往前替换，避免偏移错位）
    degraded_answer = answer
    for start, end, repl in sorted(degradations, key=lambda d: d[0], reverse=True):
        degraded_answer = degraded_answer[:start] + repl + degraded_answer[end:]

    n_degraded = sum(1 for c in checks if not c.passed)
    if n_degraded:
        logger.info("引用后校验：%d 句降级（共 %d 引用句）", n_degraded, len(checks))
    return VerifyResult(answer=degraded_answer, claims=checks, n_degraded=n_degraded)


__all__ = [
    "ClaimCheck",
    "DEFAULT_OVERLAP_THRESHOLD",
    "DEFAULT_PARENT_CONTAINMENT_THRESHOLD",
    "FakeNliJudge",
    "NliJudge",
    "VerifyResult",
    "char_containment",
    "char_overlap",
    "verify_answer",
]

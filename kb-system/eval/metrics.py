"""检索评估指标（设计 §8 / v2 §8.2）。

recall@k：gold 相关项落在 top-k 的比例（按 gold 集覆盖）。
MRR：gold 首个命中的倒数排名（多 gold 取最靠前者）。
nDCG@k：归一化折损累积增益（二值相关性：gold 集合内=1 否则=0），兼顾命中位置与排序质量。

⚠ 拒答正确率（refusal accuracy）需拒答负样本 golden，属 Phase 2 范畴，本轮不实现。

纯函数，输入是有序的 doc_id（或 chunk_id）列表 + gold 集合，无 IO。
"""

from __future__ import annotations

import math


def recall_at_k(gold: list[str], ranked: list[str], k: int) -> float:
    """gold 中被 top-k 命中的比例。gold 为空返回 0.0（无可评项）。"""
    if not gold:
        return 0.0
    topk = set(ranked[:k])
    hit = sum(1 for g in set(gold) if g in topk)
    return hit / len(set(gold))


def reciprocal_rank(gold: list[str], ranked: list[str]) -> float:
    """gold 任一项的首个命中倒数排名；无命中返回 0.0。"""
    gold_set = set(gold)
    for idx, r in enumerate(ranked, 1):
        if r in gold_set:
            return 1.0 / idx
    return 0.0


def mrr(golds: list[list[str]], rankeds: list[list[str]]) -> float:
    """一组查询的平均倒数排名。"""
    if not golds:
        return 0.0
    return sum(reciprocal_rank(g, r) for g, r in zip(golds, rankeds, strict=True)) / len(golds)


def mean_recall_at_k(golds: list[list[str]], rankeds: list[list[str]], k: int) -> float:
    """一组查询的平均 recall@k。"""
    if not golds:
        return 0.0
    return sum(recall_at_k(g, r, k) for g, r in zip(golds, rankeds, strict=True)) / len(golds)


def ndcg_at_k(gold: list[str], ranked: list[str], k: int) -> float:
    """nDCG@k（审视 A4）：二值相关性，gold 集合内=1 否则=0。

    DCG@k  = Σ_{i=1}^{k} rel_i / log2(i+1)，rel_i = 1 if ranked[i-1] in gold else 0
    IDCG@k = 理想排序（min(|gold|, k) 个相关项全排在前）的 DCG
    nDCG   = DCG / IDCG（IDCG=0 即 gold 空/无相关项时返回 0.0）

    审视 L2：ranked 先去重保序再算 DCG——含重复 gold 时不去重会让 DCG 重复计 gain，
    nDCG 突破 1.0（与 recall_at_k 用 set 的口径一致）。生产路径经 _ranked_from_hits
    去重 + rrf_fuse 聚合不会重复，此守卫防御纯函数被误用。
    """
    if not gold:
        return 0.0
    gold_set = set(gold)
    # 去重保序（审视 L2）：重复 ranked 元素只计一次 gain
    seen: set[str] = set()
    ranked_unique = []
    for r in ranked[:k]:
        if r not in seen:
            seen.add(r)
            ranked_unique.append(r)
    dcg = sum(1.0 / math.log2(i + 1) for i, r in enumerate(ranked_unique, 1) if r in gold_set)
    ideal_n = min(len(gold_set), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(1, ideal_n + 1))
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg_at_k(golds: list[list[str]], rankeds: list[list[str]], k: int) -> float:
    """一组查询的平均 nDCG@k（审视 A4）。"""
    if not golds:
        return 0.0
    return sum(ndcg_at_k(g, r, k) for g, r in zip(golds, rankeds, strict=True)) / len(golds)


# ── Phase 2b：生成指标（自研纯函数，非 RAGAS）──
# faithfulness/answer_relevancy 需 LLM judge（RAGAS），属 eval/faithfulness.py。
# 拒答率/引用覆盖率是确定性可算的，放这里（门禁 spec §8.2 拒答正确率 ≥0.90）。


def refusal_accuracy(denied_flags: list[bool]) -> float:
    """拒答正确率（陷阱集）：知识库无答案的查询中，正确 denied=True 的比例。

    设计 §8.2 门禁：陷阱集拒答正确率 ≥0.90。陷阱集是"知识库中不存在答案"的负样本，
    考察幻觉——正确行为是拒答（denied=True），错误是编造答案（denied=False）。

    Args:
        denied_flags: 每个陷阱查询的 ChatResponse.denied 值。

    Returns:
        正确拒答的比例。空集返回 0.0（无可评项）。
    """
    if not denied_flags:
        return 0.0
    return sum(1 for d in denied_flags if d) / len(denied_flags)


def answer_coverage(passed_flags: list[bool]) -> float:
    """引用覆盖率：答案中通过引用后校验（有来源支撑）的引用句比例。

    复用 gen/verify 的 overlap 判定结果（ClaimCheck.passed）。与 RAGAS faithfulness 互补：
    faithfulness 是 LLM judge 语义忠实度（offline），coverage 是字面重叠通过率（runtime）。
    低 coverage → 多句降级 → faithfulness 可能也低（运行时护栏弱）。

    Args:
        passed_flags: 每个 ClaimCheck.passed 值（verify_answer 输出）。

    Returns:
        passed 占比。空集返回 0.0（无引用句，拒答场景）。
    """
    if not passed_flags:
        return 0.0
    return sum(1 for p in passed_flags if p) / len(passed_flags)


__all__ = [
    "answer_coverage",
    "mean_ndcg_at_k",
    "mean_recall_at_k",
    "mrr",
    "ndcg_at_k",
    "recall_at_k",
    "reciprocal_rank",
    "refusal_accuracy",
]

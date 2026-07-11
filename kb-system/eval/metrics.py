"""检索评估指标（设计 §8 / v2 §8.2）。

recall@k：gold 相关项落在 top-k 的比例（按 gold 集覆盖）。
MRR：gold 首个命中的倒数排名（多 gold 取最靠前者）。
纯函数，输入是有序的 doc_id（或 chunk_id）列表 + gold 集合，无 IO。
"""

from __future__ import annotations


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


__all__ = ["mean_recall_at_k", "mrr", "recall_at_k", "reciprocal_rank"]

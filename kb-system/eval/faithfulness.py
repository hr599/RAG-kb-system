"""RAGAS faithfulness/answer_relevancy 适配层（设计 §8.2 门禁）。

faithfulness（答案是否忠于检索上下文，≥0.85）和 answer_relevancy（答案是否切题，≥0.80）
是 LLM-judge 语义指标，需 RAGAS + judge LLM（chat-main 经 LiteLLM）。与 gen/verify.py 的
char_overlap（runtime 字面护栏）互补：overlap 是运行时 ms 级字面覆盖判定，faithfulness 是
offline LLM 语义忠实度度量。门禁 spec 明确要 RAGAS/DeepEval，不能复用 overlap 替代。

依赖策略：ragas/deepeval 是重依赖（拉 datasets/langchain 等），放 pyproject [eval] 可选组，
不进主 dependencies。本模块用 import 守卫——ragas 未装时 run_faithfulness 返回 None（graceful），
eval 脚本据此 skip 生成指标，只跑检索指标。

设计 §8.2：DeepEval 以 pytest 断言进 CI，门禁不过挂 PR。本模块提供适配，CI 集成留后续。
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

# 默认门禁阈值（设计 §8.2）
DEFAULT_GATES: dict[str, float] = {
    "faithfulness": 0.85,
    "answer_relevancy": 0.80,
}


# import 守卫：ragas 是否可用（未装则 run_faithfulness 返回 None）
try:
    import ragas  # noqa: F401

    _ragas_available = True
except ImportError:
    _ragas_available = False


def to_ragas_samples(chat_results: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把 /chat 产出转换成 RAGAS SingleTurnSample 格式。

    Args:
        chat_results: 每条含 query / answer / contexts（检索命中的 chunk 文本列表）。

    Returns:
        RAGAS 样本列表，每条含 user_input / response / retrieved_contexts。
    """
    samples: list[dict[str, Any]] = []
    for r in chat_results:
        samples.append(
            {
                "user_input": r["query"],
                "response": r["answer"],
                "retrieved_contexts": r["contexts"],
            }
        )
    return samples


def evaluate_against_gate(scores: dict[str, float], gates: dict[str, float]) -> dict[str, Any]:
    """对比指标与门禁阈值，返回逐项 pass/fail + overall。

    纯函数，可单测（不依赖 RAGAS）。

    审视第四轮 4轮-2：与 evaluate_gates（run_eval.py）的 N/A 语义对齐——缺失键跳过
    （N/A），而非 fail-close 成 0.0。RAGAS 对拒答样本（answer 极短）可能返回 NaN/缺键，
    fail-close 会误报门禁失败。只有键存在且 < 阈值才算 fail；全缺失则 overall=False
    （与 evaluate_gates 的 n_evaluated 兜底一致）。
    """
    n_evaluated = 0
    faithfulness_passed: bool | None = None
    relevancy_passed: bool | None = None
    faithfulness_value: float | str = "N/A"
    relevancy_value: float | str = "N/A"
    if "faithfulness" in scores:
        faithfulness_value = scores["faithfulness"]
        faithfulness_passed = faithfulness_value >= gates["faithfulness"]
        n_evaluated += 1
    if "answer_relevancy" in scores:
        relevancy_value = scores["answer_relevancy"]
        relevancy_passed = relevancy_value >= gates["answer_relevancy"]
        n_evaluated += 1
    # overall：已评估项全 pass 且至少评估过一项
    evaluated_ok = all(p for p in [faithfulness_passed, relevancy_passed] if p is not None)
    overall = evaluated_ok and n_evaluated > 0
    return {
        "faithfulness": faithfulness_value,
        "answer_relevancy": relevancy_value,
        "faithfulness_passed": faithfulness_passed,
        "answer_relevancy_passed": relevancy_passed,
        "overall_passed": overall,
    }


def _ragas_evaluate(
    samples: list[dict[str, Any]],
    metrics: list[Any],
    llm_wrapper: Any | None = None,
) -> dict[str, float]:
    """RAGAS evaluate 的间接调用点（便于测试 monkeypatch）。

    真实实现调 ragas.evaluate；测试用 monkeypatch 替换为固定分数。
    """
    from ragas import evaluate
    from ragas.metrics import answer_relevancy, faithfulness

    # 默认用 faithfulness + answer_relevancy 两个指标
    result = evaluate(samples, metrics=metrics or [faithfulness, answer_relevancy])
    # RAGAS 返回 Dataset，提取标量均值
    return {
        "faithfulness": float(result["faithfulness"]),
        "answer_relevancy": float(result["answer_relevancy"]),
    }


def run_faithfulness(
    chat_results: list[dict[str, Any]],
    judge_client: Any | None,
    *,
    gates: dict[str, float] | None = None,
) -> dict[str, Any] | None:
    """跑 RAGAS faithfulness/answer_relevancy 评估并对比门禁。

    Args:
        chat_results: /chat 产出列表（query/answer/contexts）。
        judge_client: LLM judge 客户端（chat-main 经 LiteLLM）；None 表示无 judge 可用。
        gates: 门禁阈值，默认 DEFAULT_GATES。

    Returns:
        含 scores + pass/fail 的 dict；ragas 未装或 judge 缺失时返回 None（graceful）。
    """
    if not _ragas_available:
        logger.warning(
            "ragas 未安装，跳过 faithfulness/answer_relevancy 评估（pip install -e '.[eval]'）"
        )
        return None
    if judge_client is None:
        logger.warning("无 LLM judge 可用（judge_client=None），跳过 faithfulness 评估")
        return None
    if not chat_results:
        logger.warning("无 chat_results 可评估")
        return None

    gates = gates or DEFAULT_GATES
    samples = to_ragas_samples(chat_results)
    scores = _ragas_evaluate(samples, metrics=[], llm_wrapper=judge_client)
    result = evaluate_against_gate(scores, gates)
    logger.info("faithfulness 评估：%s", result)
    return result


__all__ = [
    "DEFAULT_GATES",
    "evaluate_against_gate",
    "run_faithfulness",
    "to_ragas_samples",
]

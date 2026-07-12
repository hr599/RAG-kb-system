"""eval/faithfulness RAGAS 适配层测试（Phase 2b）。

不真调 RAGAS（重依赖，CI 环境可能未装）+ 不真调 LLM judge。
用 monkeypatch mock RAGAS metrics，验：①数据格式转换（/chat 产出→RAGAS 输入）
②阈值判定（faithfulness≥0.85 / answer_relevancy≥0.80）③ragas 缺失时 graceful skip。
"""

from __future__ import annotations


def test_to_ragas_dataset_format() -> None:
    """/chat 产出 → RAGAS SingleTurnSample 格式转换正确。"""
    from eval.faithfulness import to_ragas_samples

    chat_results = [
        {
            "query": "研发费用是多少",
            "answer": "研发费用为100万元[1]。",
            "contexts": ["研发费用为100万元", "营收增长20%"],
        },
        {
            "query": "ERR-4021 是什么",
            "answer": "连接超时错误[1]。",
            "contexts": ["系统返回ERR-4021表示连接超时"],
        },
    ]
    samples = to_ragas_samples(chat_results)
    assert len(samples) == 2
    # 每个 sample 有 user_input / response / retrieved_contexts
    s = samples[0]
    assert s["user_input"] == "研发费用是多少"
    assert s["response"] == "研发费用为100万元[1]。"
    assert s["retrieved_contexts"] == ["研发费用为100万元", "营收增长20%"]


def test_evaluate_against_gate_pass() -> None:
    """faithfulness 达标（≥0.85）→ PASS。"""
    from eval.faithfulness import evaluate_against_gate

    result = evaluate_against_gate(
        {"faithfulness": 0.90, "answer_relevancy": 0.85},
        gates={"faithfulness": 0.85, "answer_relevancy": 0.80},
    )
    assert result["faithfulness_passed"] is True
    assert result["answer_relevancy_passed"] is True
    assert result["overall_passed"] is True


def test_evaluate_against_gate_fail() -> None:
    """faithfulness 不达标（<0.85）→ FAIL。"""
    from eval.faithfulness import evaluate_against_gate

    result = evaluate_against_gate(
        {"faithfulness": 0.80, "answer_relevancy": 0.85},
        gates={"faithfulness": 0.85, "answer_relevancy": 0.80},
    )
    assert result["faithfulness_passed"] is False
    assert result["answer_relevancy_passed"] is True
    assert result["overall_passed"] is False


def test_evaluate_against_gate_missing_key_is_na() -> None:
    """审视第四轮 4轮-2：缺失键 = N/A（跳过），不 fail-close 成 0.0 误报失败。

    场景：RAGAS 对拒答样本（answer 极短）返回缺 answer_relevancy。
    原实现 get(...,0.0) → 0.0 < 0.80 → 误报 FAIL。修复后 N/A 跳过。
    """
    from eval.faithfulness import evaluate_against_gate

    result = evaluate_against_gate(
        {"faithfulness": 0.90},  # 缺 answer_relevancy
        gates={"faithfulness": 0.85, "answer_relevancy": 0.80},
    )
    assert result["faithfulness_passed"] is True
    assert result["answer_relevancy_passed"] is None  # N/A
    assert result["answer_relevancy"] == "N/A"
    assert result["overall_passed"] is True  # 缺失不导致失败


def test_evaluate_against_gate_all_missing_fails() -> None:
    """审视第四轮：空 scores（全 N/A）→ overall=False（与 evaluate_gates 兜底一致）。"""
    from eval.faithfulness import evaluate_against_gate

    result = evaluate_against_gate({}, gates={"faithfulness": 0.85, "answer_relevancy": 0.80})
    assert result["overall_passed"] is False


def test_ragas_unavailable_returns_none(monkeypatch) -> None:
    """ragas 未安装时 run_faithfulness graceful 返回 None（不抛 ImportError）。"""
    import eval.faithfulness as fh_mod

    monkeypatch.setattr(fh_mod, "_ragas_available", False)
    result = fh_mod.run_faithfulness(
        [{"query": "q", "answer": "a", "contexts": ["c"]}],
        judge_client=None,
    )
    assert result is None


def test_run_faithfulness_with_mock_ragas(monkeypatch) -> None:
    """ragas 已装时 run_faithfulness 调用 RAGAS metrics 并返回结果。

    Mock faithfulness_metric / answer_relevancy_metric，验证数据流：
    chat_results → to_ragas_samples → RAGAS evaluate → 阈值判定。

    整体审视 R5：fake_evaluate 加 samples 断言——防 to_ragas_samples 被改成 return []
    时 run_faithfulness 仍调 fake_evaluate([],...) 返回固定分数导致测试假绿（数据转换
    bug 抓不住）。断言验 samples 真从 chat_results 转换流过来且格式正确。
    """
    import eval.faithfulness as fh_mod

    monkeypatch.setattr(fh_mod, "_ragas_available", True)

    # Mock RAGAS evaluate 返回固定分数
    def fake_evaluate(samples, metrics, llm_wrapper=None):  # type: ignore[no-untyped-def]
        # R5：验 samples 真从 to_ragas_samples 流过来（非空、字段正确）
        # 防 to_ragas_samples 被改成 return [] → 假绿（数据转换 bug 抓不住）
        assert len(samples) == 1, f"期望 1 条 sample，实际 {len(samples)}"
        assert samples[0]["user_input"] == "q"
        assert samples[0]["response"] == "a[1]。"
        assert samples[0]["retrieved_contexts"] == ["a"]
        return {
            "faithfulness": 0.90,
            "answer_relevancy": 0.75,  # 低于 0.80 门禁 → relevancy FAIL
        }

    monkeypatch.setattr(fh_mod, "_ragas_evaluate", fake_evaluate)

    result = fh_mod.run_faithfulness(
        [{"query": "q", "answer": "a[1]。", "contexts": ["a"]}],
        judge_client=object(),  # mock，不真用
        gates={"faithfulness": 0.85, "answer_relevancy": 0.80},
    )
    assert result is not None
    assert result["faithfulness"] == 0.90
    assert result["answer_relevancy"] == 0.75
    assert result["faithfulness_passed"] is True
    assert result["answer_relevancy_passed"] is False
    assert result["overall_passed"] is False

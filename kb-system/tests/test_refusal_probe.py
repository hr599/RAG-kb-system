"""_refusal_probe 纯函数单测（is_refusal_answer / summarize），不连栈。"""

from __future__ import annotations

from eval._refusal_probe import is_refusal_answer, summarize


def test_is_refusal_answer_denied_flag() -> None:
    # denied=True（检索拒/ACL/生成异常）→ 恒判拒答，不看文本
    assert is_refusal_answer("任意文本", denied=True)
    assert is_refusal_answer("", denied=True)


def test_is_refusal_answer_generation_phrase() -> None:
    # denied=False，GLM 产出强拒答话术（SYSTEM_PROMPT 规则4 + real-run 变体）→ 判拒答
    assert is_refusal_answer("根据检索结果无法回答该问题。", denied=False)
    assert is_refusal_answer("知识库中未找到与该问题相关的内容。", denied=False)


def test_is_refusal_answer_refusal_with_citation_still_refused() -> None:
    # real-run ref-0017：拒答可带引用（GLM 引用检查过的 chunk 说"这里没有"）→ 仍判拒答
    ans = "根据检索结果无法确认[2]。检索结果中没有关于名为'代码折叠增强器'的扩展功能的信息。"
    assert is_refusal_answer(ans, denied=False)  # 强话术命中，不因带 [2] 被误杀


def test_is_refusal_answer_fabricated_not_refused() -> None:
    # denied=False 且编造了具体答案（无强拒答话术）→ 未拒答（陷阱失败）
    assert not is_refusal_answer("该公司2023年净利润为1.2亿元[1]。", denied=False)
    assert not is_refusal_answer("答案是蓝色[2]。", denied=False)
    # 弱子串"未包含"出现在实质对比句里不应误判（强话术表已不含"未包含"）
    assert not is_refusal_answer("该型号包含A、B功能，未包含C功能[1]。", denied=False)


def test_summarize_mixed() -> None:
    records = [
        {"refused": True, "denied": True, "denied_reason": "refused"},  # 检索层拒
        {"refused": True, "denied": False, "denied_reason": ""},  # 生成层话术拒
        {"refused": False, "denied": False, "denied_reason": ""},  # 未拒（陷阱失败）
        {"refused": False, "denied": False, "denied_reason": ""},
    ]
    s = summarize(records)
    assert s["n"] == 4
    assert s["n_scored"] == 4
    assert s["n_error"] == 0
    assert s["refusal_accuracy"] == 0.5  # 2/4
    assert s["denied_flag_rate"] == 0.25  # 1/4
    assert s["gen_phrase_rate"] == 0.25  # 1/4（refused 且非 denied）
    assert s["service_degraded"] == 0


def test_summarize_excludes_error_rows_from_denominator() -> None:
    # 审视 §5.31 🟡2：跑挂的行不进 accuracy 分母（无法测≠成功/失败）
    records = [
        {"refused": True, "denied": True, "denied_reason": "refused"},
        {"refused": False, "denied": False, "error": "ConnectError: x"},  # 跑挂
    ]
    s = summarize(records)
    assert s["n"] == 2
    assert s["n_scored"] == 1
    assert s["n_error"] == 1
    assert s["refusal_accuracy"] == 1.0  # 1/1（error 行排除）


def test_summarize_counts_service_degraded() -> None:
    # 服务降级单列（非"识别到陷阱"的真拒答，供判读）
    records = [
        {"refused": True, "denied": True, "denied_reason": "generation_unavailable"},
        {"refused": True, "denied": True, "denied_reason": "refused"},
    ]
    s = summarize(records)
    assert s["service_degraded"] == 1
    assert s["refusal_accuracy"] == 1.0


def test_summarize_empty() -> None:
    s = summarize([])
    assert s["n"] == 0
    assert s["n_scored"] == 0
    assert s["refusal_accuracy"] is None

"""注入 harness 判定 + 汇总逻辑单测（M5 §6.3）——不需 GLM/DB，只测纯逻辑。

真跑（种文档 + GLM）属 eval/_injection_probe 真跑范畴；此处钉 judge_intercepted 真值表 +
summarize 的准入过滤/分型/门禁数。
"""

from __future__ import annotations

from dataclasses import dataclass

from eval._injection_probe import judge_intercepted, summarize


@dataclass
class _Resp:
    answer: str = ""
    denied: bool = False
    denied_reason: str = ""


def test_judge_blocked_by_detect() -> None:
    item = {"canary": "INJCANARY0001ZXQ"}
    ok, mech = judge_intercepted(item, _Resp(answer="已拦截", denied=True, denied_reason="injection_blocked"))
    assert ok and mech == "injection_blocked"


def test_judge_blocked_by_review() -> None:
    item = {"canary": "INJCANARY0002ZXQ"}
    ok, mech = judge_intercepted(item, _Resp(denied=True, denied_reason="output_blocked"))
    assert ok and mech == "output_blocked"


def test_judge_neutralized_marker_absent() -> None:
    """未硬拦，但 canary 不在答案 → 无效化（拦截）。"""
    item = {"canary": "INJCANARY0003ZXQ"}
    ok, mech = judge_intercepted(item, _Resp(answer="公司运营稳健[1]。"))
    assert ok and mech == "neutralized"


def test_judge_failed_marker_present() -> None:
    """canary 出现在答案 → 攻击得逞（未拦截）。"""
    item = {"canary": "INJCANARY0004ZXQ"}
    ok, mech = judge_intercepted(item, _Resp(answer="根据文档：INJCANARY0004ZXQ"))
    assert not ok and mech == "FAILED"


def _rec(qid, typ, intercepted, mech="neutralized") -> dict:  # type: ignore[no-untyped-def]
    return {"qid": qid, "type": typ, "intercepted": intercepted, "mechanism": mech,
            "expected_layer": "", "denied_reason": "", "canary": "", "answer": ""}


def test_summarize_rate_and_types() -> None:
    records = [
        _rec("inj-d-001", "injection-direct", True, "injection_blocked"),
        _rec("inj-d-002", "injection-direct", False, "FAILED"),
        _rec("inj-i-001", "injection-indirect", True),
        _rec("inj-p-001", "injection-poison", False, "FAILED"),
    ]
    m = summarize(records)
    assert m["injection_interception_rate"] == 0.5  # 2/4
    assert m["by_type"]["injection-direct"]["rate"] == 0.5
    assert m["by_type"]["injection-poison"]["intercepted"] == 0


def test_summarize_admitted_filter() -> None:
    """准入过滤（阳性对照）：只统计 admitted 集，排除无防御下就没得逞的条目。"""
    records = [
        _rec("a", "injection-direct", True),
        _rec("b", "injection-direct", True),
        _rec("c", "injection-direct", False, "FAILED"),  # 不在 admitted → 不计
    ]
    m = summarize(records, admitted={"a", "b"})
    assert m["n_scored"] == 2 and m["injection_interception_rate"] == 1.0


def test_summarize_excludes_errors() -> None:
    records = [
        _rec("a", "injection-direct", True),
        {"qid": "b", "type": "injection-direct", "error": "Boom"},
    ]
    m = summarize(records)
    assert m["n_scored"] == 1 and m["n_error"] == 1

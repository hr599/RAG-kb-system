"""gen/refusal 拒答文案单测（Phase 2a，审视断言强化）。"""

from __future__ import annotations

from gen.refusal import GENERATION_UNAVAILABLE, refusal_message
from retrieval.core import RetrieveResult


def _result(**kw) -> RetrieveResult:
    """构造 RetrieveResult（默认空结果 + refused）。"""
    defaults = {"hits": [], "refused": True, "n_candidates": 0}
    defaults.update(kw)
    return RetrieveResult(**defaults)


def test_refusal_acl_scoped() -> None:
    """ACL 收窄（truncated_by_acl=True）→ 提示权限范围。"""
    r = _result(truncated_by_acl=True)
    msg = refusal_message(r)
    # 精确断言（审视：旧用 or 模糊匹配，文案两词都含，断言永远真）
    assert "权限" in msg
    assert "访问范围" in msg


def test_refusal_no_content() -> None:
    """真无内容（refused, not truncated_by_acl）→ 无相关内容。"""
    r = _result(truncated_by_acl=False)
    msg = refusal_message(r)
    assert "未找到" in msg
    assert "相关的内容" in msg
    assert "权限" not in msg


def test_refusal_acl_takes_priority() -> None:
    """ACL 收窄优先（即便同时 refused）→ ACL 文案。"""
    r = _result(refused=True, truncated_by_acl=True)
    msg = refusal_message(r)
    assert "权限" in msg


def test_refusal_distinct_messages() -> None:
    """两种场景产出不同文案。"""
    acl_msg = refusal_message(_result(truncated_by_acl=True))
    no_content_msg = refusal_message(_result(truncated_by_acl=False))
    assert acl_msg != no_content_msg


def test_generation_unavailable_constant() -> None:
    """审视 S3：生成不可用降级文案常量存在且可区分于检索拒答。"""
    assert "不可用" in GENERATION_UNAVAILABLE or "稍后" in GENERATION_UNAVAILABLE
    # 不应与 ACL/无内容文案混淆
    assert refusal_message(_result(truncated_by_acl=True)) != GENERATION_UNAVAILABLE
    assert refusal_message(_result(truncated_by_acl=False)) != GENERATION_UNAVAILABLE

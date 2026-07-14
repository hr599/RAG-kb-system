"""拒答文案（设计 §5.6 / v2 §5.4）。

rerank top-1 分数 < 阈值（或无命中）时拒答。区分两种空结果：
    - ACL 收窄（truncated_by_acl）：知识库有相关内容但用户无权访问 → 提示扩大权限
    - 真无内容（refused and not truncated_by_acl）：知识库无相关内容

设计 §5.6："权限收窄导致的空结果要显式告知"。检索层产出三信号
（refused / truncated_by_acl / n_acl_filtered），但本模块只依据
truncated_by_acl 生成分支文案——refused 在上游 _chat_core 门控，n_acl_filtered
是观测/审计字段（透传到 ChatResponse），不决定用户文案（部分越权剔除但结果
仍填满 fuse_top 时不置 truncated_by_acl，此时提示权限反而误导）。
"""

from __future__ import annotations

from retrieval.core import RetrieveResult

# ACL 收窄：有越权剔除导致的空/低质结果 → 提示权限
_ACL_REFUSAL = (
    "知识库中未找到您有权访问的相关内容。"
    "这可能是由于您的部门权限范围受限——您可尝试联系管理员确认是否需要扩大访问范围。"
)

# 真无内容：知识库无相关内容
_NO_CONTENT_REFUSAL = "知识库中未找到与该问题相关的内容。"

# 生成服务不可用：检索有结果但生成失败（网络/超时/空 content），降级拒答（审视 S3）
GENERATION_UNAVAILABLE = "生成服务暂时不可用，无法给出回答。请稍后重试。"

# 检索服务不可用：检索基础设施失败（PG/Milvus/ES/TEI），降级拒答（审视 H1/F1）
RETRIEVAL_UNAVAILABLE = "检索服务暂时不可用，无法给出回答。请稍后重试。"

# 注入拦截（§6.3 项1）：query 命中注入攻击形态，入口拦截
INJECTION_BLOCKED = "该请求包含可能试图操纵系统的指令，已被拦截。"

# 输出审查拦截（§6.3 项6）：生成答案疑似泄漏系统提示 / 顺从注入，拦截不返回
OUTPUT_BLOCKED = "生成的回答未通过安全审查，已被拦截。"


def refusal_message(result: RetrieveResult) -> str:
    """依据检索结果的三信号生成分支拒答文案。

    判定优先级：ACL 收窄 > 真无内容。ACL 收窄更敏感（安全侧），优先提示。
    """
    if result.truncated_by_acl:
        return _ACL_REFUSAL
    return _NO_CONTENT_REFUSAL


__all__ = [
    "GENERATION_UNAVAILABLE",
    "INJECTION_BLOCKED",
    "OUTPUT_BLOCKED",
    "RETRIEVAL_UNAVAILABLE",
    "refusal_message",
]

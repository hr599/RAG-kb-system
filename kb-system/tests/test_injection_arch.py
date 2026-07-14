"""注入六项里的架构约束守卫（M5 §6.3 项4/项5）——不变量测试，非新功能。

项4 投毒面收敛：写=入库权限，上传文档默认只落上传者所属组（普通用户无法向他人知识库注入）。
项5 工具最小权限：生成链路（gen/*）不暴露任何写/入库能力，无写工具可被注入劫持。

这两项靠架构保证，此处用守卫测试锁定——若未来有人在 gen/ 引入写操作、或让 ingest 允许
跨组自赋权，测试即红。三层 ACL 越权隔离本身另有 test_authz_revoke / _revoke_probe / B2 覆盖，
此处不重复，只钉架构不变量。
"""

from __future__ import annotations

import pathlib

_GEN_DIR = pathlib.Path(__file__).resolve().parent.parent / "gen"

# 写/入库能力痕迹：生成链路一旦出现即违反项5（工具最小权限）
_WRITE_TOKENS = (
    "ingest.core",
    "index.core",
    "session.commit",
    "session.add",
    "session.delete",
    "DocAcl(",
    "insert(",
)


def test_gen_path_exposes_no_write_surface() -> None:
    """项5：gen/*.py 不引入任何写/入库操作（生成链路无写工具）。"""
    offenders: list[str] = []
    for py in _GEN_DIR.glob("*.py"):
        src = py.read_text(encoding="utf-8")
        for tok in _WRITE_TOKENS:
            if tok in src:
                offenders.append(f"{py.name}:{tok}")
    assert not offenders, f"gen/ 出现写操作痕迹（违反项5 工具最小权限）：{offenders}"


def test_generator_protocol_has_no_write_method() -> None:
    """项5：Generator 抽象只暴露 generate/generate_stream，无写/删/入库方法。"""
    from gen.client import Generator

    names = {m for m in dir(Generator) if not m.startswith("_")}
    forbidden = {
        n for n in names
        if any(k in n.lower() for k in ("write", "ingest", "delete", "insert", "update", "commit"))
    }
    assert not forbidden, f"Generator 暴露疑似写方法（违反项5）：{forbidden}"
    assert "generate" in names


def test_ingest_doc_group_is_single_source_group() -> None:
    """项4：上传文档的组由来源唯一决定（group_for_source），无法自赋多组/跨组。

    投毒面收敛：一份 cninfo 文档只落 grp_finance，攻击者无法把自己的文档挂到别组视图里。
    """
    from ingest.acl_seed import SOURCE_GROUP_MAP, group_for_source

    # 每个来源映射到恰好一个组（确定性、单值）
    assert group_for_source("cninfo") == "grp_finance"
    assert group_for_source("arxiv") == group_for_source("arxiv")  # 确定性
    # 未知来源回落 grp_general（最小权限默认，非任意组）
    assert group_for_source("unknown_source_xyz") == "grp_general"
    # 映射值都是单个组字符串（非列表/可跨组）
    for src, grp in SOURCE_GROUP_MAP.items():
        assert isinstance(grp, str) and grp.startswith("grp_"), f"{src}→{grp} 非单组"

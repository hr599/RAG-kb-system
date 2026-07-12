"""模拟 ACL 赋权脚本（v2 §2.3）。

公开语料无权限属性，但权限系统必须在试点前验证。本脚本把入库的语料按来源
映射到模拟组织架构，生成 5 个测试用户与 ACL。这套模拟 ACL 是 M5 越权测试
用例的数据基础（v2 §2.3）。

赋权规则（v2 §2.3）：
    年报/SEC  → grp_finance
    国标/法规 → grp_legal
    代码/arXiv→ grp_rd
    邮件      → grp_hr（classification=1）
    Office    → 按模板内容分配（默认 grp_general）
    classification：10% 随机标 2（核心），邮件固定 1，其余默认 0

关键：acl_version 初始为 1（DDL default），赋权是初始化不是变更，
不改 acl_version。变更传播机制（bump + ES update）留到 M5。

用法：
    python -m ingest.acl_seed                # 对已入库文档赋权
    python -m ingest.acl_seed --dry-run      # 只统计不写
"""

from __future__ import annotations

import argparse
import logging
import random
from collections import Counter
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from ingest.db import get_sessionmaker
from ingest.models import DocAcl, Document, UserGroup

logger = logging.getLogger(__name__)

# 固定随机种子：保证赋权结果可复现（越权测试用例依赖稳定的 ACL 分布）
DEFAULT_SEED = 42

# 来源 → 组映射。source 值与连接器标识一致（connectors/*.py 的 source 参数）。
SOURCE_GROUP_MAP: dict[str, str] = {
    "cninfo": "grp_finance",  # 巨潮年报/公告
    "sec_edgar": "grp_finance",  # SEC 财报
    "govstandards": "grp_legal",  # 国标/法规
    "arxiv": "grp_rd",  # arXiv 论文
    "github": "grp_rd",  # 代码仓库
    "enron": "grp_hr",  # 邮件
    "office_synth": "grp_general",  # 合成 Office（通用）
}

# 来源 → 默认 classification。邮件类固定 1（v2 §2.3），其余随机。
SOURCE_DEFAULT_CLASSIFICATION: dict[str, int] = {
    "enron": 1,
}

# 5 类测试用户（v2 §2.3）。user_id / 归属组 / 密级上限（clearance）。
# clearance 决定该用户能读哪些 classification 的文档（Milvus 粗过滤 classification<=clearance）。
TEST_USERS: list[dict[str, object]] = [
    {"user_id": "u_finance_mgr", "group_id": "grp_finance", "clearance": 2},  # 财务主管，核心
    {"user_id": "u_legal", "group_id": "grp_legal", "clearance": 1},
    {"user_id": "u_rd", "group_id": "grp_rd", "clearance": 1},
    {"user_id": "u_hr", "group_id": "grp_hr", "clearance": 1},
    {"user_id": "u_admin", "group_id": "grp_admin", "clearance": 2},  # 管理员，全密级
]

# 核心文档占比（v2 §2.3：10% 随机标 classification=2）
CORE_RATIO = 0.10


@dataclass
class AclSeedStats:
    """赋权统计，供 CLI 输出与测试断言。"""

    docs_total: int
    docs_classified: Counter  # classification → count
    acl_entries: int
    users: int
    acl_groups_synced: int = 0  # 回填 documents.acl_groups 的文档数（progress B1）

    def summary(self) -> str:
        return (
            f"docs={self.docs_total} "
            f"classification={dict(self.docs_classified)} "
            f"acl_entries={self.acl_entries} users={self.users} "
            f"acl_groups_synced={self.acl_groups_synced}"
        )


def classify_doc(source: str, rng: random.Random) -> int:
    """根据来源与随机数决定单个文档的 classification。"""
    if source in SOURCE_DEFAULT_CLASSIFICATION:
        return SOURCE_DEFAULT_CLASSIFICATION[source]
    return 2 if rng.random() < CORE_RATIO else 0


def group_for_source(source: str) -> str:
    """来源 → 组。未知来源归 grp_general。"""
    return SOURCE_GROUP_MAP.get(source, "grp_general")


def derive_groups_from_acl(session: Session, doc_id) -> list[str]:
    """从 doc_acl 表（权威）派生某 doc 的授权组列表（去重排序）。

    R1（§5.23）共享派生点：acl_groups 列和 ES acl_groups 都应从 doc_acl 表派生，
    消除"双真值源"漂移。sync_acl_groups（批量回填列）和 refresh_acl_one（刷 ES）
    都复用本函数，确保"表 → 列/ES"的派生逻辑只有一处真相源。

    doc_acl 始终是权威（§6.1 第 3 层兜底联查本表）；acl_groups 列只是其去规范化快照。
    """
    return sorted(session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc_id)))


def sync_acl_groups(session: Session, doc_ids: list | None = None) -> int:
    """把 doc_acl（权威）聚合回填 documents.acl_groups（去规范化快字段）。返回更新行数。

    progress B1：documents.acl_groups 是 ES 索引读取的去规范化字段，但 acl_seed 早先只写
    doc_acl 表、从不填此列 → ES 侧 acl_groups 全空、三层 ACL 第 2 层无数据可过滤。
    R1（§5.23）：派生逻辑抽到 derive_groups_from_acl，本函数与 refresh_acl_one 共用，
    doc_acl 始终是权威，此列只是其快照，避免双写漂移。

    doc_ids 为空则回填全部文档（首次全量补齐）；否则仅指定文档（增量赋权 / 撤销后同步）。
    """
    stmt = select(Document)
    if doc_ids is not None:
        if not doc_ids:
            return 0
        stmt = stmt.where(Document.doc_id.in_(doc_ids))

    updated = 0
    for doc in session.scalars(stmt):
        groups = derive_groups_from_acl(session, doc.doc_id)
        if list(doc.acl_groups or []) != groups:
            doc.acl_groups = groups
            updated += 1
    return updated


def seed_users(session: Session) -> int:
    """写入 5 个测试用户的组归属。返回写入行数。"""
    count = 0
    for u in TEST_USERS:
        existing = session.scalar(
            select(UserGroup).where(
                UserGroup.user_id == u["user_id"], UserGroup.group_id == u["group_id"]
            )
        )
        if existing is None:
            session.add(UserGroup(user_id=u["user_id"], group_id=u["group_id"]))  # type: ignore[arg-type]
            count += 1
    return count


def seed_acls(
    session: Session,
    *,
    seed: int = DEFAULT_SEED,
    dry_run: bool = False,
) -> AclSeedStats:
    """对已入库文档赋权（classification + doc_acl）。

    幂等语义：以「该文档是否已有任意 doc_acl 行」作为是否首次赋权的判据。
    首次（无 doc_acl）：计算 classification + 写 doc_acl。
    非首次（已有 doc_acl）：classification 与 ACL 均保持不变（保证越权测试用例稳定）。
    这样重跑不会因 rng 重置而改变已固化文档的密级。
    """
    rng = random.Random(seed)

    docs = list(session.scalars(select(Document)).all())
    docs_classified: Counter = Counter()
    acl_count = 0

    for doc in docs:
        group = group_for_source(doc.source)

        # 判断是否首次赋权：该文档是否已有 doc_acl 行
        existing_acl = session.scalar(select(DocAcl).where(DocAcl.doc_id == doc.doc_id).limit(1))

        if existing_acl is None:
            # 首次：计算 classification（仅当仍为默认 0 时，避免覆盖外部显式设置的密级）
            if doc.classification == 0:
                doc.classification = classify_doc(doc.source, rng)
            if not dry_run:
                session.add(DocAcl(doc_id=doc.doc_id, group_id=group, perm=1))
                acl_count += 1

        docs_classified[doc.classification] += 1

    user_count = 0
    synced = 0
    if not dry_run:
        user_count = seed_users(session)
        # B1：把 doc_acl 回填到 documents.acl_groups（ES 读的去规范化字段）。
        # 幂等：已同步的行值不变、不计入 updated。重跑 acl_seed 即补齐存量空 acl_groups。
        session.flush()
        synced = sync_acl_groups(session)

    if not dry_run:
        session.commit()

    return AclSeedStats(
        docs_total=len(docs),
        docs_classified=docs_classified,
        acl_entries=acl_count,
        users=user_count,
        acl_groups_synced=synced,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="模拟 ACL 赋权（v2 §2.3）")
    parser.add_argument("--dry-run", action="store_true", help="只统计不写库")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子（默认 42）")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    session = get_sessionmaker()()
    try:
        stats = seed_acls(session, seed=args.seed, dry_run=args.dry_run)
        prefix = "[dry-run] " if args.dry_run else ""
        logger.info("%sACL 赋权完成：%s", prefix, stats.summary())
    finally:
        session.close()


if __name__ == "__main__":
    main()


__all__ = [
    "CORE_RATIO",
    "SOURCE_DEFAULT_CLASSIFICATION",
    "SOURCE_GROUP_MAP",
    "TEST_USERS",
    "AclSeedStats",
    "classify_doc",
    "derive_groups_from_acl",
    "group_for_source",
    "seed_acls",
    "seed_users",
    "sync_acl_groups",
]

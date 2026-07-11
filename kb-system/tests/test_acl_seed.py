"""模拟 ACL 赋权逻辑单测（v2 §2.3）。

验证 DoD：五类模拟用户 ACL 就位；来源→组映射正确；classification 分布合理。
"""

from __future__ import annotations

import random

from sqlalchemy import func, select

from ingest.acl_seed import (
    CORE_RATIO,
    TEST_USERS,
    classify_doc,
    group_for_source,
    seed_acls,
    seed_users,
    sync_acl_groups,
)
from ingest.core import ingest_one
from ingest.models import DocAcl, Document, UserGroup


def test_group_for_source_mapping() -> None:
    """来源 → 组映射符合 v2 §2.3。"""
    assert group_for_source("cninfo") == "grp_finance"
    assert group_for_source("sec_edgar") == "grp_finance"
    assert group_for_source("govstandards") == "grp_legal"
    assert group_for_source("arxiv") == "grp_rd"
    assert group_for_source("github") == "grp_rd"
    assert group_for_source("enron") == "grp_hr"
    assert group_for_source("office_synth") == "grp_general"
    assert group_for_source("unknown_source") == "grp_general"  # 兜底


def test_classify_doc_email_fixed() -> None:
    """邮件来源 classification 固定为 1。"""
    rng = random.Random(42)
    for _ in range(50):
        assert classify_doc("enron", rng) == 1


def test_classify_doc_core_ratio() -> None:
    """非邮件来源约 10% 标核心（classification=2），其余 0。"""
    rng = random.Random(42)
    n = 2000
    results = [classify_doc("cninfo", rng) for _ in range(n)]
    core_count = sum(1 for c in results if c == 2)
    ratio = core_count / n
    # 大数定律：2000 样本下 CORE_RATIO=0.10 应在 ±2% 内
    assert abs(ratio - CORE_RATIO) < 0.02, f"核心占比 {ratio} 偏离 {CORE_RATIO}"
    # 其余全为 0（非邮件来源不产生 1）
    assert all(c in (0, 2) for c in results)


def test_seed_users_writes_five(db_session) -> None:  # type: ignore[no-untyped-def]
    """写入 5 个测试用户。"""
    count = seed_users(db_session)
    db_session.commit()
    assert count == 5

    users = db_session.scalars(select(UserGroup)).all()
    user_ids = {u.user_id for u in users}
    assert user_ids == {u["user_id"] for u in TEST_USERS}


def test_seed_users_idempotent(db_session) -> None:  # type: ignore[no-untyped-def]
    """重复运行 seed_users 不产生重复行（幂等）。"""
    seed_users(db_session)
    db_session.commit()
    second_count = seed_users(db_session)
    db_session.commit()
    assert second_count == 0  # 第二次无新增
    count = db_session.scalar(select(func.count()).select_from(UserGroup))
    assert count == 5


def test_seed_acls_assigns_by_source(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """每个文档按来源分到对应组，doc_acl 行数 = 文档数。"""
    # 入库若干文档，覆盖多个来源
    for source in ["cninfo", "govstandards", "arxiv", "enron", "github"]:
        ingest_one(
            session=db_session,
            storage=mem_storage,
            content=source.encode(),
            source=source,
            ext="pdf",
        )
    db_session.commit()

    stats = seed_acls(db_session, seed=42)
    assert stats.docs_total == 5
    assert stats.acl_entries == 5

    # 验证每个文档的 doc_acl 组与来源映射一致
    from ingest.models import Document

    docs = db_session.scalars(select(Document)).all()
    for doc in docs:
        acl = db_session.scalar(select(DocAcl).where(DocAcl.doc_id == doc.doc_id))
        assert acl is not None
        assert acl.group_id == group_for_source(doc.source)
        assert acl.perm == 1


def test_seed_acls_email_classification_fixed(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """邮件文档 classification 固定为 1（即使来源列表赋权也保持）。"""
    from ingest.core import ingest_one

    for i in range(10):
        ingest_one(
            session=db_session,
            storage=mem_storage,
            content=f"mail{i}".encode(),
            source="enron",
            ext="eml",
        )
    db_session.commit()

    seed_acls(db_session, seed=42)

    from ingest.models import Document

    docs = db_session.scalars(select(Document).where(Document.source == "enron")).all()
    assert len(docs) == 10
    assert all(d.classification == 1 for d in docs)


def test_seed_acls_idempotent(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """重复赋权不产生重复 doc_acl，classification 不变（保证越权测试用例稳定）。"""
    for i in range(20):
        ingest_one(
            session=db_session,
            storage=mem_storage,
            content=f"d{i}".encode(),
            source="cninfo",
            ext="pdf",
        )
    db_session.commit()

    first = seed_acls(db_session, seed=42)
    second = seed_acls(db_session, seed=42)  # 再跑一次

    assert second.acl_entries == 0  # 无新增
    assert second.users == 0

    # classification 分布两次一致
    assert first.docs_classified == second.docs_classified


def test_seed_acls_dry_run(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """--dry-run 不写库。"""
    ingest_one(session=db_session, storage=mem_storage, content=b"x", source="cninfo", ext="pdf")
    db_session.commit()

    stats = seed_acls(db_session, seed=42, dry_run=True)
    assert stats.docs_total == 1
    # dry_run 不 commit；doc_acl 应为空（未写入）
    acl_count = db_session.scalar(select(func.count()).select_from(DocAcl))
    assert acl_count == 0


def test_seed_acls_reproducible_across_runs(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """固定种子下，两次独立赋权的 classification 分布完全一致（可复现）。"""
    # 用两套独立数据，相同种子，验证分类逻辑可复现
    for i in range(100):
        ingest_one(
            session=db_session,
            storage=mem_storage,
            content=f"a{i}".encode(),
            source="cninfo",
            ext="pdf",
        )
    db_session.commit()

    stats1 = seed_acls(db_session, seed=42)
    # 记录分布
    dist1 = dict(stats1.docs_classified)

    # 重置 classification 回 0 再跑（模拟从干净状态重新赋权）
    from ingest.models import Document

    docs = db_session.scalars(select(Document)).all()
    for d in docs:
        d.classification = 0
    # 清掉 acl 以便重新计数
    db_session.query(DocAcl).delete()
    db_session.commit()

    stats2 = seed_acls(db_session, seed=42)
    dist2 = dict(stats2.docs_classified)

    assert dist1 == dist2


def test_seed_acls_syncs_acl_groups(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """B1：seed_acls 把 doc_acl 回填到 documents.acl_groups（ES 读的去规范化字段）。"""
    for source in ["cninfo", "arxiv", "github"]:
        ingest_one(
            session=db_session,
            storage=mem_storage,
            content=source.encode(),
            source=source,
            ext="pdf",
        )
    db_session.commit()

    stats = seed_acls(db_session, seed=42)
    assert stats.acl_groups_synced == 3  # 3 篇均被回填

    docs = db_session.scalars(select(Document)).all()
    for doc in docs:
        # 去规范化数组 == doc_acl 里该 doc 的组集合
        assert doc.acl_groups == [group_for_source(doc.source)]


def test_sync_acl_groups_backfills_preexisting_empty(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """B1 现场复现：doc_acl 已有行但 acl_groups 空（旧 acl_seed 遗留）→ 独立回填补齐。"""
    ingest_one(session=db_session, storage=mem_storage, content=b"x", source="cninfo", ext="pdf")
    db_session.commit()
    doc = db_session.scalar(select(Document))
    # 模拟旧状态：doc_acl 已写、acl_groups 仍为空
    db_session.add(DocAcl(doc_id=doc.doc_id, group_id="grp_finance", perm=1))
    doc.acl_groups = []
    db_session.commit()

    updated = sync_acl_groups(db_session)
    db_session.commit()
    assert updated == 1
    assert db_session.get(Document, doc.doc_id).acl_groups == ["grp_finance"]

    # 幂等：再跑无变更
    assert sync_acl_groups(db_session) == 0


def test_sync_acl_groups_multi_group_sorted(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """多组 doc_acl 聚合为去重排序数组（撤销/多组场景）。"""
    ingest_one(session=db_session, storage=mem_storage, content=b"m", source="cninfo", ext="pdf")
    db_session.commit()
    doc = db_session.scalar(select(Document))
    db_session.add_all(
        [
            DocAcl(doc_id=doc.doc_id, group_id="grp_z", perm=1),
            DocAcl(doc_id=doc.doc_id, group_id="grp_a", perm=1),
        ]
    )
    db_session.commit()

    sync_acl_groups(db_session, doc_ids=[doc.doc_id])
    db_session.commit()
    assert db_session.get(Document, doc.doc_id).acl_groups == ["grp_a", "grp_z"]

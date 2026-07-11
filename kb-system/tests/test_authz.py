"""最小 authz 单测：coarse_scope / check（doc_acl×groups + acl_version 缓存）/ load_user。"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.orm import Session

from authz.core import AclChecker, User, coarse_scope, load_user
from ingest.acl_seed import seed_users
from ingest.models import DocAcl, Document


def _make_doc(session: Session, *, acl_group: str, classification: int = 0) -> Document:
    sha = f"az{uuid4().hex[:60]}"
    doc = Document(sha256=sha, logical_key=sha, source="cninfo", classification=classification)
    session.add(doc)
    session.flush()
    session.add(DocAcl(doc_id=doc.doc_id, group_id=acl_group, perm=1))
    session.commit()
    return doc


def test_coarse_scope_maps_clearance() -> None:
    scope = coarse_scope(User("u", groups=["g"], clearance=2, tenant_id="t1"))
    assert scope.tenant_id == "t1"
    assert scope.max_classification == 2


def test_check_grants_on_group_intersection(db_session: Session) -> None:
    doc = _make_doc(db_session, acl_group="grp_finance")
    checker = AclChecker()
    assert checker.check(db_session, User("u", groups=["grp_finance"]), str(doc.doc_id)) is True
    assert checker.check(db_session, User("u", groups=["grp_rd"]), str(doc.doc_id)) is False


def test_check_denies_missing_or_not_current(db_session: Session) -> None:
    checker = AclChecker()
    # 不存在
    assert checker.check(db_session, User("u", groups=["grp_finance"]), str(uuid4())) is False
    # 非当前版本
    doc = _make_doc(db_session, acl_group="grp_finance")
    doc.is_current = False
    db_session.commit()
    assert checker.check(db_session, User("u", groups=["grp_finance"]), str(doc.doc_id)) is False


def test_check_cache_invalidated_by_acl_version(db_session: Session) -> None:
    """撤销即时生效核心：改 doc_acl + bump acl_version → 缓存键变，复核拒绝。"""
    doc = _make_doc(db_session, acl_group="grp_finance")
    checker = AclChecker()
    user = User("u", groups=["grp_finance"])
    assert checker.check(db_session, user, str(doc.doc_id)) is True

    # 撤销：删 doc_acl + bump acl_version（模拟 M5 传播的 PG 侧动作）
    db_session.query(DocAcl).filter(DocAcl.doc_id == doc.doc_id).delete()
    doc.acl_version = 2
    db_session.commit()
    # 新 acl_version → 新缓存键 → 重查 PG → 无授权组 → 拒绝
    assert checker.check(db_session, user, str(doc.doc_id)) is False


def test_load_user_reads_groups_and_sim_clearance(db_session: Session) -> None:
    seed_users(db_session)
    db_session.commit()
    u = load_user(db_session, "u_finance_mgr")
    assert "grp_finance" in u.groups
    assert u.clearance == 2  # 来自 TEST_USERS 模拟 clearance
    # 未知用户：无组、最低密级
    unknown = load_user(db_session, "nobody")
    assert unknown.groups == [] and unknown.clearance == 0

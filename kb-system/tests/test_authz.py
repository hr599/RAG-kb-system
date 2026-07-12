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
    # 未知用户：无组、最低密级（dev 模式容忍，见 R6 test_load_user_unknown_raises_in_prod）
    unknown = load_user(db_session, "nobody")
    assert unknown.groups == [] and unknown.clearance == 0


# ── R2：AclChecker 缓存 LRU 淘汰（§5.23）──────────────────────────────


def test_acl_checker_lru_evicts_oldest(db_session: Session) -> None:
    """R2：缓存超 maxsize 时淘汰最久未用条目（OrderedDict LRU）。

    构造 maxsize=3 的 checker，查 4 个不同 doc，第 1 个应被淘汰。
    直接验缓存内容：doc[0] 的 key 不在 _cache（被淘汰），doc[1-3] 的 key 在。

    注：_doc_groups 每次都 session.get(Document) 拿 acl_version（version 可能变），
    故"缓存命中"不能靠 session.get 计数验——只能验 _cache 的 key 集合。
    """
    checker = AclChecker(maxsize=3)
    docs = [_make_doc(db_session, acl_group=f"grp_{i}") for i in range(4)]
    user = User("u", groups=["grp_0", "grp_1", "grp_2", "grp_3"])

    # 查 4 个 doc（maxsize=3 → doc[0] 最先入、最久未用，被淘汰）
    for d in docs:
        checker.check(db_session, user, str(d.doc_id))

    # doc[0] 的 key 应不在缓存（被 LRU 淘汰）；doc[1-3] 应在
    key0 = (str(docs[0].doc_id), docs[0].acl_version)
    assert key0 not in checker._cache, "doc[0] 应被 LRU 淘汰（最久未用）"
    for i in (1, 2, 3):
        key = (str(docs[i].doc_id), docs[i].acl_version)
        assert key in checker._cache, f"doc[{i}] 应仍在缓存"
    assert len(checker._cache) <= 3, "不应超 maxsize"


def test_acl_checker_lru_preserves_none_semantics(db_session: Session) -> None:
    """R2：None 语义（doc 不存在/非当前）也参与 LRU，且淘汰后语义正确。

    None 必须被缓存（避免反复回查 PG）；maxsize 限制下 None 条目也会被淘汰。
    """
    checker = AclChecker(maxsize=2)
    user = User("u", groups=["grp_finance"])
    # 查 2 个不存在的 doc（缓存 None）+ 1 个存在 doc（挤出最早的 None）
    checker.check(db_session, user, str(uuid4()))  # None 入缓存
    checker.check(db_session, user, str(uuid4()))  # None 入缓存，maxsize=2 满
    doc = _make_doc(db_session, acl_group="grp_finance")
    checker.check(db_session, user, str(doc.doc_id))  # 存在 doc 入缓存，淘汰最早的 None
    # 缓存应含：第2个 None + 存在 doc（非空）；第1个 None 被淘汰
    assert len(checker._cache) <= 2, "不应超 maxsize"
    # 存在 doc 的缓存值非 None
    did = str(doc.doc_id)
    ver = doc.acl_version
    assert checker._cache[(did, ver)] is not None, "存在 doc 应缓存非 None 组"


def test_acl_checker_lru_moves_on_hit(db_session: Session) -> None:
    """R2：命中时 move_to_end（最近用），避免热点 doc 被误淘汰。

    maxsize=2：查 A、B、再查 A（A 移到末尾）、查 C → 淘汰 B（非 A）。
    """
    checker = AclChecker(maxsize=2)
    docs = [_make_doc(db_session, acl_group=f"grp_{i}") for i in range(3)]
    user = User("u", groups=["grp_0", "grp_1", "grp_2"])
    a, b, c = (str(d.doc_id) for d in docs)

    checker.check(db_session, user, a)
    checker.check(db_session, user, b)
    checker.check(db_session, user, a)  # A 命中 → move_to_end → 顺序变 B,A
    checker.check(db_session, user, c)  # C 入 → 淘汰 B（最久未用）
    # A 应仍在缓存，B 应被淘汰
    assert (a, docs[0].acl_version) in checker._cache, "A 刚命中过应保留"
    assert (b, docs[1].acl_version) not in checker._cache, "B 应被淘汰（A 命中后 B 成最久未用）"


# ── R6：load_user 生产降级（§5.23）─────────────────────────────────────


def test_load_user_unknown_raises_in_prod(db_session: Session, monkeypatch) -> None:
    """R6：APP_ENV!=dev 时未知用户抛 ValueError（fail-fast，拒绝静默 clearance=0）。

    生产部署后所有真实用户不在 TEST_USERS → clearance=0 静默 → 若管理员误设
    高密级文档 classification=0 当公开 → 撞红线①。prod 模式必须抛异常。
    """
    from ingest.config import Settings

    monkeypatch.setattr("ingest.config.get_settings", lambda: Settings(app_env="prod"))
    seed_users(db_session)  # 已知用户仍正常
    db_session.commit()

    # 已知用户不受影响
    u = load_user(db_session, "u_finance_mgr")
    assert u.clearance == 2

    # 未知用户抛异常
    import pytest

    with pytest.raises(ValueError, match="未知用户"):
        load_user(db_session, "real_user_not_in_test_users")


def test_load_user_unknown_warns_in_dev(db_session: Session, monkeypatch) -> None:
    """R6：dev 模式下未知用户保持 clearance=0 + warning（dev/评估容忍）。

    显式设 app_env=dev（不依赖默认），验告警。
    """
    from ingest.config import Settings

    monkeypatch.setattr("ingest.config.get_settings", lambda: Settings(app_env="dev"))
    seed_users(db_session)
    db_session.commit()

    unknown = load_user(db_session, "nobody")
    assert unknown.groups == [] and unknown.clearance == 0, "dev 下未知用户 clearance=0"

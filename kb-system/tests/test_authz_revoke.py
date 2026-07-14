"""M5 撤销传播链路测试（红线②：撤销 <5s 端到端生效）。

覆盖 authz/admin.py 的 revoke_doc_acl / grant_doc_acl，验三层 ACL 撤销链路：
    - SQLite 层（进 CI）：revoke 删行 + refresh + bump version + check 失效的逻辑正确性
    - 跨 session 层（进 CI）：撤销后新 session 读到新 acl_version + doc_acl 真值
    - InMemory store 层（进 CI）：ES 侧 acl_groups 传播到 InMemoryFullTextStore

真连 PG+ES+Milvus 的端到端 <5s 计时 + 5×20 越权矩阵由 eval/_revoke_probe.py 真跑
（连本机 8 服务），不进 CI。本文件验"机制正确"，真跑验"时效与端到端隔离"。
"""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session, sessionmaker

from authz.admin import grant_doc_acl, revoke_doc_acl
from authz.core import AclChecker, User
from chunk.core import chunk_one
from index.core import index_one
from index.embedder import FakeEmbedder
from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from ingest.models import DocAcl, Document
from parse.storage import InMemoryParsedStorage

_MD = (
    "# 报告\n\n## 第一节 经营分析\n\n"
    + ("这是一段足够长的经营分析正文内容。" * 60)
    + "\n\n## 第二节 财务\n\n| 项 | 值 |\n| --- | --- |\n| 收入 | 100 |\n| 利润 | 20 |\n"
)


def _make_doc(session: Session, storage: InMemoryParsedStorage, source="cninfo"):
    """造一个 chunked + indexed 的 doc，初始授权 grp_finance + grp_admin。"""
    sha = f"rvk{uuid4().hex[:59]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        status="parsed",
        acl_groups=["grp_finance", "grp_admin"],
        classification=0,
        tenant_id="default",
    )
    session.add(doc)
    session.flush()
    storage.write_content_md(doc.doc_id, _MD)
    chunk_one(session=session, storage=storage, doc_id=doc.doc_id)
    session.commit()
    # doc_acl 初始授权 grp_finance + grp_admin
    session.query(DocAcl).filter(DocAcl.doc_id == doc.doc_id).delete()
    for g in ["grp_finance", "grp_admin"]:
        session.add(DocAcl(doc_id=doc.doc_id, group_id=g, perm=1))
    session.commit()
    emb, vs, fts = FakeEmbedder(dim=64), InMemoryVectorStore(), InMemoryFullTextStore()
    index_one(
        session=session,
        storage=storage,
        embedder=emb,
        vector_store=vs,
        fulltext_store=fts,
        doc_id=doc.doc_id,
    )
    session.commit()
    return doc, fts


# ---------- revoke 基本逻辑 ----------


def test_revoke_removes_group_and_bumps_version(db_session: Session) -> None:
    """revoke 删 doc_acl 行 + bump acl_version + 刷 ES acl_groups。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    acl_ver_before = db_session.get(Document, doc.doc_id).acl_version

    ok = revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()

    assert ok is True
    # doc_acl 行已删（只剩 grp_admin）
    groups = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert groups == ["grp_admin"]
    # acl_version bump（C3：缓存失效不变量）
    assert db_session.get(Document, doc.doc_id).acl_version == acl_ver_before + 1
    # ES 侧 acl_groups 已传播（R1：从表派生，只剩 grp_admin）
    for d in fts._docs.values():
        if d.doc_id == str(doc.doc_id):
            assert d.acl_groups == ["grp_admin"], "ES 应反映撤销后的授权集"


def test_revoke_invalidates_acl_checker_cache(db_session: Session) -> None:
    """撤销后 AclChecker 缓存失效：同 checker 实例，撤销前 True → 撤销后 False。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    checker = AclChecker()
    user_fin = User(user_id="u1", groups=["grp_finance"])

    # 撤销前：grp_finance 命中
    assert checker.check(db_session, user_fin, str(doc.doc_id)) is True
    # 撤销 grp_finance
    revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()
    # 同 checker 实例（带旧缓存），撤销后应 False（缓存因 acl_version bump 失效）
    assert checker.check(db_session, user_fin, str(doc.doc_id)) is False


def test_revoke_preserves_other_groups(db_session: Session) -> None:
    """撤销 grp_finance 不影响 grp_admin 用户（最小权限变更粒度）。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    checker = AclChecker()
    user_fin = User(user_id="u1", groups=["grp_finance"])
    user_adm = User(user_id="u2", groups=["grp_admin"])

    revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()

    assert checker.check(db_session, user_fin, str(doc.doc_id)) is False
    assert checker.check(db_session, user_adm, str(doc.doc_id)) is True


# ---------- 跨 session 撤销生效（S1 同类不变量，针对 revoke）----------


def test_revoke_persists_across_session(sqlite_engine, db_session: Session) -> None:
    """撤销后跨 session 仍生效（S1 同类：bump 必须落库，不能只在 session 内存）。

    关掉 session A、开 session B 重查：抓"revoke 没 commit / acl_version 没落库"的回归。
    revoke_doc_acl 自己不 commit（调用方负责），本测试显式 commit 后跨 session 验证。
    """
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    acl_ver_before = db_session.get(Document, doc.doc_id).acl_version
    doc_id = doc.doc_id

    revoke_doc_acl(
        session=db_session, doc_id=doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()

    # 关 session A，开全新 session B
    db_session.close()
    SessionB = sessionmaker(bind=sqlite_engine, future=True)
    sb = SessionB()
    try:
        doc_b = sb.get(Document, doc_id)
        assert doc_b is not None
        # acl_version bump 落库
        assert doc_b.acl_version == acl_ver_before + 1, (
            "revoke 后 acl_version 未跨 session 持久化（撞红线②）"
        )
        # doc_acl 真值落库（grp_finance 已删）
        groups_b = sorted(sb.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc_id)))
        assert groups_b == ["grp_admin"]
        # 新 checker 在 session B 上复核：grp_finance 用户 False
        checker = AclChecker()
        assert checker.check(sb, User(user_id="u1", groups=["grp_finance"]), str(doc_id)) is False
    finally:
        sb.close()


def test_revoke_rollback_on_failure_keeps_acl(db_session: Session) -> None:
    """refresh 阶段抛异常 → rollback → doc_acl 行应回滚到撤销前（事务原子性）。

    用一个写就抛异常的 FakeFullTextStore 模拟 ES 写失败，验 revoke 的失败路径：
    rollback 后 doc_acl 应仍是撤销前的完整集（grp_finance + grp_admin）。
    """
    doc, _fts_ok = _make_doc(db_session, InMemoryParsedStorage())

    class _ExplodingFTS:
        def update_acl_by_doc(self, doc_id: str, acl_groups: list[str]) -> None:
            raise RuntimeError("模拟 ES 不可达")

    with pytest.raises(RuntimeError, match="模拟 ES 不可达"):
        revoke_doc_acl(
            session=db_session,
            doc_id=doc.doc_id,
            group_id="grp_finance",
            fulltext_store=_ExplodingFTS(),
        )
    db_session.rollback()  # 调用方兜底 rollback

    # rollback 后 doc_acl 恢复完整集（事务原子性）
    groups = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert groups == ["grp_admin", "grp_finance"], "ES 写失败应 rollback doc_acl"


def test_revoke_idempotent_no_extra_bump(db_session: Session) -> None:
    """审视 R1（§5.33 第1轮 I4）：重复撤销不应再 bump acl_version / 刷 ES。

    原实现无条件 delete + refresh，重复撤销会单调增 acl_version 且对全索引刷 ES。
    修复：revoke 内部先 SELECT，行已不存在则直接返回（不 bump、不写 ES）。
    本测试验：第一次撤销 bump version（v1→v2）；第二次撤销（行已无）不再 bump（仍 v2）。
    """
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    v0 = db_session.get(Document, doc.doc_id).acl_version

    revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()
    v1 = db_session.get(Document, doc.doc_id).acl_version
    assert v1 == v0 + 1, "第一次撤销应 bump"

    revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()
    v2 = db_session.get(Document, doc.doc_id).acl_version
    assert v2 == v1, f"重复撤销不应再 bump（v1={v1}, v2={v2}）"


def test_grant_restores_access_after_revoke(db_session: Session) -> None:
    """撤销 → grant 恢复：双向幂等闭环（测试 setup / 演示恢复基线）。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    checker = AclChecker()
    user_fin = User(user_id="u1", groups=["grp_finance"])

    revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()
    assert checker.check(db_session, user_fin, str(doc.doc_id)) is False

    acl_ver_after_revoke = db_session.get(Document, doc.doc_id).acl_version
    ok = grant_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()

    assert ok is True
    # grant 又 bump 一次 version
    assert db_session.get(Document, doc.doc_id).acl_version == acl_ver_after_revoke + 1
    # 恢复访问
    assert checker.check(db_session, user_fin, str(doc.doc_id)) is True


def test_grant_idempotent_no_duplicate_row(db_session: Session) -> None:
    """grant 已存在的 (doc_id, group_id) 不重复加行（幂等）。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    acl_ver_before = db_session.get(Document, doc.doc_id).acl_version

    # grp_finance 已存在，再 grant 一次
    grant_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()

    rows = list(
        db_session.scalars(
            select(DocAcl).where(DocAcl.doc_id == doc.doc_id, DocAcl.group_id == "grp_finance")
        )
    )
    assert len(rows) == 1, "grant 幂等：已有行不重复加"
    # 仍 bump version（运行时变更走完整传播，与 seed_acls 初始化不同）
    assert db_session.get(Document, doc.doc_id).acl_version == acl_ver_before + 1


# ---------- 边界 ----------


def test_revoke_nonexistent_doc_is_noop(db_session: Session) -> None:
    """撤销不存在的 doc → False，不抛异常（安全空操作）。"""
    fts = InMemoryFullTextStore()
    ok = revoke_doc_acl(
        session=db_session,
        doc_id=uuid4(),
        group_id="grp_finance",
        fulltext_store=fts,
    )
    assert ok is False


def test_revoke_not_current_doc_is_noop(db_session: Session) -> None:
    """撤销 is_current=False 的 doc → False（与 refresh_acl_one 语义一致）。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    doc.is_current = False
    db_session.commit()

    ok = revoke_doc_acl(
        session=db_session, doc_id=doc.doc_id, group_id="grp_finance", fulltext_store=fts
    )
    assert ok is False
    # doc_acl 未动（未传播）
    groups = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert groups == ["grp_admin", "grp_finance"]


def test_revoke_accepts_str_doc_id(db_session: Session) -> None:
    """revoke 的 doc_id 接受 str（API 层传 str，内部转 UUID）。"""
    doc, fts = _make_doc(db_session, InMemoryParsedStorage())
    ok = revoke_doc_acl(
        session=db_session, doc_id=str(doc.doc_id), group_id="grp_finance", fulltext_store=fts
    )
    db_session.commit()
    assert ok is True
    groups = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert groups == ["grp_admin"]

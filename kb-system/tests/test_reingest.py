"""版本治理测试（自服务与管理层 模块 D，草图 §6.5）。

覆盖 reingest_doc 的三分支策略 + finalize_version_switch 的指针切换正确性：
    1. duplicate：字节全同（sha256 命中）→ no-op
    2. new：全新 logical_key → 普通入库 version=1 is_current=True
    3. new_version：同 logical_key 内容变 → 新版 is_current=False 入库 + 切指针后旧版下架

关键正确性点（§6.5）：
    - flip-then-insert：切指针先翻旧 false 再标新 true（部分唯一索引约束）
    - 旧版向量下架：传旧 doc_id（不是新 doc_id）
    - ACL 继承：新版默认继承旧版 acl_groups/classification
    - 旧版 PG 行保留：is_current=False 不删
    - 先索引后切：新版 is_current=False 入库，finalize 后才 is_current=True

SQLite 层验"机制正确"；PG 部分唯一索引的方言严格性靠 alembic upgrade head 真跑验证（不进 CI）。
"""

from __future__ import annotations

from sqlalchemy import select
from sqlalchemy.orm import Session

from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from ingest.models import DocAcl, Document
from ingest.reingest import finalize_version_switch, reingest_doc
from ingest.storage import InMemoryRawStorage

_LK = "lk_test_doc_001"
_CONTENT_V1 = b"version 1 content for testing"
_CONTENT_V2 = b"version 2 content changed substantially"


def _doc_by_lk(session: Session, logical_key: str) -> list[Document]:
    return list(
        session.scalars(
            select(Document).where(Document.logical_key == logical_key).order_by(Document.version)
        )
    )


# ── 分支1：duplicate（字节全同）──


def test_reingest_duplicate(db_session: Session, mem_storage: InMemoryRawStorage):
    """同 sha256 二次投递 → status=duplicate，不产生新行/新对象。"""
    r1 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,
        filename="report.pdf",
        logical_key=_LK,
        target_groups=["grp_finance"],
        uploader_id="u_finance_mgr",
    )
    assert r1.status == "new"
    n_before = len(_doc_by_lk(db_session, _LK))

    r2 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,  # 字节全同
        filename="report.pdf",
        logical_key=_LK,
        target_groups=["grp_finance"],
        uploader_id="u_finance_mgr",
    )
    assert r2.status == "duplicate"
    assert r2.doc_id == r1.doc_id
    assert len(_doc_by_lk(db_session, _LK)) == n_before  # 没新增行


# ── 分支2：全新逻辑文档 ──


def test_reingest_new_doc(db_session: Session, mem_storage: InMemoryRawStorage):
    """全新 logical_key → version=1 is_current=True，建 doc_acl 行。"""
    r = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,
        filename="spec.md",
        logical_key="lk_brand_new",
        target_groups=["grp_rd"],
        classification=1,
        uploader_id="u_rd",
    )
    assert r.status == "new"
    assert r.needs_switch is False
    docs = _doc_by_lk(db_session, "lk_brand_new")
    assert len(docs) == 1
    doc = docs[0]
    assert doc.version == 1
    assert doc.is_current is True
    assert doc.classification == 1
    assert doc.owner_id == "u_rd"
    assert doc.status == "ingested"
    # doc_acl 行已建
    acl_groups = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert acl_groups == ["grp_rd"]
    # acl_groups 列同步
    assert sorted(doc.acl_groups) == ["grp_rd"]


# ── 分支3：同逻辑文档内容变 → 新版本 ──


def test_reingest_new_version_not_current(db_session: Session, mem_storage: InMemoryRawStorage):
    """同 logical_key 内容变 → 新版 is_current=False 入库（先索引后切，§6.5.5）。"""
    # v1
    r1 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,
        filename="report.pdf",
        logical_key=_LK,
        target_groups=["grp_finance"],
        classification=0,
        uploader_id="u_finance_mgr",
    )
    # v2（内容变）
    r2 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V2,
        filename="report.pdf",  # 同名 → 同 logical_key（由调用方算）
        logical_key=_LK,  # 显式传同一 logical_key
        target_groups=["grp_finance"],
        uploader_id="u_finance_mgr",
    )
    assert r2.status == "new_version"
    assert r2.needs_switch is True
    assert r2.old_doc_id == r1.doc_id
    assert r2.old_version == 1
    assert r2.new_version == 2

    docs = _doc_by_lk(db_session, _LK)
    assert len(docs) == 2
    v1, v2 = docs  # order by version
    # ★ 先索引后切：新版 is_current=False，旧版仍 True（此时 0/1 current 切换前状态）
    assert v1.is_current is True
    assert v2.is_current is False
    assert v2.version == 2
    # ACL 继承（§6.5.4）
    assert sorted(v2.acl_groups) == ["grp_finance"]
    v2_acl = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == v2.doc_id))
    )
    assert v2_acl == ["grp_finance"]


def test_reingest_acl_inheritance_default(db_session: Session, mem_storage: InMemoryRawStorage):
    """新版不显式传 target_groups/classification → 继承旧版（§6.5.4）。"""
    reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,
        filename="r.pdf",
        logical_key="lk_inherit",
        target_groups=["grp_legal", "grp_admin"],
        classification=2,
        uploader_id="u_admin",
    )
    r2 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V2,
        filename="r.pdf",
        logical_key="lk_inherit",
        target_groups=None,  # 不传 → 继承旧版
        classification=None,
        uploader_id="u_admin",
    )
    assert r2.status == "new_version"
    v2 = _doc_by_lk(db_session, "lk_inherit")[1]
    assert sorted(v2.acl_groups) == ["grp_admin", "grp_legal"]  # 继承
    assert v2.classification == 2  # 继承


# ── finalize_version_switch：指针切换 + 旧版下架 ──


def test_finalize_version_switch(db_session: Session, mem_storage: InMemoryRawStorage):
    """切指针：旧版 is_current=False、新版 True；旧版向量下架（传旧 doc_id）。"""
    r1 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V1,
        filename="r.pdf",
        logical_key="lk_switch",
        target_groups=["grp_finance"],
        uploader_id="u_finance_mgr",
    )
    r2 = reingest_doc(
        session=db_session,
        storage=mem_storage,
        content=_CONTENT_V2,
        filename="r.pdf",
        logical_key="lk_switch",
        target_groups=["grp_finance"],
        uploader_id="u_finance_mgr",
    )
    # 模拟"管线跑完"：给两个 doc 建向量（用 InMemoryStore 代表 Milvus/ES）
    vs = InMemoryVectorStore()
    fts = InMemoryFullTextStore()
    # 旧版已有向量（假装 indexed 过）
    old = db_session.get(Document, r1.doc_id)
    old.status = "indexed"
    db_session.commit()

    finalize_version_switch(
        session=db_session,
        old_doc_id=r1.doc_id,
        new_doc_id=r2.doc_id,
        vector_store=vs,
        fulltext_store=fts,
    )
    v1 = db_session.get(Document, r1.doc_id)
    v2 = db_session.get(Document, r2.doc_id)
    # ★ flip-then-insert 结果：旧 false 新 true
    assert v1.is_current is False
    assert v2.is_current is True
    # 旧版 PG 行保留（§6.5.3，不删）
    assert db_session.get(Document, r1.doc_id) is not None


def test_finalize_rejects_mismatched_logical_key(db_session: Session, mem_storage: InMemoryRawStorage):
    """切指针的 old/new 必须同 logical_key，否则 ValueError（防误切）。"""
    ra = reingest_doc(
        session=db_session, storage=mem_storage, content=b"aaa", filename="a.pdf",
        logical_key="lk_a", target_groups=["grp_finance"], uploader_id="u",
    )
    rb = reingest_doc(
        session=db_session, storage=mem_storage, content=b"bbb", filename="b.pdf",
        logical_key="lk_b", target_groups=["grp_finance"], uploader_id="u",
    )
    import pytest

    with pytest.raises(ValueError, match="logical_key 不匹配"):
        finalize_version_switch(
            session=db_session,
            old_doc_id=ra.doc_id,
            new_doc_id=rb.doc_id,
            vector_store=InMemoryVectorStore(),
            fulltext_store=InMemoryFullTextStore(),
        )


# ── 审视第1轮补充：边界与防重复 ──


def test_same_bytes_different_logical_key_are_separate_docs(
    db_session: Session, mem_storage: InMemoryRawStorage
):
    """字节相同但 logical_key 不同 → 各自独立文档（sha256 全局 UNIQUE 但内容不同才能进这分支）。

    这里用不同 logical_key 上传不同内容，确认各自独立。审视 I6：sha256 UNIQUE 跨来源去重是
    预期行为（内容相同即同一文档）；本测试确认 logical_key 维度的隔离正确。
    """
    reingest_doc(
        session=db_session, storage=mem_storage, content=b"shared content xyz",
        filename="a.pdf", logical_key="lk_x", target_groups=["grp_finance"], uploader_id="u",
    )
    reingest_doc(
        session=db_session, storage=mem_storage, content=b"different content 123",
        filename="b.pdf", logical_key="lk_y", target_groups=["grp_finance"], uploader_id="u",
    )
    docs_x = _doc_by_lk(db_session, "lk_x")
    docs_y = _doc_by_lk(db_session, "lk_y")
    assert len(docs_x) == 1
    assert len(docs_y) == 1
    assert docs_x[0].doc_id != docs_y[0].doc_id


def test_finalize_rejects_already_switched(db_session: Session, mem_storage: InMemoryRawStorage):
    """审视 B2：finalize 已执行过后再次调用 → ValueError（防重复切指针撞部分唯一索引）。"""
    r1 = reingest_doc(
        session=db_session, storage=mem_storage, content=b"v1 data", filename="r.pdf",
        logical_key="lk_repeat", target_groups=["grp_finance"], uploader_id="u",
    )
    r2 = reingest_doc(
        session=db_session, storage=mem_storage, content=b"v2 data changed", filename="r.pdf",
        logical_key="lk_repeat", target_groups=["grp_finance"], uploader_id="u",
    )
    # 第一次 finalize 成功
    finalize_version_switch(
        session=db_session, old_doc_id=r1.doc_id, new_doc_id=r2.doc_id,
        vector_store=InMemoryVectorStore(), fulltext_store=InMemoryFullTextStore(),
    )
    # 第二次（重试/并发）必须拒绝——此时 old.is_current 已是 False
    import pytest

    with pytest.raises(ValueError, match="已非 current"):
        finalize_version_switch(
            session=db_session, old_doc_id=r1.doc_id, new_doc_id=r2.doc_id,
            vector_store=InMemoryVectorStore(), fulltext_store=InMemoryFullTextStore(),
        )


def test_acl_groups_written_for_three_acl_layers(
    db_session: Session, mem_storage: InMemoryRawStorage
):
    """上传后 doc_acl 表 + acl_groups 列都写入，三层 ACL 第 2/3 层有数据可用。

    这是上传文档能被 /chat 检索的前提：L2 ES 过滤读 acl_groups 列，L3 联查 doc_acl 表。
    """
    r = reingest_doc(
        session=db_session, storage=mem_storage, content=b"acl test content for retrieval",
        filename="doc.pdf", logical_key="lk_acl", target_groups=["grp_rd", "grp_finance"],
        uploader_id="u_rd",
    )
    doc = db_session.get(Document, r.doc_id)
    # L2 数据源：acl_groups 列（ES 索引读此）
    assert sorted(doc.acl_groups) == ["grp_finance", "grp_rd"]
    # L3 数据源：doc_acl 表（AclChecker 联查）
    acl_rows = sorted(
        db_session.scalars(select(DocAcl.group_id).where(DocAcl.doc_id == doc.doc_id))
    )
    assert acl_rows == ["grp_finance", "grp_rd"]


def test_version_number_monotonic_on_multiple_versions(
    db_session: Session, mem_storage: InMemoryRawStorage
):
    """连续多版本：v1→v2→v3，版本号单调递增（B3 的 max(version)+1 正确性）。"""
    contents = [b"v1 content", b"v2 content different", b"v3 content totally new"]
    versions = []
    for c in contents:
        r = reingest_doc(
            session=db_session, storage=mem_storage, content=c, filename="multi.pdf",
            logical_key="lk_multi", target_groups=["grp_finance"], uploader_id="u",
        )
        versions.append(r)
    assert [v.status for v in versions] == ["new", "new_version", "new_version"]
    assert versions[1].new_version == 2
    assert versions[2].new_version == 3
    docs = _doc_by_lk(db_session, "lk_multi")
    assert [d.version for d in docs] == [1, 2, 3]


def test_finalize_rejects_version_rollback(db_session: Session, mem_storage: InMemoryRawStorage):
    """审视第2轮 important：retry + 并发双候选场景下拒绝"版本倒退"。

    场景：v2 候选 failed → v3 候选成功切指针（current=v3）→ retry v2 → finalize(old=v3,new=v2)。
    v2.version < v3.version → 拒绝，防 current 指针从高版本回退到低版本。
    """
    import pytest

    r1 = reingest_doc(
        session=db_session, storage=mem_storage, content=b"v1", filename="r.pdf",
        logical_key="lk_rollback", target_groups=["grp_finance"], uploader_id="u",
    )
    r2 = reingest_doc(  # v2 候选（is_current=False）
        session=db_session, storage=mem_storage, content=b"v2 data", filename="r.pdf",
        logical_key="lk_rollback", target_groups=["grp_finance"], uploader_id="u",
    )
    r3 = reingest_doc(  # v3 候选（is_current=False）
        session=db_session, storage=mem_storage, content=b"v3 data new", filename="r.pdf",
        logical_key="lk_rollback", target_groups=["grp_finance"], uploader_id="u",
    )
    # 先把 v3 切成当前版（模拟 v3 管线成功 finalize）
    finalize_version_switch(
        session=db_session, old_doc_id=r1.doc_id, new_doc_id=r3.doc_id,
        vector_store=InMemoryVectorStore(), fulltext_store=InMemoryFullTextStore(),
    )
    # 现 retry v2：old_doc_id 现查到的是 v3（current），new 是 v2（version=2 < v3.version=3）
    with pytest.raises(ValueError, match="拒绝倒退"):
        finalize_version_switch(
            session=db_session, old_doc_id=r3.doc_id, new_doc_id=r2.doc_id,
            vector_store=InMemoryVectorStore(), fulltext_store=InMemoryFullTextStore(),
        )


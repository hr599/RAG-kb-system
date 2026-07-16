"""文档删除原语测试（软删除/恢复/硬删除）。

覆盖 ingest/delete_doc.py 三函数：
  - soft_delete_doc：翻 is_current=False + archived_at，不动向量/PG/MinIO
  - restore_doc：翻回 True + 清 archived_at
  - hard_delete_doc：PG行（级联清 chunks/doc_acl）+ Milvus/ES 向量 + MinIO 对象

SQLite 层验"机制正确"（PG + InMemory store）；真 MinIO 删除靠集成测试。
"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy import and_, or_
from sqlalchemy import select as sa_select
from sqlalchemy.orm import Session

from chunk.core import chunk_one
from index.core import index_one
from index.embedder import FakeEmbedder
from index.es_store import InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore
from ingest.delete_doc import hard_delete_doc, restore_doc, soft_delete_doc
from ingest.models import Chunk, DocAcl, Document
from ingest.storage import InMemoryRawStorage
from parse.storage import InMemoryParsedStorage

_MD = (
    "# 报告\n\n## 经营分析\n\n"
    + ("这是一段足够长的经营分析正文内容用于测试删除。" * 40)
    + "\n\n## 财务\n\n| 项 | 值 |\n| --- | --- |\n| 收入 | 100 |\n"
)


def _make_indexed_doc(session: Session, storage: InMemoryParsedStorage, owner="u_finance_mgr"):
    """造一个 chunked + indexed 的 doc（含 chunks/doc_acl），供删除测试。"""
    sha = f"del{uuid4().hex[:59]}"
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source="upload",
        status="parsed",
        acl_groups=["grp_finance"],
        classification=0,
        tenant_id="default",
        owner_id=owner,
    )
    session.add(doc)
    session.flush()
    storage.write_content_md(doc.doc_id, _MD)
    chunk_one(session=session, storage=storage, doc_id=doc.doc_id)
    session.commit()
    session.add(DocAcl(doc_id=doc.doc_id, group_id="grp_finance", perm=1))
    session.commit()
    return doc


# ── 软删除 ──


def test_soft_delete_sets_is_current_false_and_archived_at(db_session: Session, mem_storage):
    """软删除：is_current=False + archived_at 非空，PG行/chunks/doc_acl 都在。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    doc_id = doc.doc_id
    n_chunks_before = db_session.query(Chunk).filter(Chunk.doc_id == doc_id).count()

    ok = soft_delete_doc(session=db_session, doc_id=doc_id, actor="u_finance_mgr")
    assert ok is True

    db_session.refresh(doc)
    assert doc.is_current is False
    assert doc.archived_at is not None
    # PG 行 + chunks + doc_acl 全保留（软删除不删数据）
    assert db_session.get(Document, doc_id) is not None
    assert db_session.query(Chunk).filter(Chunk.doc_id == doc_id).count() == n_chunks_before
    assert db_session.query(DocAcl).filter(DocAcl.doc_id == doc_id).count() == 1


def test_soft_delete_idempotent_returns_false(db_session: Session):
    """软删除已是 is_current=False（候选版/已下架）→ 返回 False 不重复操作。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    assert soft_delete_doc(session=db_session, doc_id=doc.doc_id, actor="u") is True
    # 第二次（已是 False）
    assert soft_delete_doc(session=db_session, doc_id=doc.doc_id, actor="u") is False


def test_soft_delete_nonexistent_returns_false(db_session: Session):
    ok = soft_delete_doc(session=db_session, doc_id=uuid4(), actor="u")
    assert ok is False


# ── 恢复 ──


def test_restore_flips_back(db_session: Session):
    """恢复：is_current=True + archived_at=None，向量一直在无需重索引。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    soft_delete_doc(session=db_session, doc_id=doc.doc_id, actor="u")
    db_session.refresh(doc)
    assert doc.is_current is False

    ok = restore_doc(session=db_session, doc_id=doc.doc_id, actor="u")
    assert ok is True
    db_session.refresh(doc)
    assert doc.is_current is True
    assert doc.archived_at is None


def test_restore_already_current_returns_false(db_session: Session):
    """恢复已是 current 的文档 → False。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    assert restore_doc(session=db_session, doc_id=doc.doc_id, actor="u") is False


def test_soft_delete_then_restore_then_reachable(db_session: Session):
    """软删 → 恢复后文档仍可被检索（PG行/chunks 都在）。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    soft_delete_doc(session=db_session, doc_id=doc.doc_id, actor="u")
    # 模拟检索期 is_current 防线：软删后 _doc_groups 会返回 None
    from authz.core import AclChecker, User

    checker = AclChecker()
    u = User(user_id="u_finance_mgr", groups=["grp_finance"])
    # 软删后 is_current=False → check 返回 False
    assert checker.check(db_session, u, str(doc.doc_id)) is False
    restore_doc(session=db_session, doc_id=doc.doc_id, actor="u")
    # 恢复后 is_current=True → check 返回 True（组交集非空）
    assert checker.check(db_session, u, str(doc.doc_id)) is True


# ── 硬删除 ──


def test_hard_delete_removes_everything(db_session: Session):
    """硬删除：PG行 + chunks + doc_acl + 向量全清。"""
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    # 真正 index（建向量）
    vs = InMemoryVectorStore()
    fts = InMemoryFullTextStore()
    index_one(
        session=db_session, storage=storage, embedder=FakeEmbedder(dim=64),
        vector_store=vs, fulltext_store=fts, doc_id=doc.doc_id,
    )
    db_session.commit()
    doc_id = doc.doc_id
    assert db_session.query(Chunk).filter(Chunk.doc_id == doc_id).count() > 0

    raw = InMemoryRawStorage()
    ok = hard_delete_doc(
        session=db_session, doc_id=doc_id, raw_storage=raw,
        parsed_storage=storage, vector_store=vs, fulltext_store=fts, actor="admin",
    )
    assert ok is True
    # PG 行 + chunks + doc_acl 全删
    assert db_session.get(Document, doc_id) is None
    assert db_session.query(Chunk).filter(Chunk.doc_id == doc_id).count() == 0
    assert db_session.query(DocAcl).filter(DocAcl.doc_id == doc_id).count() == 0


def test_hard_delete_nonexistent_returns_false(db_session: Session):
    ok = hard_delete_doc(
        session=db_session, doc_id=uuid4(), raw_storage=InMemoryRawStorage(),
        parsed_storage=InMemoryParsedStorage(),
        vector_store=InMemoryVectorStore(), fulltext_store=InMemoryFullTextStore(),
        actor="u",
    )
    assert ok is False


def test_hard_delete_does_not_affect_other_docs(db_session: Session):
    """硬删一个文档不影响其它文档（sha256 UNIQUE 无共享）。"""
    storage = InMemoryParsedStorage()
    doc1 = _make_indexed_doc(db_session, storage, owner="u1")
    doc2 = _make_indexed_doc(db_session, storage, owner="u2")
    raw = InMemoryRawStorage()
    vs = InMemoryVectorStore()
    fts = InMemoryFullTextStore()
    index_one(session=db_session, storage=storage, embedder=FakeEmbedder(dim=64),
              vector_store=vs, fulltext_store=fts, doc_id=doc1.doc_id)
    index_one(session=db_session, storage=storage, embedder=FakeEmbedder(dim=64),
              vector_store=vs, fulltext_store=fts, doc_id=doc2.doc_id)
    db_session.commit()

    hard_delete_doc(
        session=db_session, doc_id=doc1.doc_id, raw_storage=raw,
        parsed_storage=storage, vector_store=vs, fulltext_store=fts, actor="admin",
    )
    # doc2 仍在
    assert db_session.get(Document, doc2.doc_id) is not None
    assert db_session.query(Chunk).filter(Chunk.doc_id == doc2.doc_id).count() > 0


# ── 审视 review 补充测试 ──


def test_restore_rejects_version_candidate(db_session: Session):
    """审视 B1：restore 拒绝非软删除的文档（候选版/已 finalize 旧版 archived_at=NULL）。

    防止把旧版翻回 current 导致同一 logical_key 双 current 撞部分唯一索引。
    """
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    # 手动模拟"已 finalize 的旧版"：is_current=False + archived_at=NULL
    doc.is_current = False
    doc.archived_at = None
    db_session.commit()

    ok = restore_doc(session=db_session, doc_id=doc.doc_id, actor="u")
    assert ok is False  # 拒绝（候选版/旧版，非软删除）
    db_session.refresh(doc)
    assert doc.is_current is False  # 未被翻回


def test_hard_delete_removes_raw_object(db_session: Session):
    """审视 I5：硬删除真删 raw 对象（InMemoryRawStorage.delete_raw_by_sha 覆盖）。"""
    from ingest.storage import raw_object_key

    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    raw = InMemoryRawStorage()
    # 手动写 raw 对象（模拟入库时的 put_raw）
    raw_key = raw_object_key(doc.source, doc.sha256, "md")
    raw.put_raw(raw_key, b"fake raw content")
    assert raw.exists(raw_key)

    vs = InMemoryVectorStore()
    fts = InMemoryFullTextStore()
    index_one(session=db_session, storage=storage, embedder=FakeEmbedder(dim=64),
              vector_store=vs, fulltext_store=fts, doc_id=doc.doc_id)
    db_session.commit()

    hard_delete_doc(
        session=db_session, doc_id=doc.doc_id, raw_storage=raw,
        parsed_storage=storage, vector_store=vs, fulltext_store=fts, actor="admin",
    )
    # raw 对象已删
    assert not raw.exists(raw_key)


def test_hard_delete_unreachable_via_acl_check(db_session: Session):
    """审视 I3：硬删后残留向量时，L3 check（PG doc 已删 → None）拦住检索。

    模拟 delete_by_doc 失败（向量残留）：用一个"假失败"的 vector_store——
    delete_by_doc 抛异常被 hard_delete 吞掉，向量实际残留。硬删 PG 后 check 返回 False。
    """
    storage = InMemoryParsedStorage()
    doc = _make_indexed_doc(db_session, storage)
    vs = InMemoryVectorStore()
    fts = InMemoryFullTextStore()
    index_one(session=db_session, storage=storage, embedder=FakeEmbedder(dim=64),
              vector_store=vs, fulltext_store=fts, doc_id=doc.doc_id)
    db_session.commit()
    doc_id = doc.doc_id

    class _FailingVectorStore:
        """delete_by_doc 总失败（模拟向量残留）。"""

        def delete_by_doc(self, doc_id):  # noqa: ARG002
            raise RuntimeError("模拟 Milvus 不可达")

    hard_delete_doc(
        session=db_session, doc_id=doc_id, raw_storage=InMemoryRawStorage(),
        parsed_storage=storage, vector_store=_FailingVectorStore(), fulltext_store=fts,
        actor="admin",
    )
    # PG 行已删（即使向量残留）
    assert db_session.get(Document, doc_id) is None
    # L3 check：PG doc is None → 返回 False（残留向量被拦）
    from authz.core import AclChecker, User

    checker = AclChecker()
    u = User(user_id="u_finance_mgr", groups=["grp_finance"])
    assert checker.check(db_session, u, str(doc_id)) is False


def test_list_documents_include_archived(db_session: Session):
    """审视 I4/B2：list_documents include_archived 列出 owner 的已下架文档。

    直接测 SQLAlchemy 查询逻辑（不经 HTTP，用 db_session 模拟）。
    """
    storage = InMemoryParsedStorage()
    doc_active = _make_indexed_doc(db_session, storage, owner="u_me")
    doc_archived = _make_indexed_doc(db_session, storage, owner="u_me")
    # 软删除第二个
    soft_delete_doc(session=db_session, doc_id=doc_archived.doc_id, actor="u_me")

    # 模拟 list_documents 的 include_archived 查询分支
    cur_conds = [Document.owner_id == "u_me"]
    branches = [
        and_(Document.is_current.is_(True), or_(*cur_conds)),
        and_(
            Document.is_current.is_(False),
            Document.owner_id == "u_me",
            Document.archived_at.is_not(None),
        ),
    ]
    rows = db_session.scalars(sa_select(Document).where(or_(*branches))).all()
    doc_ids = {r.doc_id for r in rows}
    # 活跃 + 已下架都在
    assert doc_active.doc_id in doc_ids
    assert doc_archived.doc_id in doc_ids

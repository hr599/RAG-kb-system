"""ingest.core 入库逻辑单测（不依赖外部服务）。

验证 DoD：SHA256 去重生效——重复投递不产生新行（v2 §2 DoD）。
"""

from __future__ import annotations

import hashlib

from sqlalchemy import func, select

from ingest.core import compute_sha256, ingest_one
from ingest.models import Document
from ingest.storage import raw_object_key


def test_compute_sha256() -> None:
    """sha256 计算正确且稳定。"""
    assert compute_sha256(b"hello") == hashlib.sha256(b"hello").hexdigest()
    assert len(compute_sha256(b"")) == 64


def test_ingest_one_new_document(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """新文档入库：写 MinIO + 插 manifest，deduped=False。"""
    content = b"%PDF-1.4 fake pdf content"
    result = ingest_one(
        session=db_session,
        storage=mem_storage,
        content=content,
        source="cninfo",
        ext="pdf",
        mime="application/pdf",
        source_uri="http://example.com/doc1.pdf",
    )
    db_session.commit()

    assert result.deduped is False
    assert result.status == "ingested"
    assert result.sha256 == compute_sha256(content)
    assert result.doc_id is not None

    # MinIO 原始层写入，路径符合约定
    expected_key = raw_object_key("cninfo", result.sha256, "pdf")
    assert mem_storage.exists(expected_key)

    # manifest 落库
    doc = db_session.scalar(select(Document).where(Document.sha256 == result.sha256))
    assert doc is not None
    assert doc.source == "cninfo"
    assert doc.status == "ingested"
    assert doc.size_bytes == len(content)
    assert doc.classification == 0
    assert doc.version == 1
    assert doc.logical_key == result.sha256  # 未传 logical_key → 兜底取 sha256（退化现状）
    assert doc.is_current is True  # 新文档即当前版
    assert doc.acl_version == 1


def test_ingest_one_dedup_hit(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """DoD 核心：相同内容二次投递去重，不产生新行、不重复写 MinIO。"""
    content = b"duplicate content body"

    first = ingest_one(
        session=db_session, storage=mem_storage, content=content, source="cninfo", ext="pdf"
    )
    db_session.commit()
    assert first.deduped is False

    # 二次投递（甚至换 source 也应去重——sha256 是全局唯一）
    second = ingest_one(
        session=db_session, storage=mem_storage, content=content, source="sec_edgar", ext="pdf"
    )
    db_session.commit()

    assert second.deduped is True
    assert second.doc_id == first.doc_id  # 同一 doc_id
    assert second.sha256 == first.sha256

    # manifest 行数仍为 1（去重生效）
    count = db_session.scalar(select(func.count()).select_from(Document))
    assert count == 1


def test_ingest_one_different_content_separate_rows(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """不同内容产生不同行。"""
    ingest_one(session=db_session, storage=mem_storage, content=b"aaa", source="cninfo", ext="pdf")
    ingest_one(session=db_session, storage=mem_storage, content=b"bbb", source="cninfo", ext="pdf")
    db_session.commit()

    count = db_session.scalar(select(func.count()).select_from(Document))
    assert count == 2


def test_ingest_one_minio_idempotent_on_retry(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """MinIO 写入幂等：对象已存在时 put_raw 跳过，不报错。"""
    content = b"retryable content"
    sha = compute_sha256(content)
    key = raw_object_key("cninfo", sha, "pdf")

    # 预置对象已存在
    mem_storage.put_raw(key, content)

    result = ingest_one(
        session=db_session, storage=mem_storage, content=content, source="cninfo", ext="pdf"
    )
    db_session.commit()

    # 仍正常入库（去重在 PG 层发生，与 MinIO 状态无关；此处验证不报错）
    assert result.deduped is False
    assert mem_storage.exists(key)


def test_ingest_one_preserves_metadata(db_session, mem_storage) -> None:  # type: ignore[no-untyped-def]
    """classification / acl_groups / parent_uri 等元数据正确落库。"""
    result = ingest_one(
        session=db_session,
        storage=mem_storage,
        content=b"with meta",
        source="enron",
        ext="eml",
        mime="message/rfc822",
        classification=2,
        acl_groups=["grp_hr"],
        parent_uri="mailbox/user/inbox/42",
    )
    db_session.commit()

    doc = db_session.get(Document, result.doc_id)
    assert doc is not None
    assert doc.classification == 2
    assert doc.acl_groups == ["grp_hr"]
    assert doc.parent_uri == "mailbox/user/inbox/42"
    assert doc.mime == "message/rfc822"

"""批处理切分单测（chunk.runner）。"""

from __future__ import annotations

from uuid import uuid4

from sqlalchemy.orm import Session

from chunk.runner import run_chunk_batch
from ingest.models import Document
from parse.storage import InMemoryParsedStorage

_MD = "## 节\n\n" + ("正文内容。" * 60)


def _make_parsed_doc(session, storage, md=_MD, source="cninfo", status="parsed"):
    sha = f"run{uuid4().hex[:61]}"
    doc = Document(sha256=sha, logical_key=sha, source=source, status=status)
    session.add(doc)
    session.flush()
    if md is not None:
        storage.write_content_md(doc.doc_id, md)
    return doc


def test_batch_counts(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    ids = [_make_parsed_doc(db_session, st).doc_id for _ in range(5)]
    db_session.commit()
    stats = run_chunk_batch(session=db_session, storage=st, doc_ids=ids)
    assert stats.total == 5
    assert stats.chunked == 5
    assert stats.failed == 0
    assert stats.total_chunks > 0


def test_batch_skips_non_parsed(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    parsed = _make_parsed_doc(db_session, st)
    ingested = _make_parsed_doc(db_session, st, status="ingested")
    db_session.commit()
    stats = run_chunk_batch(
        session=db_session, storage=st, doc_ids=[parsed.doc_id, ingested.doc_id]
    )
    assert stats.chunked == 1
    assert stats.skipped == 1


def test_batch_missing_content_skips_not_fails(db_session: Session) -> None:
    """content.md 缺失 → skip（empty），不计 failed。"""
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, md=None)  # 不写 content
    db_session.commit()
    stats = run_chunk_batch(session=db_session, storage=st, doc_ids=[doc.doc_id])
    assert stats.chunked == 0
    assert stats.skipped == 1
    assert stats.failed == 0

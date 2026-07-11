"""chunk_one 核心单测（chunk.core），sqlite + InMemoryParsedStorage，不依赖外部服务。"""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from chunk.core import chunk_one, get_parsed_doc_ids, make_chunk_text_provider
from ingest.models import Chunk, Document
from parse.storage import InMemoryParsedStorage

_MD = (
    "# 报告\n\n## 第一节\n\n"
    + ("这是正文内容。" * 80)
    + "\n\n## 第二节\n\n| 项 | 值 |\n| --- | --- |\n| a | 1 |\n"
)


def _make_parsed_doc(session: Session, storage: InMemoryParsedStorage, md: str, source="cninfo"):
    sha = f"chunk{uuid4().hex[:59]}"
    doc = Document(sha256=sha, logical_key=sha, source=source, status="parsed")
    session.add(doc)
    session.flush()
    storage.write_content_md(doc.doc_id, md)
    return doc


def test_chunk_one_parsed_to_chunked(db_session: Session) -> None:
    """parsed 文档切分后 status→chunked，chunks 行 + chunks.jsonl 落地。"""
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    r = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()

    assert r.chunked
    assert r.n_chunks > 0
    assert db_session.get(Document, doc.doc_id).status == "chunked"
    rows = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)))
    assert len(rows) == r.n_chunks
    # chunks.jsonl 写入且条数一致
    assert len(st.read_chunks(doc.doc_id)) == r.n_chunks


def test_md_uri_format_and_parent_linkage(db_session: Session) -> None:
    """md_uri = parsed/{doc_id}/chunks.jsonl#<seq>；child.parent_chunk_id 指向真实 parent 行。"""
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()

    rows = {c.seq: c for c in db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id))}
    for c in rows.values():
        assert c.md_uri == f"parsed/{doc.doc_id}/chunks.jsonl#{c.seq}"
        if c.parent_chunk_id is not None:
            # parent 必须是本文档的另一个 chunk
            parents = [x for x in rows.values() if x.chunk_id == c.parent_chunk_id]
            assert len(parents) == 1
            assert parents[0].seq < c.seq


def test_table_chunk_type_present(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    r = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    assert r.n_tables >= 1
    types = {
        c.chunk_type for c in db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id))
    }
    assert "table" in types


def test_idempotent_skip_when_already_chunked(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    r2 = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    assert r2.skipped and r2.reason == "already"


def test_rechunk_deletes_old_rows(db_session: Session) -> None:
    """重切（状态复位后）先删旧 chunks 再重建，无残留累积。"""
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    n1 = len(list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id))))

    # 复位状态触发重切
    doc.status = "parsed"
    db_session.commit()
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    n2 = len(list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id))))
    assert n2 == n1  # 未累积翻倍


def test_skip_when_not_parsed(db_session: Session) -> None:
    """ingested / failed 文档不切分。"""
    st = InMemoryParsedStorage()
    sha = f"ing{uuid4().hex[:60]}"
    doc = Document(sha256=sha, logical_key=sha, source="cninfo", status="ingested")
    db_session.add(doc)
    db_session.commit()
    r = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    assert r.skipped and r.reason == "not_parsed"


def test_empty_content_does_not_crash(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, "   \n\n  ")
    r = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    assert r.skipped and r.reason == "empty"
    # 状态不推进
    assert db_session.get(Document, doc.doc_id).status == "parsed"


def test_missing_doc(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    r = chunk_one(session=db_session, storage=st, doc_id=uuid4())
    assert r.skipped and r.reason == "missing"


def test_get_parsed_doc_ids_filters(db_session: Session) -> None:
    st = InMemoryParsedStorage()
    d1 = _make_parsed_doc(db_session, st, _MD, source="cninfo")
    d2 = _make_parsed_doc(db_session, st, _MD, source="github")
    db_session.commit()
    all_ids = get_parsed_doc_ids(db_session)
    assert d1.doc_id in all_ids and d2.doc_id in all_ids
    cninfo_ids = get_parsed_doc_ids(db_session, source="cninfo")
    assert d1.doc_id in cninfo_ids and d2.doc_id not in cninfo_ids


def test_text_provider_reads_jsonl(db_session: Session) -> None:
    """dedup 用的 text_provider 从 chunks.jsonl 正确取回 chunk 文本。"""
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    prov = make_chunk_text_provider(db_session, st)
    rows = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)))
    for c in rows:
        assert prov(c.chunk_id)  # 非空
    assert prov(uuid4()) == ""  # 未知 chunk_id 返回空


def test_dedup_runs_on_real_chunks(db_session: Session) -> None:
    """兑现 R1：两份相同文档切分后，跨文档 dedup 标记重复 chunk（真实 provider 路径）。"""
    from clean.dedup import dedup_chunks

    st = InMemoryParsedStorage()
    d1 = _make_parsed_doc(db_session, st, _MD)
    d2 = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=d1.doc_id)
    chunk_one(session=db_session, storage=st, doc_id=d2.doc_id)
    db_session.commit()

    prov = make_chunk_text_provider(db_session, st)
    r = dedup_chunks(session=db_session, text_provider=prov)
    db_session.commit()
    assert r.total_chunks > 0
    assert r.duplicates_marked > 0  # 相同内容跨文档被标重复
    marked = list(db_session.scalars(select(Chunk).where(Chunk.is_duplicate == True)))  # noqa: E712
    assert len(marked) == r.duplicates_marked


def test_is_parent_marked_for_referenced_parents(db_session: Session) -> None:
    """H2：被 child 指向的 section parent 标 is_parent=True；child/leaf 为 False。

    索引口径 indexable = NOT is_parent AND ...，故此标记须与 parent_chunk_id 自洽。
    """
    st = InMemoryParsedStorage()
    doc = _make_parsed_doc(db_session, st, _MD)
    chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()

    rows = list(db_session.scalars(select(Chunk).where(Chunk.doc_id == doc.doc_id)))
    referenced = {c.parent_chunk_id for c in rows if c.parent_chunk_id is not None}
    assert referenced, "样例应至少有一个大 section 产生 parent"
    for c in rows:
        # is_parent 当且仅当被某 child 指向
        assert c.is_parent == (c.chunk_id in referenced)
    # child 一定不是 parent
    for c in rows:
        if c.parent_chunk_id is not None:
            assert not c.is_parent


@pytest.mark.parametrize("source,ext", [("github", "py"), ("github", "txt")])
def test_code_and_text_sources(db_session: Session, source: str, ext: str) -> None:
    """代码/纯文本来源均能切分并落库。"""
    st = InMemoryParsedStorage()
    content = (
        "def f():\n    return 1\n\ndef g():\n    return 2\n" if ext == "py" else "普通文本。" * 50
    )
    doc = _make_parsed_doc(db_session, st, content, source=source)
    r = chunk_one(session=db_session, storage=st, doc_id=doc.doc_id)
    db_session.commit()
    assert r.chunked and r.n_chunks > 0

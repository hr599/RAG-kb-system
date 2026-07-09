"""清洗管线单测（pipeline.py）。

验证：编排顺序、丢弃件入 cleaning_discards、幂等性、标志位记录。
用 InMemoryParsedStorage + sqlite 内存库。
"""

from __future__ import annotations

from uuid import uuid4

from clean.pipeline import InMemoryParsedStorage, clean_document, is_cleaned
from clean.rules import FLAG_GARBLED, FLAG_HEADER_FOOTER
from ingest.models import CleaningDiscard, Document


def _make_doc(session, source: str = "cninfo") -> Document:  # type: ignore[no-untyped-def]
    sha = f"abc{uuid4().hex[:60]}"
    doc = Document(
        sha256=sha, logical_key=sha, source=source, status="parsed", cleaning_flags=0
    )
    session.add(doc)
    session.flush()
    return doc


def test_clean_document_normal(db_session) -> None:  # type: ignore[no-untyped-def]
    """正常文档清洗：页眉被去、标志位置位、content.md 覆盖。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    header = "XX科技股份有限公司2024年年度报告"
    body = "本季度公司实现营业收入人民币壹佰贰拾亿元，较上年同期增长百分之十五。" * 3
    storage.set(
        doc.doc_id,
        f"# 年报\n{header}\n{body}\n{header}\n{body}\n{header}",
    )

    result = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()

    assert result.cleaned
    assert not result.discarded
    # 页眉去重生效（标志位含 HEADER_FOOTER）
    assert result.cleaning_flags & FLAG_HEADER_FOOTER
    # content.md 已覆盖（页眉只剩1次）
    cleaned_md = storage.read_content_md(doc.doc_id)
    assert cleaned_md.count(header) == 1
    # documents.cleaning_flags 已置位
    db_session.refresh(doc)
    assert doc.cleaning_flags != 0


def test_clean_document_discard_too_short(db_session) -> None:  # type: ignore[no-untyped-def]
    """过短文档被丢弃，入 cleaning_discards。"""
    doc = _make_doc(db_session, source="github")
    storage = InMemoryParsedStorage()
    storage.set(doc.doc_id, "# 标题\n| 表 |")  # 仅标题+表格标记，正文极短

    result = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()

    assert result.discarded
    assert result.discard_reason == "too_short"
    # cleaning_discards 有记录
    discard = db_session.get(CleaningDiscard, doc.doc_id)
    assert discard is not None
    assert discard.discard_reason == "too_short"


def test_clean_document_empty_content(db_session) -> None:  # type: ignore[no-untyped-def]
    """content.md 为空/不存在 → 丢弃，reason=empty。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    # 不 set content（空）

    result = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()

    assert result.discarded
    assert result.discard_reason == "empty"
    discard = db_session.get(CleaningDiscard, doc.doc_id)
    assert discard is not None


def test_clean_document_idempotent(db_session) -> None:  # type: ignore[no-untyped-def]
    """已清洗的文档重跑直接跳过（幂等）。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    storage.set(doc.doc_id, f"# 标题\n{'正文内容' * 30}\n\u200b乱码")

    # 第一次清洗
    r1 = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()
    assert r1.cleaned
    first_md = storage.read_content_md(doc.doc_id)

    # 第二次：应跳过（cleaning_flags 非 0）
    r2 = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    assert not r2.cleaned  # 跳过
    assert r2.cleaning_flags == r1.cleaning_flags  # 标志位不变
    second_md = storage.read_content_md(doc.doc_id)
    assert first_md == second_md  # 内容不再变


def test_clean_document_preserves_headings(db_session) -> None:  # type: ignore[no-untyped-def]
    """清洗后 H1-H3 标题结构完整（chunking 规则1依赖）。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    # 真实样本：标题不重复，正文各不相同且足够长
    sections = []
    for i in range(5):
        sections.append(
            f"# 第{i + 1}章\n## {i + 1}.1 节\n这是第{i + 1}章的正文内容，包含较详细的描述文字用于确保不会被判定为过短文档。"
        )
    storage.set(doc.doc_id, "\n\n".join(sections))

    result = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()

    cleaned = storage.read_content_md(doc.doc_id)
    assert "# 第1章" in cleaned
    assert "## 1.1 节" in cleaned
    assert not result.discarded


def test_clean_document_nonexistent_doc(db_session) -> None:  # type: ignore[no-untyped-def]
    """不存在的 doc_id 返回空结果，不报错。"""
    storage = InMemoryParsedStorage()
    result = clean_document(session=db_session, storage=storage, doc_id=uuid4())
    assert not result.cleaned
    assert not result.discarded


def test_is_cleaned_query(db_session) -> None:  # type: ignore[no-untyped-def]
    """is_cleaned 正确判断已清洗/已丢弃/未处理。"""
    # 未处理
    doc1 = _make_doc(db_session)
    assert not is_cleaned(db_session, doc1.doc_id)

    # 已清洗（cleaning_flags 非0）
    doc2 = _make_doc(db_session)
    doc2.cleaning_flags = FLAG_GARBLED
    db_session.flush()
    assert is_cleaned(db_session, doc2.doc_id)

    # 已丢弃（在 cleaning_discards）
    doc3 = _make_doc(db_session)
    db_session.add(CleaningDiscard(doc_id=doc3.doc_id, discard_reason="empty"))
    db_session.flush()
    assert is_cleaned(db_session, doc3.doc_id)


def test_clean_flags_accumulate(db_session) -> None:  # type: ignore[no-untyped-def]
    """多条规则触发的标志位累加（位或）。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    header = "XX股份有限公司二零二四年年度财务报告分析"
    storage.set(
        doc.doc_id,
        f"# 年报\n{header}\n正文A\u200b\n{header}\n正文B\u2000\n{header}",  # 含页眉 + 零宽字符
    )

    result = clean_document(session=db_session, storage=storage, doc_id=doc.doc_id)
    db_session.commit()

    # 应同时有去页眉(1)和去乱码(2)标志
    assert result.cleaning_flags & FLAG_HEADER_FOOTER
    assert result.cleaning_flags & FLAG_GARBLED

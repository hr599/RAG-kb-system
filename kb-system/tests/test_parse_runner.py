"""批处理解析编排单测(runner.py)。

验证:批处理逐文档解析、统计、失败率 >3% 暂停逻辑。
用 mock parser 控制 成功/失败,不依赖外部服务。
"""

from __future__ import annotations

from uuid import uuid4

from parse.parsers import ParsedOutput, ParseError
from parse.router import ParseRoute
from parse.runner import run_parse_batch
from parse.storage import InMemoryParsedStorage


class _FlakyParser:
    """按 index 列表控制成功/失败的解析器。"""

    route = ParseRoute.VLM

    def __init__(self, fail_indices: set[int]):
        self.fail_indices = fail_indices
        self._i = 0

    def parse(self, doc_id, raw_bytes, ext):  # type: ignore[no-untyped-def]
        i = self._i
        self._i += 1
        if i in self.fail_indices:
            raise ParseError("corrupted", f"模拟第 {i} 个失败")
        return ParsedOutput(content_md=f"# 文档 {i}")


def _make_docs(session, n, ext_hint="pdf"):  # type: ignore[no-untyped-def]
    from ingest.models import Document

    docs = []
    for _ in range(n):
        sha = f"abc{uuid4().hex[:60]}"
        mime = {"pdf": "application/pdf"}.get(ext_hint)
        doc = Document(sha256=sha, logical_key=sha, source="cninfo", mime=mime, status="ingested")
        session.add(doc)
        docs.append(doc)
    session.flush()
    return docs


def test_run_parse_batch_all_success(db_session) -> None:  # type: ignore[no-untyped-def]
    """全部成功:parsed=N, failed=0, paused=False。"""
    docs = _make_docs(db_session, 5)
    storage = InMemoryParsedStorage()
    for d in docs:
        storage.set_raw(d.doc_id, b"%PDF-1.4 raw")

    stats = run_parse_batch(
        session=db_session,
        storage=storage,
        doc_ids=[d.doc_id for d in docs],
        parser_map={ParseRoute.VLM: _FlakyParser(fail_indices=set())},
    )

    assert stats.total == 5
    assert stats.parsed == 5
    assert stats.failed == 0
    assert stats.failure_rate == 0.0
    assert stats.paused is False


def test_run_parse_batch_records_failures(db_session) -> None:  # type: ignore[no-untyped-def]
    """部分失败:failed 计数 + error_classes 汇总。"""
    docs = _make_docs(db_session, 5)
    storage = InMemoryParsedStorage()
    for d in docs:
        storage.set_raw(d.doc_id, b"%PDF-1.4 raw")

    stats = run_parse_batch(
        session=db_session,
        storage=storage,
        doc_ids=[d.doc_id for d in docs],
        parser_map={ParseRoute.VLM: _FlakyParser(fail_indices={1, 3})},  # 第2、4个失败
    )

    assert stats.parsed == 3
    assert stats.failed == 2
    assert stats.error_classes == {"corrupted": 2}
    assert stats.failure_rate == 0.4


def test_run_parse_batch_paused_on_high_failure_rate(db_session) -> None:  # type: ignore[no-untyped-def]
    """失败率 >3% 且已处理≥10 个时暂停(设计文档 §4.5 硬约束)。"""
    docs = _make_docs(db_session, 20)
    storage = InMemoryParsedStorage()
    for d in docs:
        storage.set_raw(d.doc_id, b"%PDF-1.4 raw")

    # 让前 5 个成功,第 6 个开始全部失败(超过 10 个后失败率会 >3%)
    stats = run_parse_batch(
        session=db_session,
        storage=storage,
        doc_ids=[d.doc_id for d in docs],
        parser_map={ParseRoute.VLM: _FlakyParser(fail_indices=set(range(5, 30)))},
        max_failure_rate=0.03,
    )

    assert stats.paused is True
    assert stats.failed > 0
    assert stats.failure_rate > 0.03
    # 应该在某个点暂停了,没跑完全部 20 个
    assert stats.parsed + stats.failed + stats.skipped < 20


def test_run_parse_batch_skips_already_parsed(db_session) -> None:  # type: ignore[no-untyped-def]
    """已 parsed 的文档跳过,不计入失败率分母。"""
    docs = _make_docs(db_session, 3)
    docs[0].status = "parsed"  # 已解析
    db_session.flush()
    storage = InMemoryParsedStorage()
    for d in docs[1:]:
        storage.set_raw(d.doc_id, b"%PDF-1.4 raw")

    stats = run_parse_batch(
        session=db_session,
        storage=storage,
        doc_ids=[d.doc_id for d in docs],
        parser_map={ParseRoute.VLM: _FlakyParser(fail_indices=set())},
    )

    assert stats.skipped == 1
    assert stats.parsed == 2

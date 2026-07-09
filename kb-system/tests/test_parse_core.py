"""parse_one 核心逻辑单测(core.py)。

验证 DoD:
    - 成功:status ingested→parsed,写 content.md + blocks.json
    - 失败:status→failed + 插 ParseFailure(错误分类)
    - 幂等:已 parsed 跳过
    - 路由分发:按 ext 正确选解析器
不依赖外部服务(用 InMemoryParsedStorage + mock Parser)。
"""

from __future__ import annotations

from uuid import uuid4

from ingest.models import Document, ParseFailure
from parse.core import get_ingested_doc_ids, parse_one
from parse.parsers import ParsedOutput, ParseError
from parse.router import ParseRoute
from parse.storage import InMemoryParsedStorage

# ── 测试用 Parser(成功/失败可控)──────────────────────────────────


class _SuccessParser:
    """总是成功的解析器,产出固定 content。"""

    route = ParseRoute.VLM

    def __init__(self, content: str = "# 标题\n解析正文"):
        self.content = content
        self.calls = 0

    def parse(self, doc_id, raw_bytes, ext):  # type: ignore[no-untyped-def]
        self.calls += 1
        return ParsedOutput(
            content_md=self.content,
            blocks={"blocks": [{"type": "text", "page": 1}]},
            assets={"img1.png": b"\x89PNG"},
        )


class _FailParser:
    """总是失败的解析器,抛指定 error_class。"""

    route = ParseRoute.VLM

    def __init__(self, error_class: str = "corrupted"):
        self.error_class = error_class

    def parse(self, doc_id, raw_bytes, ext):  # type: ignore[no-untyped-def]
        raise ParseError(self.error_class, f"模拟 {self.error_class} 失败")


# ── 造数据辅助 ────────────────────────────────────────────────────


def _make_doc(session, source="cninfo", ext_hint="pdf") -> Document:  # type: ignore[no-untyped-def]
    sha = f"abc{uuid4().hex[:60]}"
    mime = {
        "pdf": "application/pdf",
        "docx": "application/vnd.openxmlformats",
        "eml": "message/rfc822",
    }.get(ext_hint)
    doc = Document(
        sha256=sha,
        logical_key=sha,
        source=source,
        mime=mime,
        uri=f"http://example.com/{sha}.{ext_hint}",
        status="ingested",
    )
    session.add(doc)
    session.flush()
    return doc


# ── 成功路径 ──────────────────────────────────────────────────────


def test_parse_one_success(db_session) -> None:  # type: ignore[no-untyped-def]
    """成功:status ingested→parsed,写 content.md + blocks.json + assets。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"%PDF-1.4 raw content")
    parser = _SuccessParser("# 测试标题\n正文内容")

    result = parse_one(
        session=db_session,
        storage=storage,
        doc_id=doc.doc_id,
        parser_map={ParseRoute.VLM: parser},
    )
    db_session.commit()

    assert result.parsed is True
    assert result.failed is False
    assert result.route is not None
    assert doc.status == "parsed"

    # 解析产出写入存储
    assert storage.read_content_md(doc.doc_id) == "# 测试标题\n正文内容"
    assert storage.read_blocks(doc.doc_id) == {"blocks": [{"type": "text", "page": 1}]}
    assert storage.read_asset(doc.doc_id, "img1.png") == b"\x89PNG"

    # 无失败记录
    assert db_session.get(ParseFailure, doc.doc_id) is None


def test_parse_one_route_dispatch_to_correct_parser(db_session) -> None:  # type: ignore[no-untyped-def]
    """路由正确分发:docx 文档应选 native 解析器,而非 vlm。"""
    doc = _make_doc(db_session, ext_hint="docx")
    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"fake docx bytes")

    vlm_parser = _SuccessParser("vlm content")
    native_parser = _SuccessParser("native content")
    parser_map = {ParseRoute.VLM: vlm_parser, ParseRoute.NATIVE: native_parser}

    result = parse_one(
        session=db_session, storage=storage, doc_id=doc.doc_id, parser_map=parser_map
    )
    db_session.commit()

    assert result.parsed is True
    assert result.route == ParseRoute.NATIVE
    assert vlm_parser.calls == 0  # vlm 没被调
    assert native_parser.calls == 1  # native 被调


# ── 失败路径 ──────────────────────────────────────────────────────


def test_parse_one_failure_records_parse_failure(db_session) -> None:  # type: ignore[no-untyped-def]
    """失败:status→failed + 插 ParseFailure(带 error_class 分类)。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"%PDF-1.4 raw")
    parser = _FailParser(error_class="corrupted")

    result = parse_one(
        session=db_session, storage=storage, doc_id=doc.doc_id, parser_map={ParseRoute.VLM: parser}
    )
    db_session.commit()

    assert result.failed is True
    assert result.parsed is False
    assert result.error_class == "corrupted"
    assert doc.status == "failed"

    # ParseFailure 记录写入
    failure = db_session.get(ParseFailure, doc.doc_id)
    assert failure is not None
    assert failure.error_class == "corrupted"
    assert "模拟 corrupted 失败" in (failure.error_msg or "")


def test_parse_one_missing_parser_fails_gracefully(db_session) -> None:  # type: ignore[no-untyped-def]
    """路由对应解析器缺失 → 失败(unknown),非崩溃。本轮 fast/native 等未实现走此分支。"""
    doc = _make_doc(db_session, ext_hint="md")  # md → direct,但 parser_map 为空
    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"# markdown")

    result = parse_one(session=db_session, storage=storage, doc_id=doc.doc_id, parser_map={})
    db_session.commit()

    assert result.failed is True
    assert result.error_class == "unknown"
    assert doc.status == "failed"

    failure = db_session.get(ParseFailure, doc.doc_id)
    assert failure is not None
    assert "暂未实现" in (failure.error_msg or "")


def test_parse_one_raw_missing_fails(db_session) -> None:  # type: ignore[no-untyped-def]
    """原始对象缺失 → 失败(corrupted)。"""
    doc = _make_doc(db_session)
    storage = InMemoryParsedStorage()
    # 故意不 set_raw

    result = parse_one(
        session=db_session,
        storage=storage,
        doc_id=doc.doc_id,
        parser_map={ParseRoute.VLM: _SuccessParser()},
    )
    db_session.commit()

    assert result.failed is True
    assert result.error_class == "corrupted"
    assert doc.status == "failed"


# ── 幂等 ──────────────────────────────────────────────────────────


def test_parse_one_skips_already_parsed(db_session) -> None:  # type: ignore[no-untyped-def]
    """幂等:已 parsed 的文档跳过,不重复解析。"""
    doc = _make_doc(db_session)
    doc.status = "parsed"
    db_session.flush()

    storage = InMemoryParsedStorage()
    parser = _SuccessParser()

    result = parse_one(
        session=db_session, storage=storage, doc_id=doc.doc_id, parser_map={ParseRoute.VLM: parser}
    )

    assert result.skipped is True
    assert result.parsed is False
    assert parser.calls == 0  # 没调解析器


def test_parse_one_skips_chunked(db_session) -> None:  # type: ignore[no-untyped-def]
    """chunked/indexed 也跳过。"""
    doc = _make_doc(db_session)
    doc.status = "chunked"
    db_session.flush()

    result = parse_one(
        session=db_session,
        storage=InMemoryParsedStorage(),
        doc_id=doc.doc_id,
        parser_map={ParseRoute.VLM: _SuccessParser()},
    )
    assert result.skipped is True


def test_parse_one_retries_failed_status(db_session) -> None:  # type: ignore[no-untyped-def]
    """failed 状态允许重试(不跳过),成功后翻 parsed。"""
    doc = _make_doc(db_session)
    doc.status = "failed"
    db_session.flush()

    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"%PDF-1.4 raw")
    parser = _SuccessParser("# 重试成功")

    result = parse_one(
        session=db_session, storage=storage, doc_id=doc.doc_id, parser_map={ParseRoute.VLM: parser}
    )
    db_session.commit()

    assert result.parsed is True
    assert doc.status == "parsed"
    assert parser.calls == 1  # 重试时调了


def test_parse_one_failure_retry_increments_count(db_session) -> None:  # type: ignore[no-untyped-def]
    """failed 重试又失败 → retry_count 递增(ParseFailure upsert)。"""
    doc = _make_doc(db_session)
    doc.status = "failed"
    db_session.flush()
    # 预置一条失败记录
    db_session.add(ParseFailure(doc_id=doc.doc_id, error_class="corrupted", error_msg="第一次失败"))
    db_session.flush()

    storage = InMemoryParsedStorage()
    storage.set_raw(doc.doc_id, b"%PDF-1.4 raw")

    result = parse_one(
        session=db_session,
        storage=storage,
        doc_id=doc.doc_id,
        parser_map={ParseRoute.VLM: _FailParser("timeout")},
    )
    db_session.commit()

    assert result.failed is True
    failure = db_session.get(ParseFailure, doc.doc_id)
    assert failure is not None
    assert failure.retry_count == 1  # 第二次失败,retry_count 递增
    assert failure.error_class == "timeout"  # 更新为最新错误


# ── 辅助函数 ──────────────────────────────────────────────────────


def test_get_ingested_doc_ids(db_session) -> None:  # type: ignore[no-untyped-def]
    """查询待解析文档。"""
    d1 = _make_doc(db_session, source="cninfo")
    d2 = _make_doc(db_session, source="arxiv")
    d3 = _make_doc(db_session, source="cninfo")
    d3.status = "parsed"  # 已解析,不应出现
    db_session.flush()

    all_ids = get_ingested_doc_ids(db_session)
    assert set(all_ids) == {d1.doc_id, d2.doc_id}

    cninfo_ids = get_ingested_doc_ids(db_session, source="cninfo")
    assert cninfo_ids == [d1.doc_id]

    limited = get_ingested_doc_ids(db_session, limit=1)
    assert len(limited) == 1


def test_parse_one_nonexistent_doc_skips(db_session) -> None:  # type: ignore[no-untyped-def]
    """不存在的 doc_id → skipped。"""
    result = parse_one(
        session=db_session,
        storage=InMemoryParsedStorage(),
        doc_id=uuid4(),
        parser_map={ParseRoute.VLM: _SuccessParser()},
    )
    assert result.skipped is True

"""解析层存储单测(storage.py,内存实现)。

验证:parsed_object_key 路径约定、InMemoryParsedStorage 读写、
协议兼容性(满足 clean 的最小协议约束)。不依赖外部服务。
"""

from __future__ import annotations

from uuid import uuid4

from parse.storage import InMemoryParsedStorage, ParsedStorage, parsed_object_key

# ── parsed_object_key 路径约定 ────────────────────────────────────


def test_parsed_object_key_content_md() -> None:
    """content.md 路径:parsed/{doc_id}/content.md。"""
    doc_id = uuid4()
    assert parsed_object_key(doc_id, "content.md") == f"parsed/{doc_id}/content.md"


def test_parsed_object_key_blocks_json() -> None:
    """blocks.json 路径:parsed/{doc_id}/blocks.json。"""
    doc_id = uuid4()
    assert parsed_object_key(doc_id, "blocks.json") == f"parsed/{doc_id}/blocks.json"


def test_parsed_object_key_asset() -> None:
    """assets 路径:parsed/{doc_id}/assets/{name}。"""
    doc_id = uuid4()
    assert parsed_object_key(doc_id, "assets/table1.png") == f"parsed/{doc_id}/assets/table1.png"


# ── InMemoryParsedStorage 读写 ────────────────────────────────────


def test_inmem_content_md_roundtrip() -> None:
    """content.md 写后读一致。"""
    storage = InMemoryParsedStorage()
    doc_id = uuid4()
    storage.write_content_md(doc_id, "# 标题\n正文内容")
    assert storage.read_content_md(doc_id) == "# 标题\n正文内容"


def test_inmem_content_md_empty_if_not_exist() -> None:
    """未写的 doc 读 content.md 返回空串。"""
    storage = InMemoryParsedStorage()
    assert storage.read_content_md(uuid4()) == ""


def test_inmem_content_md_overwrite() -> None:
    """content.md 覆盖写(清洗环节需要)。"""
    storage = InMemoryParsedStorage()
    doc_id = uuid4()
    storage.write_content_md(doc_id, "旧内容")
    storage.write_content_md(doc_id, "新内容")
    assert storage.read_content_md(doc_id) == "新内容"


def test_inmem_blocks_roundtrip() -> None:
    """blocks.json 写后读一致。"""
    storage = InMemoryParsedStorage()
    doc_id = uuid4()
    blocks = {"blocks": [{"type": "text", "page": 1, "bbox": [0, 0, 100, 50]}]}
    storage.write_blocks(doc_id, blocks)
    assert storage.read_blocks(doc_id) == blocks


def test_inmem_blocks_empty_if_not_exist() -> None:
    """未写的 doc 读 blocks 返回空 dict。"""
    storage = InMemoryParsedStorage()
    assert storage.read_blocks(uuid4()) == {}


def test_inmem_asset_write_read() -> None:
    """assets 写后读一致。"""
    storage = InMemoryParsedStorage()
    doc_id = uuid4()
    storage.write_asset(doc_id, "table1.png", b"\x89PNG fake")
    assert storage.read_asset(doc_id, "table1.png") == b"\x89PNG fake"


def test_inmem_raw_set_read() -> None:
    """raw 层造数据(测试用)。"""
    storage = InMemoryParsedStorage()
    doc_id = uuid4()
    storage.set_raw(doc_id, b"%PDF-1.4 raw content")
    assert storage.read_raw(doc_id) == b"%PDF-1.4 raw content"


def test_inmem_raw_none_if_not_exist() -> None:
    """未设的 raw 返回 None。"""
    storage = InMemoryParsedStorage()
    assert storage.read_raw(uuid4()) is None


# ── 协议兼容性 ────────────────────────────────────────────────────


def test_inmem_satisfies_parsed_storage_protocol() -> None:
    """InMemoryParsedStorage 满足 ParsedStorage 协议(runtime_checkable)。"""
    storage = InMemoryParsedStorage()
    assert isinstance(storage, ParsedStorage)

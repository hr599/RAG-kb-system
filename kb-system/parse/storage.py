"""解析层存储封装(设计文档 §3.2,v2 §2.2)。

目录约定:
    parsed/{doc_id}/content.md       解析结构层(M2 产出)
    parsed/{doc_id}/blocks.json      版面块级 JSON(bbox/type/页码,引用溯源用)
    parsed/{doc_id}/assets/{name}    提取的图片/表格截图

对外暴露 ParsedStorage 协议:它是 clean/pipeline.py 那个最小协议
(只有 read/write_content_md)的超集——clean 只依赖 content_md 两个方法,
parse 的 MinioParsedStorage 同时满足两者,故 clean 无需改动。

read_raw() 从 raw 桶取原始字节(解析的输入),跨 raw/parsed 两桶。
"""

from __future__ import annotations

import json
from typing import Protocol, runtime_checkable
from uuid import UUID

from ingest.config import Settings


def parsed_object_key(doc_id: UUID, filename: str) -> str:
    """拼装解析层对象键:parsed/{doc_id}/{filename}。

    filename 例:"content.md" / "blocks.json" / "assets/table1.png"。
    以 doc_id 为根(非 sha256),同逻辑文档的不同版本各自独立。
    """
    return f"parsed/{doc_id}/{filename}"


@runtime_checkable
class ParsedStorage(Protocol):
    """解析层存储协议(读写 parsed/{doc_id}/,并从 raw 桶读原始字节)。

    是 clean/pipeline.ParsedStorage 的超集:clean 只用 read/write_content_md。
    任何实现本协议的对象(含 MinioParsedStorage / InMemoryParsedStorage)
    自动满足 clean 的协议约束(结构子类型)。
    """

    # ── content.md ──────────────────────────────────────────────
    def read_content_md(self, doc_id: UUID) -> str:
        """读取 content.md 全文。不存在返回空串。"""
        ...

    def write_content_md(self, doc_id: UUID, content: str) -> None:
        """覆盖写回 content.md(清洗环节会覆盖写)。"""
        ...

    # ── blocks.json ─────────────────────────────────────────────
    def write_blocks(self, doc_id: UUID, blocks: dict) -> None:
        """写 blocks.json(版面块级 JSON)。"""
        ...

    def read_blocks(self, doc_id: UUID) -> dict:
        """读 blocks.json。不存在返回空 dict。"""
        ...

    # ── assets/ ─────────────────────────────────────────────────
    def write_asset(self, doc_id: UUID, name: str, content: bytes) -> None:
        """写 assets/{name}(图片/表格截图)。"""
        ...

    # ── chunks.jsonl(切片文本，M3 chunking 产出)──────────────────
    def write_chunks(self, doc_id: UUID, records: list[dict]) -> None:
        """写 parsed/{doc_id}/chunks.jsonl(chunk 文本，md_uri 指向此)。"""
        ...

    def read_chunks(self, doc_id: UUID) -> list[dict]:
        """读 chunks.jsonl。不存在返回空 list。"""
        ...

    # ── 原始层(解析的输入)──────────────────────────────────────
    def read_raw(self, doc_id: UUID) -> bytes | None:
        """从 raw 桶读取原始文档字节(解析输入)。不存在返回 None。"""
        ...

    # ── 删除(硬删除用)─────────────────────────────────────────
    def delete_doc(self, doc_id: UUID) -> None:
        """删除 parsed/{doc_id}/ 下全部对象(content.md/blocks.json/chunks.jsonl/assets/*)。
        硬删除用。不存在视为成功(幂等)。"""
        ...


class InMemoryParsedStorage:
    """内存实现,供单测使用。同时 mock 了 raw + parsed 两桶。"""

    def __init__(self) -> None:
        self._content: dict[UUID, str] = {}
        self._blocks: dict[UUID, dict] = {}
        self._assets: dict[UUID, dict[str, bytes]] = {}
        self._chunks: dict[UUID, list[dict]] = {}
        self._raw: dict[UUID, bytes] = {}

    # raw 层(测试造数据用 set_raw)
    def set_raw(self, doc_id: UUID, content: bytes) -> None:
        self._raw[doc_id] = content

    def read_raw(self, doc_id: UUID) -> bytes | None:
        return self._raw.get(doc_id)

    # content.md
    def read_content_md(self, doc_id: UUID) -> str:
        return self._content.get(doc_id, "")

    def write_content_md(self, doc_id: UUID, content: str) -> None:
        self._content[doc_id] = content

    # blocks.json
    def write_blocks(self, doc_id: UUID, blocks: dict) -> None:
        self._blocks[doc_id] = blocks

    def read_blocks(self, doc_id: UUID) -> dict:
        return self._blocks.get(doc_id, {})

    # assets
    def write_asset(self, doc_id: UUID, name: str, content: bytes) -> None:
        self._assets.setdefault(doc_id, {})[name] = content

    def read_asset(self, doc_id: UUID, name: str) -> bytes | None:
        return self._assets.get(doc_id, {}).get(name)

    # chunks.jsonl
    def write_chunks(self, doc_id: UUID, records: list[dict]) -> None:
        self._chunks[doc_id] = list(records)

    def read_chunks(self, doc_id: UUID) -> list[dict]:
        return self._chunks.get(doc_id, [])

    # 删除（硬删除用）
    def delete_doc(self, doc_id: UUID) -> None:
        self._content.pop(doc_id, None)
        self._blocks.pop(doc_id, None)
        self._assets.pop(doc_id, None)
        self._chunks.pop(doc_id, None)
        self._raw.pop(doc_id, None)


class MinioParsedStorage:
    """生产实现,封装 minio SDK。同时操作 raw(读)和 parsed(写)两个 bucket。

    照搬 MinioRawStorage 的懒初始化 / bucket 确保 / 幂等模式:
        - 懒初始化:首次调用建客户端 + 确保 bucket 存在
        - content.md 覆盖写(清洗环节需要,不做 stat 探活)
        - 读 raw 走 minio_bucket_raw,写 parsed 走 minio_bucket_parsed
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._client = None
        self._bucket_raw = self._settings.minio_bucket_raw
        self._bucket_parsed = self._settings.minio_bucket_parsed
        self._initialized = False

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        from minio import Minio  # 懒导入:测试不依赖 minio 包

        self._client = Minio(
            self._settings.minio_endpoint,
            access_key=self._settings.minio_access_key,
            secret_key=self._settings.minio_secret_key,
            secure=self._settings.minio_secure,
        )
        for bucket in (self._bucket_raw, self._bucket_parsed):
            if not self._client.bucket_exists(bucket):
                self._client.make_bucket(bucket)
        self._initialized = True

    def _get(self, bucket: str, key: str) -> bytes | None:
        """从指定 bucket 读对象,不存在返回 None。"""
        self._ensure_init()
        assert self._client is not None
        try:
            resp = self._client.get_object(bucket, key)
            try:
                return resp.read()
            finally:
                resp.close()
                resp.release_conn()
        except Exception:  # noqa: BLE001 - minio S3Error,未存在统一进此分支
            return None

    def _put(self, bucket: str, key: str, content: bytes) -> None:
        """覆盖写对象到指定 bucket。"""
        from io import BytesIO

        self._ensure_init()
        assert self._client is not None
        self._client.put_object(bucket, key, BytesIO(content), length=len(content))

    # ── content.md ──────────────────────────────────────────────
    def read_content_md(self, doc_id: UUID) -> str:
        data = self._get(self._bucket_parsed, parsed_object_key(doc_id, "content.md"))
        return data.decode("utf-8") if data else ""

    def write_content_md(self, doc_id: UUID, content: str) -> None:
        self._put(
            self._bucket_parsed, parsed_object_key(doc_id, "content.md"), content.encode("utf-8")
        )

    # ── blocks.json ─────────────────────────────────────────────
    def write_blocks(self, doc_id: UUID, blocks: dict) -> None:
        self._put(
            self._bucket_parsed,
            parsed_object_key(doc_id, "blocks.json"),
            json.dumps(blocks, ensure_ascii=False).encode("utf-8"),
        )

    def read_blocks(self, doc_id: UUID) -> dict:
        data = self._get(self._bucket_parsed, parsed_object_key(doc_id, "blocks.json"))
        return json.loads(data) if data else {}

    # ── assets/ ─────────────────────────────────────────────────
    def write_asset(self, doc_id: UUID, name: str, content: bytes) -> None:
        self._put(self._bucket_parsed, parsed_object_key(doc_id, f"assets/{name}"), content)

    # ── chunks.jsonl(切片文本)────────────────────────────────────
    def write_chunks(self, doc_id: UUID, records: list[dict]) -> None:
        payload = "\n".join(json.dumps(r, ensure_ascii=False) for r in records)
        self._put(
            self._bucket_parsed,
            parsed_object_key(doc_id, "chunks.jsonl"),
            payload.encode("utf-8"),
        )

    def read_chunks(self, doc_id: UUID) -> list[dict]:
        data = self._get(self._bucket_parsed, parsed_object_key(doc_id, "chunks.jsonl"))
        if not data:
            return []
        return [json.loads(line) for line in data.decode("utf-8").splitlines() if line.strip()]

    # ── 原始层(解析的输入)──────────────────────────────────────
    def read_raw(self, doc_id: UUID) -> bytes | None:
        """从 raw 桶读原始文档。需先查 PG 拿 source/sha256/ext 拼 raw key,
        但本类不持有 session,故这里按 doc_id 约定:raw key 由调用方提供更合理。
        实践中 parse_one 会先查 Document 拼 raw_object_key 再调 read_raw_by_key。"""
        # 不在此实现 doc_id→raw_key 的映射(需查 PG),留给 core 层
        raise NotImplementedError("用 read_raw_by_key(source, sha256, ext) 替代,需 PG 元数据")

    def read_raw_by_key(self, key: str) -> bytes | None:
        """按 raw_object_key 读原始字节(parse_one 查 PG 后调用)。"""
        return self._get(self._bucket_raw, key)

    # ── 删除(硬删除用)─────────────────────────────────────────
    def delete_doc(self, doc_id: UUID) -> None:
        """删除 parsed/{doc_id}/ 下全部对象。list_objects 列前缀 + 逐个 remove_object。
        不存在视为成功(空 list 不报错)。硬删除用。"""
        self._ensure_init()
        assert self._client is not None
        prefix = f"parsed/{doc_id}/"
        for obj in self._client.list_objects(self._bucket_parsed, prefix=prefix, recursive=True):
            self._client.remove_object(self._bucket_parsed, obj.object_name)


__all__ = ["InMemoryParsedStorage", "MinioParsedStorage", "ParsedStorage", "parsed_object_key"]

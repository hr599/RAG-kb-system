"""MinIO 原始层存储封装（设计文档 §3.2）。

目录约定：raw/{source}/{sha256[:2]}/{sha256}.{ext}
    - sha256 前两位做哈希分桶，避免单目录文件过多
    - 同一内容（sha256 相同）天然落在同一路径，幂等写入

对外暴露 RawStorage 协议：生产用 MinioRawStorage，测试用 InMemoryRawStorage。
ingest.core 只依赖协议，不绑死 MinIO 客户端。
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from ingest.config import Settings


def raw_object_key(source: str, sha256: str, ext: str) -> str:
    """拼装原始层对象键：raw/{source}/{sha256[:2]}/{sha256}.{ext}。

    ext 不含点号；source 为连接器标识（如 cninfo/sec_edgar）。
    """
    if not ext:
        ext = "bin"
    return f"raw/{source}/{sha256[:2]}/{sha256}.{ext}"


@runtime_checkable
class RawStorage(Protocol):
    """原始层存储协议。"""

    def put_raw(self, key: str, content: bytes) -> bool:
        """幂等写入。已存在则跳过返回 False；新写入返回 True。"""
        ...

    def exists(self, key: str) -> bool:
        """对象是否已存在。"""
        ...


class InMemoryRawStorage:
    """内存实现，供单测使用。线程不安全，仅供测试。"""

    def __init__(self) -> None:
        self._objects: dict[str, bytes] = {}

    def put_raw(self, key: str, content: bytes) -> bool:
        if key in self._objects:
            return False
        self._objects[key] = content
        return True

    def exists(self, key: str) -> bool:
        return key in self._objects


class MinioRawStorage:
    """生产实现，封装 minio Python SDK。

    懒初始化：首次调用时建客户端 + 确保 bucket 存在。
    put_raw 幂等：stat_object 探活，已存在则跳过（避免重复上传）。
    """

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or Settings()
        self._client = None
        self._bucket = self._settings.minio_bucket_raw
        self._initialized = False

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        from minio import Minio  # 懒导入：测试不依赖 minio 包

        self._client = Minio(
            self._settings.minio_endpoint,
            access_key=self._settings.minio_access_key,
            secret_key=self._settings.minio_secret_key,
            secure=self._settings.minio_secure,
        )
        if not self._client.bucket_exists(self._bucket):
            self._client.make_bucket(self._bucket)
        self._initialized = True

    def put_raw(self, key: str, content: bytes) -> bool:
        from io import BytesIO

        self._ensure_init()
        assert self._client is not None
        try:
            self._client.stat_object(self._bucket, key)
            return False  # 已存在，幂等跳过
        except Exception:  # noqa: BLE001 - minio 抛 S3Error，未存在时统一进此分支
            self._client.put_object(self._bucket, key, BytesIO(content), length=len(content))
            return True

    def exists(self, key: str) -> bool:
        self._ensure_init()
        assert self._client is not None
        try:
            self._client.stat_object(self._bucket, key)
            return True
        except Exception:  # noqa: BLE001
            return False


__all__ = ["InMemoryRawStorage", "MinioRawStorage", "RawStorage", "raw_object_key"]

"""向量索引（Milvus，dense + sparse 混合）。

设计 §5.1 / v2 §4.1：
    - dense：FLOAT_VECTOR(1024)，HNSW（M=16, efConstruction=200），metric=IP（BGE-M3 归一后内积≈cos）
    - sparse：SPARSE_FLOAT_VECTOR，SPARSE_INVERTED_INDEX，metric=IP
    - 标量粗过滤字段：doc_id / tenant_id / classification（**稳定**字段）
    - **易变 acl_groups 不进 Milvus**——改标量=整行重插，权限变更灾难（红线2 撤销<5s）。
      细粒度 ACL 过滤在 ES 侧（§6.1 三层 ACL 第 2 层），Milvus 只做稳定粗过滤。

抽象 VectorStore Protocol：生产 MilvusVectorStore，单测 InMemoryVectorStore（零依赖）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

logger = logging.getLogger(__name__)


@dataclass
class VectorRow:
    """写入 Milvus 的一行（一个可索引 chunk）。"""

    chunk_id: str
    dense: list[float]
    sparse: dict[int, float]
    doc_id: str
    tenant_id: str
    classification: int


class VectorStore(Protocol):
    def ensure_collection(self, load: bool = True) -> None: ...
    def upsert(self, rows: list[VectorRow]) -> None: ...
    def delete_by_doc(self, doc_id: str) -> None: ...
    def count(self) -> int: ...
    def search_dense(
        self,
        query_dense: list[float],
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        limit: int = 100,
    ) -> list[tuple[str, str, float]]: ...


class MilvusVectorStore:
    """生产向量库（pymilvus）。dense+sparse 双向量字段 + 稳定粗过滤标量。"""

    def __init__(
        self,
        host: str,
        port: int,
        *,
        collection: str = "kb_chunks",
        dim: int = 1024,
        enable_sparse: bool = True,
        hnsw_m: int = 16,
        hnsw_ef_construction: int = 200,
        search_ef_base: int = 64,
    ) -> None:
        self._host = host
        self._port = port
        self._name = collection
        self._dim = dim
        self._sparse = enable_sparse
        # §5.25 D3：HNSW 参数配置化（原硬编码 M=16/efC=200/ef=max(64,limit*4)）
        self._hnsw_m = hnsw_m
        self._hnsw_ef_construction = hnsw_ef_construction
        self._search_ef_base = search_ef_base
        self._collection = None

    @classmethod
    def from_settings(cls, settings) -> MilvusVectorStore:  # type: ignore[no-untyped-def]
        return cls(
            settings.milvus_host,
            settings.milvus_port,
            collection=settings.milvus_collection,
            dim=settings.embed_dim,
            enable_sparse=settings.index_enable_sparse,
            hnsw_m=settings.milvus_hnsw_m,
            hnsw_ef_construction=settings.milvus_hnsw_ef_construction,
            search_ef_base=settings.milvus_search_ef_base,
        )

    def _connect(self) -> None:
        from pymilvus import connections

        if not connections.has_connection("default"):
            connections.connect("default", host=self._host, port=str(self._port))

    def drop_collection(self) -> None:
        """drop collection（重建用，幂等：不存在则无操作）。

        用于 _milvus_rebuild 的干净重建——先 drop 再 ensure_collection，避免空 collection
        的 schema/索引残留。不影响 ES/PG（Milvus 独立存储）。
        """
        from pymilvus import utility

        self._connect()
        if utility.has_collection(self._name):
            utility.drop_collection(self._name)
            self._collection = None
            logger.info("Milvus collection %s 已 drop（重建前清理）", self._name)

    def ensure_collection(self, load: bool = True) -> None:
        """确保 collection 存在（不存在则建 + 建索引）。

        load=True（默认，检索路用）：load 进内存供 search/query。
        load=False（重建/纯写入路用）：**不 load**——upsert/insert 无需 collection load，
        而 load 一个 segment/索引不一致的 collection 会永久卡在 "Loading 50%"（2026-07-13
        实测：Docker 重启丢数据后 load() 死等）。重建只 upsert，跳过 load 规避此坑。
        """
        from pymilvus import (
            Collection,
            CollectionSchema,
            DataType,
            FieldSchema,
            utility,
        )

        self._connect()
        if utility.has_collection(self._name):
            self._collection = Collection(self._name)
            if load:
                self._collection.load()
            return

        fields = [
            FieldSchema("chunk_id", DataType.VARCHAR, max_length=64, is_primary=True),
            FieldSchema("dense", DataType.FLOAT_VECTOR, dim=self._dim),
            FieldSchema("doc_id", DataType.VARCHAR, max_length=64),
            FieldSchema("tenant_id", DataType.VARCHAR, max_length=64),
            FieldSchema("classification", DataType.INT16),
        ]
        if self._sparse:
            fields.insert(2, FieldSchema("sparse", DataType.SPARSE_FLOAT_VECTOR))
        schema = CollectionSchema(fields, description="kb chunks: dense+sparse hybrid")
        coll = Collection(self._name, schema)
        coll.create_index(
            "dense",
            {
                "index_type": "HNSW",
                "metric_type": "IP",
                "params": {"M": self._hnsw_m, "efConstruction": self._hnsw_ef_construction},
            },
        )
        if self._sparse:
            coll.create_index(
                "sparse",
                {"index_type": "SPARSE_INVERTED_INDEX", "metric_type": "IP"},
            )
        if load:
            coll.load()
        self._collection = coll
        logger.info(
            "Milvus collection %s 已创建（dim=%d sparse=%s）", self._name, self._dim, self._sparse
        )

    def upsert(self, rows: list[VectorRow]) -> None:
        if not rows:
            return
        if self._collection is None:
            self.ensure_collection()
        assert self._collection is not None
        data = [
            {
                "chunk_id": r.chunk_id,
                "dense": r.dense,
                "doc_id": r.doc_id,
                "tenant_id": r.tenant_id,
                "classification": r.classification,
                **({"sparse": r.sparse} if self._sparse else {}),
            }
            for r in rows
        ]
        self._collection.upsert(data)

    def delete_by_doc(self, doc_id: str) -> None:
        if self._collection is None:
            self.ensure_collection()
        assert self._collection is not None
        self._collection.delete(f'doc_id == "{doc_id}"')

    def count(self) -> int:
        """近似计数（num_entities）：基于 segment 元数据，flush 后较准但删除后可能不即降。

        Milvus 是 ANN 引擎，num_entities 是 segment 级近似统计（非精确 COUNT(*)，删除后
        可能不即降）。**对账的硬核判据是 PG×ES 严格相等**（reconcile.py），Milvus 侧用此
        近似值 + tolerance 做弱参考（吸收 compaction 滞后）。强求 Milvus 精确 count 是反模式
        ——曾尝试 query 翻页但撞 Milvus 的 offset+limit≤16384 硬顶（审视 S2），已放弃。
        """
        if self._collection is None:
            self.ensure_collection()
        assert self._collection is not None
        self._collection.flush()
        return self._collection.num_entities

    def flush(self) -> None:
        if self._collection is not None:
            self._collection.flush()

    @staticmethod
    def _scope_expr(tenant_id: str | None, max_classification: int | None) -> str | None:
        """粗过滤结构化参数 → Milvus boolean expr（authz 第 1 层，稳定字段）。"""
        clauses = []
        if tenant_id is not None:
            clauses.append(f'tenant_id == "{tenant_id}"')
        if max_classification is not None:
            clauses.append(f"classification <= {int(max_classification)}")
        return " and ".join(clauses) if clauses else None

    def search_dense(
        self,
        query_dense: list[float],
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        limit: int = 100,
    ) -> list[tuple[str, str, float]]:
        """dense ANN 检索（metric IP）。tenant/classification 为粗过滤（第 1 层 ACL）。
        返回 (chunk_id, doc_id, score)；score 为内积（向量归一后≈cos）。"""
        if self._collection is None:
            self.ensure_collection()
        assert self._collection is not None
        res = self._collection.search(
            data=[query_dense],
            anns_field="dense",
            # ef 候选池取 4× 返回数（审视 C9）：HNSW 的 ef 应远大于 limit 以保证召回质量，
            # ef==limit 时近似"取前 limit 个"召回偏低。下限 search_ef_base 保最小搜索预算。
            # §5.25 D3：ef_base 配置化（原硬编码 64），调大增召回但增延迟。
            param={"metric_type": "IP", "params": {"ef": max(self._search_ef_base, limit * 4)}},
            limit=limit,
            expr=self._scope_expr(tenant_id, max_classification),
            output_fields=["doc_id"],
        )
        out: list[tuple[str, str, float]] = []
        # 单查询 → res[0] 是唯一结果集（审视 C8）：原 `for hits in res` 脆弱，批量查询时会合并。
        for h in res[0]:
            out.append((str(h.id), str(h.entity.get("doc_id")), float(h.distance)))
        return out


class InMemoryVectorStore:
    """单测向量库：dict 存储，验证 upsert/delete/count 语义，不验向量检索质量。"""

    def __init__(self) -> None:
        self._rows: dict[str, VectorRow] = {}
        self.ensured = False
        self.dropped = False  # 测试断言用：drop_collection 是否被调

    def ensure_collection(self, load: bool = True) -> None:
        self.ensured = True

    def drop_collection(self) -> None:
        """镜像 MilvusVectorStore.drop_collection（重建用，幂等）。"""
        self._rows = {}
        self.ensured = False
        self.dropped = True

    def flush(self) -> None:
        """Milvus 的 flush 在内存替身上无操作（数据已在 dict 里）。"""
        pass

    def upsert(self, rows: list[VectorRow]) -> None:
        for r in rows:
            self._rows[r.chunk_id] = r

    def delete_by_doc(self, doc_id: str) -> None:
        self._rows = {k: v for k, v in self._rows.items() if v.doc_id != doc_id}

    def count(self) -> int:
        return len(self._rows)

    def search_dense(
        self,
        query_dense: list[float],
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        limit: int = 100,
    ) -> list[tuple[str, str, float]]:
        """暴力内积 + 结构化粗过滤（验证检索管线语义，不验 ANN 性能）。"""

        def dot(a: list[float], b: list[float]) -> float:
            # strict=True（审视替身忠实度）：维度不匹配应报错而非静默截断
            return sum(x * y for x, y in zip(a, b, strict=True))

        scored: list[tuple[str, str, float]] = []
        for r in self._rows.values():
            if tenant_id is not None and r.tenant_id != tenant_id:
                continue
            if max_classification is not None and r.classification > max_classification:
                continue
            scored.append((r.chunk_id, r.doc_id, dot(query_dense, r.dense)))
        scored.sort(key=lambda t: t[2], reverse=True)
        return scored[:limit]


__all__ = ["InMemoryVectorStore", "MilvusVectorStore", "VectorRow", "VectorStore"]

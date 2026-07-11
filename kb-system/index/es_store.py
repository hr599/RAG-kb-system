"""全文索引（Elasticsearch，BM25 + ik 分词 + acl_groups）。

设计 §3.5 / §5.1 / v2 §4.1：
    - text 字段：ik_max_word 建索引 + ik_smart 检索（中文分词）；BM25 默认打分
    - acl_groups：keyword 数组，检索期细粒度 ACL 过滤（§6.1 三层 ACL 第 2 层）。
      **易变字段放 ES**（ES 改单字段便宜），撤销权限 <5s 靠更新此字段（M5）。
    - 稳定过滤字段：source / chunk_type / classification / tenant_id

ik 分词依赖 ES 装 analysis-ik 插件（deploy 侧）；未装则 ensure_index 回退 standard 分词。

抽象 FullTextStore Protocol：生产 ElasticFullTextStore，单测 InMemoryFullTextStore。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Protocol

logger = logging.getLogger(__name__)


@dataclass
class EsChunk:
    """写入 ES 的一行。text 是 chunk 正文（供 BM25），acl_groups 供细过滤。"""

    chunk_id: str
    doc_id: str
    text: str
    source: str
    chunk_type: str
    classification: int
    tenant_id: str
    acl_groups: list[str] = field(default_factory=list)


def build_mapping(use_ik: bool = True) -> dict:
    """ES index 的 settings + mappings。use_ik=False 时 text 用 standard 分词（无插件回退）。"""
    analyzer = "ik_max_word" if use_ik else "standard"
    search_analyzer = "ik_smart" if use_ik else "standard"
    return {
        "mappings": {
            "properties": {
                "doc_id": {"type": "keyword"},
                "text": {
                    "type": "text",
                    "analyzer": analyzer,
                    "search_analyzer": search_analyzer,
                },
                "source": {"type": "keyword"},
                "chunk_type": {"type": "keyword"},
                "classification": {"type": "short"},
                "tenant_id": {"type": "keyword"},
                "acl_groups": {"type": "keyword"},
            }
        }
    }


class FullTextStore(Protocol):
    def ensure_index(self) -> None: ...
    def bulk_index(self, docs: list[EsChunk]) -> None: ...
    def delete_by_doc(self, doc_id: str) -> None: ...
    def update_acl_by_doc(self, doc_id: str, acl_groups: list[str]) -> None: ...
    def count(self) -> int: ...


class ElasticFullTextStore:
    """生产全文库（elasticsearch-py）。"""

    def __init__(
        self,
        url: str,
        *,
        index: str = "kb_chunks",
        use_ik: bool = True,
        basic_auth: tuple[str, str] | None = None,
    ) -> None:
        self._url = url
        self._index = index
        self._use_ik = use_ik
        self._auth = basic_auth
        self._client = None

    @classmethod
    def from_settings(cls, settings) -> ElasticFullTextStore:  # type: ignore[no-untyped-def]
        # 用户名非空才带认证（兼容无鉴权集群）
        auth = (
            (settings.elasticsearch_user, settings.elasticsearch_password)
            if settings.elasticsearch_user
            else None
        )
        return cls(settings.elasticsearch_url, index=settings.es_index, basic_auth=auth)

    def _c(self):  # type: ignore[no-untyped-def]
        if self._client is None:
            from elasticsearch import Elasticsearch

            self._client = Elasticsearch(self._url, basic_auth=self._auth)
        return self._client

    def ensure_index(self) -> None:
        client = self._c()
        if client.indices.exists(index=self._index):
            return
        body = build_mapping(self._use_ik)
        try:
            client.indices.create(index=self._index, **body)
        except Exception:  # noqa: BLE001 - ik 插件缺失时回退 standard 分词
            logger.warning("ES 建索引失败（可能缺 ik 插件），回退 standard 分词")
            client.indices.create(index=self._index, **build_mapping(use_ik=False))
        logger.info("ES index %s 已创建", self._index)

    def bulk_index(self, docs: list[EsChunk]) -> None:
        if not docs:
            return
        from elasticsearch.helpers import bulk

        actions = [
            {
                "_index": self._index,
                "_id": d.chunk_id,
                "_source": {
                    "doc_id": d.doc_id,
                    "text": d.text,
                    "source": d.source,
                    "chunk_type": d.chunk_type,
                    "classification": d.classification,
                    "tenant_id": d.tenant_id,
                    "acl_groups": d.acl_groups,
                },
            }
            for d in docs
        ]
        bulk(self._c(), actions)

    def update_acl_by_doc(self, doc_id: str, acl_groups: list[str]) -> None:
        """就地更新该 doc 所有 chunk 的 acl_groups——不重 embed、不动 Milvus。

        acl_groups 是易变字段（progress B1/§6.1 三层 ACL 第 2 层）：赋权同步、权限撤销
        （M5 <5s，红线2）都靠更新此字段，用 update_by_query 脚本改 _source.acl_groups，
        避免为一个 ACL 字段变更重跑 embedding。
        """
        self._c().update_by_query(
            index=self._index,
            query={"term": {"doc_id": doc_id}},
            script={
                "source": "ctx._source.acl_groups = params.groups",
                "lang": "painless",
                "params": {"groups": list(acl_groups)},
            },
            conflicts="proceed",
            refresh=True,
        )

    def delete_by_doc(self, doc_id: str) -> None:
        self._c().delete_by_query(
            index=self._index,
            query={"term": {"doc_id": doc_id}},
            conflicts="proceed",
            refresh=True,
        )

    def count(self) -> int:
        client = self._c()
        client.indices.refresh(index=self._index)
        return client.count(index=self._index)["count"]


class InMemoryFullTextStore:
    """单测全文库：dict 存储，验证 index/delete/count 语义。"""

    def __init__(self) -> None:
        self._docs: dict[str, EsChunk] = {}
        self.ensured = False

    def ensure_index(self) -> None:
        self.ensured = True

    def bulk_index(self, docs: list[EsChunk]) -> None:
        for d in docs:
            self._docs[d.chunk_id] = d

    def update_acl_by_doc(self, doc_id: str, acl_groups: list[str]) -> None:
        for d in self._docs.values():
            if d.doc_id == doc_id:
                d.acl_groups = list(acl_groups)

    def delete_by_doc(self, doc_id: str) -> None:
        self._docs = {k: v for k, v in self._docs.items() if v.doc_id != doc_id}

    def count(self) -> int:
        return len(self._docs)


__all__ = [
    "ElasticFullTextStore",
    "EsChunk",
    "FullTextStore",
    "InMemoryFullTextStore",
    "build_mapping",
]

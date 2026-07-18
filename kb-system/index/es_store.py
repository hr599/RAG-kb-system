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
    def search_bm25(
        self,
        query: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]: ...
    def search_phrase(
        self,
        phrase: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]: ...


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

            # ES 韧性（防"上传一个全部消失"事故）：默认 max_retries=0/retry_on_status=() 一次失败即抛。
            # 加自动重试，让瞬时 503（search_phase_execution，集群抖动/分片恢复中）/502/504
            # 自愈，不再因一次抖动就让 index_one 崩溃 → 管线标 failed。
            # ⚠ 单节点 ES：transport 层 status-code 重试是立即重试（无 sleep 退避，节点级 mark_dead
            # 被单节点短路）。重试 3 次额外开销仅 ES 返回 503 的耗时（通常百 ms 级），不会卡住。
            # 注意：查询路径 search/count 也走此 client（也重试）——ES 持续 503 时重试会放大负载，
            # 但查询失败可降级拒答（/chat），写失败要保管线，故查询重试风险可接受。
            self._client = Elasticsearch(
                self._url,
                basic_auth=self._auth,
                retry_on_timeout=True,
                max_retries=3,
                retry_on_status=[502, 503, 504],
            )
        return self._client

    @staticmethod
    def _bad_request_error():  # type: ignore[no-untyped-def]
        """惰性取 BadRequestError（避免模块顶层依赖 elasticsearch，单测无 ES 也能导入）。"""
        from elasticsearch import BadRequestError

        return BadRequestError

    def ensure_index(self) -> None:
        client = self._c()
        if client.indices.exists(index=self._index):
            return
        body = build_mapping(self._use_ik)
        try:
            client.indices.create(index=self._index, **body)
        except self._bad_request_error() as e:
            # 精确捕获：ik 插件缺失时 analyzer 名解析失败抛 BadRequestError，回退 standard
            # 分词。其余异常（磁盘水位/权限/集群 red）不吞，向上抛避免留半成品 mapping（审视 C4）。
            logger.warning("ES 建索引失败（可能缺 ik 插件），回退 standard 分词：%s", e)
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
        # bulk 默认 raise_on_error=True：部分失败会抛 BulkIndexError 向上传播（fail-fast，
        # 由 index runner 的 except 兜底计 failed）。审视 M1：原 `success, failed = bulk(...)`
        # 的 failed 是死代码（raise_on_error=True 下永远 []）。refresh=True 与 delete/update
        # 一致，紧随的 count() 能立即查到刚写数据。
        bulk(self._c(), actions, refresh=True)
        logger.debug("ES bulk_index: %d docs → %s", len(docs), self._index)

    def update_acl_by_doc(self, doc_id: str, acl_groups: list[str]) -> None:
        """就地更新该 doc 所有 chunk 的 acl_groups——不重 embed、不动 Milvus。

        acl_groups 是易变字段（progress B1/§6.1 三层 ACL 第 2 层）：赋权同步、权限撤销
        （M5 <5s，红线2）都靠更新此字段，用 update_by_query 脚本改 _source.acl_groups，
        避免为一个 ACL 字段变更重跑 embedding。
        """
        resp = self._c().update_by_query(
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
        # conflicts="proceed" 会跳过版本冲突项不抛异常；记 conflict 计数避免静默（审视 C6）——
        # ACL 撤销并发写时若被静默跳过会撞红线2（撤销<5s）。
        n_conflict = resp.get("version_conflicts", 0)
        if n_conflict:
            logger.warning(
                "ES update_acl_by_doc %s: %d 版本冲突被跳过（可能与重索引并发）", doc_id, n_conflict
            )

    def delete_by_doc(self, doc_id: str) -> None:
        resp = self._c().delete_by_query(
            index=self._index,
            query={"term": {"doc_id": doc_id}},
            conflicts="proceed",
            refresh=True,
        )
        n_conflict = resp.get("version_conflicts", 0)
        if n_conflict:
            logger.warning("ES delete_by_doc %s: %d 版本冲突被跳过", doc_id, n_conflict)

    def count(self) -> int:
        client = self._c()
        client.indices.refresh(index=self._index)
        return client.count(index=self._index)["count"]

    def search_bm25(
        self,
        query: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]:
        """BM25 检索（text 走 ik_smart）+ 结构化过滤（第 1 层 tenant/classification
        + 第 2 层 acl_groups terms）。返回 (chunk_id, doc_id, _score)。

        ⚠ acl_groups 必填（审视 B2）：store 裸契约下忘传即越权读全 tenant。原 None 默认值
        是 fail-open，改必填从契约层消除。调用方必须显式传用户组（空组 = fail-closed）。
        """
        filters: list[dict] = []
        if tenant_id is not None:
            filters.append({"term": {"tenant_id": tenant_id}})
        if max_classification is not None:
            filters.append({"range": {"classification": {"lte": int(max_classification)}}})
        # 细过滤：文档 acl_groups 与用户组有交集才可见（空组 → 永不命中，fail-closed）
        filters.append({"terms": {"acl_groups": list(acl_groups)}})
        body = {
            "size": size,
            "query": {"bool": {"must": [{"match": {"text": query}}], "filter": filters}},
            "_source": ["doc_id"],
        }
        resp = self._c().search(index=self._index, **body)
        out: list[tuple[str, str, float]] = []
        for h in resp["hits"]["hits"]:
            out.append((h["_id"], h["_source"].get("doc_id", ""), float(h["_score"])))
        return out

    def search_phrase(
        self,
        phrase: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]:
        """精确短语匹配（match_phrase，grep 路径）+ 同款 ACL 过滤。返回 (chunk_id, doc_id, _score)。

        与 search_bm25 的区别：match 要求分词后的 token 全部出现且**顺序相邻**（分词 OR），
        match_phrase 要求 token 序列作为**连续短语**出现。对编号/错误码/代码标识符这类
        BM25 分词后打散的精确串，match_phrase 召回更准（设计 §5.3 grep 触发场景）。

        acl_groups 必填（审视 B2，与 search_bm25 契约一致）：store 裸契约下忘传即越权读全 tenant。
        """
        filters: list[dict] = []
        if tenant_id is not None:
            filters.append({"term": {"tenant_id": tenant_id}})
        if max_classification is not None:
            filters.append({"range": {"classification": {"lte": int(max_classification)}}})
        filters.append({"terms": {"acl_groups": list(acl_groups)}})
        body = {
            "size": size,
            "query": {"bool": {"must": [{"match_phrase": {"text": phrase}}], "filter": filters}},
            "_source": ["doc_id"],
        }
        resp = self._c().search(index=self._index, **body)
        out: list[tuple[str, str, float]] = []
        for h in resp["hits"]["hits"]:
            out.append((h["_id"], h["_source"].get("doc_id", ""), float(h["_score"])))
        return out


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

    def search_bm25(
        self,
        query: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]:
        """朴素词重叠打分 + 同款过滤（验证管线语义 + ACL 过滤，不验 BM25 质量）。

        acl_groups 必填（审视 B2），与生产 ElasticFullTextStore 契约一致。
        """
        q_terms = {t for t in query.lower().split() if t}
        allowed = set(acl_groups)
        scored: list[tuple[str, str, float]] = []
        for d in self._docs.values():
            if tenant_id is not None and d.tenant_id != tenant_id:
                continue
            if max_classification is not None and d.classification > max_classification:
                continue
            if not (set(d.acl_groups) & allowed):
                continue  # 无交集不可见（含空组 fail-closed）
            d_terms = d.text.lower().split()
            overlap = sum(1 for t in d_terms if t in q_terms)
            if overlap > 0 or not q_terms:
                scored.append((d.chunk_id, d.doc_id, float(overlap)))
        scored.sort(key=lambda t: t[2], reverse=True)
        return scored[:size]

    def search_phrase(
        self,
        phrase: str,
        *,
        tenant_id: str | None = None,
        max_classification: int | None = None,
        acl_groups: list[str],
        size: int = 100,
    ) -> list[tuple[str, str, float]]:
        """精确子串匹配（grep 路径离线替身）+ 同款 ACL 过滤。

        生产用 ES match_phrase（分词后连续短语），离线替身用 Python 子串包含——
        语义近似（精确匹配非分词 OR），验证管线连通 + ACL 过滤，不验 match_phrase 分词细节。

        ⚠ 审视 I5 语义差异：match_phrase 在 ik 分词后的 token 序列上匹配（如 "ERR-4021"
        被 ik 拆成 ["err","4021"]，match_phrase 要求连续）；Python 子串在字符层匹配
        （"ERR-4021" 作为整体字符序列）。对 ASCII 编号差异小（字符连续 = token 连续），
        对无空格中文（ik 可能拆词边界不同于字符边界）可能有差异。离线替身验管线连通 +
        ACL，不验 ik 分词行为——后者需真 ES 集成测试。

        acl_groups 必填（审视 B2），与生产契约一致。
        """
        allowed = set(acl_groups)
        scored: list[tuple[str, str, float]] = []
        for d in self._docs.values():
            if tenant_id is not None and d.tenant_id != tenant_id:
                continue
            if max_classification is not None and d.classification > max_classification:
                continue
            if not (set(d.acl_groups) & allowed):
                continue  # 无交集不可见（含空组 fail-closed）
            if phrase and phrase in d.text:
                # 子串命中得分 1.0（精确匹配不分级，与 BM25 词重叠打分不同）
                scored.append((d.chunk_id, d.doc_id, 1.0))
        return scored[:size]


__all__ = [
    "ElasticFullTextStore",
    "EsChunk",
    "FullTextStore",
    "InMemoryFullTextStore",
    "build_mapping",
]

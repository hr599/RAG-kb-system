"""InMemory store 检索方法单测：dense IP 排序 + BM25 重叠 + 结构化/ACL 过滤。"""

from __future__ import annotations

from index.es_store import EsChunk, InMemoryFullTextStore
from index.milvus_store import InMemoryVectorStore, VectorRow


def _seed_vectors() -> InMemoryVectorStore:
    vs = InMemoryVectorStore()
    vs.upsert(
        [
            VectorRow("c1", [1.0, 0.0], {}, "dA", "default", 0),
            VectorRow("c2", [0.0, 1.0], {}, "dB", "default", 2),
            VectorRow("c3", [0.9, 0.1], {}, "dC", "t2", 0),
        ]
    )
    return vs


def test_search_dense_orders_by_inner_product() -> None:
    vs = _seed_vectors()
    res = vs.search_dense([1.0, 0.0], limit=10)
    # c1 内积最高，c3 次之，c2 最低
    assert [r[0] for r in res] == ["c1", "c3", "c2"]
    # 返回三元组 (chunk_id, doc_id, score)；score 在索引 2
    assert res[0][2] > res[1][2] >= res[2][2]


def test_search_dense_tenant_and_classification_filter() -> None:
    vs = _seed_vectors()
    # 只看 default 租户 + classification<=1 → c2(cls2) 与 c3(t2) 都被挡
    res = vs.search_dense([1.0, 0.0], tenant_id="default", max_classification=1, limit=10)
    assert [r[0] for r in res] == ["c1"]


def _seed_fulltext() -> InMemoryFullTextStore:
    fts = InMemoryFullTextStore()
    fts.bulk_index(
        [
            EsChunk("c1", "dA", "苹果 营收 增长", "cninfo", "text", 0, "default", ["grp_finance"]),
            EsChunk("c2", "dB", "开源 代码 仓库", "github", "text", 0, "default", ["grp_rd"]),
            EsChunk("c3", "dC", "苹果 产品", "cninfo", "text", 2, "default", ["grp_finance"]),
        ]
    )
    return fts


def test_search_bm25_overlap_and_classification() -> None:
    fts = _seed_fulltext()
    res = fts.search_bm25("苹果 营收", max_classification=1, size=10)
    ids = [r[0] for r in res]
    assert "c1" in ids  # 命中"苹果 营收"
    assert "c3" not in ids  # classification=2 被挡
    assert "c2" not in ids  # 无词重叠


def test_search_bm25_acl_groups_intersection() -> None:
    fts = _seed_fulltext()
    # grp_rd 用户查"苹果"——c1/c3 是 grp_finance，应被 acl_groups 过滤掉
    res = fts.search_bm25("苹果", acl_groups=["grp_rd"], size=10)
    assert [r[0] for r in res] == []  # 无交集


def test_search_bm25_empty_acl_groups_fail_closed() -> None:
    fts = _seed_fulltext()
    # 空组 → 什么都看不到（fail-closed，防越权）
    res = fts.search_bm25("苹果", acl_groups=[], size=10)
    assert res == []

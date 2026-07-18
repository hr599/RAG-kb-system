"""index 存储层 + embedder 单测（内存实现 + 纯函数，零外部依赖）。"""

from __future__ import annotations

from index.embedder import Embedding, FakeEmbedder, TEIEmbedder
from index.es_store import EsChunk, InMemoryFullTextStore, build_mapping
from index.milvus_store import InMemoryVectorStore, VectorRow


def test_fake_embedder_deterministic_and_dims() -> None:
    emb = FakeEmbedder(dim=128, enable_sparse=True)
    a1, a2, b = emb.embed(["同一文本", "同一文本", "不同文本"])
    assert len(a1.dense) == 128
    assert a1.dense == a2.dense  # 确定性
    assert a1.dense != b.dense
    assert a1.sparse and isinstance(next(iter(a1.sparse)), int)


def test_fake_embedder_sparse_disabled() -> None:
    emb = FakeEmbedder(dim=32, enable_sparse=False)
    (e,) = emb.embed(["x"])
    assert e.sparse == {}
    assert len(e.dense) == 32


def test_embedder_empty_input() -> None:
    assert FakeEmbedder().embed([]) == []


def test_embedding_dataclass_default_sparse() -> None:
    e = Embedding(dense=[0.1, 0.2])
    assert e.sparse == {}


def test_inmemory_vector_store_upsert_delete_count() -> None:
    vs = InMemoryVectorStore()
    vs.ensure_collection()
    assert vs.ensured
    vs.upsert(
        [
            VectorRow("c1", [0.1], {1: 0.5}, "d1", "default", 0),
            VectorRow("c2", [0.2], {2: 0.5}, "d1", "default", 0),
            VectorRow("c3", [0.3], {3: 0.5}, "d2", "default", 2),
        ]
    )
    assert vs.count() == 3
    # upsert 同 id 覆盖不新增
    vs.upsert([VectorRow("c1", [0.9], {}, "d1", "default", 0)])
    assert vs.count() == 3
    # 按 doc 删除
    vs.delete_by_doc("d1")
    assert vs.count() == 1


def test_inmemory_fulltext_store_upsert_delete_count() -> None:
    fts = InMemoryFullTextStore()
    fts.ensure_index()
    assert fts.ensured
    fts.bulk_index(
        [
            EsChunk("c1", "d1", "文本一", "cninfo", "text", 0, "default", ["g1"]),
            EsChunk("c2", "d1", "文本二", "cninfo", "text", 0, "default", ["g1"]),
        ]
    )
    assert fts.count() == 2
    fts.delete_by_doc("d1")
    assert fts.count() == 0


def test_inmemory_fulltext_update_acl_by_doc() -> None:
    """B1：update_acl_by_doc 就地改该 doc 所有 chunk 的 acl_groups，不动条数/文本。"""
    fts = InMemoryFullTextStore()
    fts.bulk_index(
        [
            EsChunk("c1", "d1", "文本一", "cninfo", "text", 0, "default", []),
            EsChunk("c2", "d1", "文本二", "cninfo", "text", 0, "default", []),
            EsChunk("c3", "d2", "别的文档", "arxiv", "text", 0, "default", ["g_old"]),
        ]
    )
    fts.update_acl_by_doc("d1", ["grp_finance"])
    assert fts._docs["c1"].acl_groups == ["grp_finance"]
    assert fts._docs["c2"].acl_groups == ["grp_finance"]
    assert fts._docs["c3"].acl_groups == ["g_old"]  # 其他 doc 不受影响
    assert fts.count() == 3  # 条数不变
    assert fts._docs["c1"].text == "文本一"  # 文本不变（不重 embed）


def test_tei_dense_payload_requests_normalize() -> None:
    """M1：dense embedding 显式请求 normalize=true（Milvus IP≈cos 的前提）。"""
    payload = TEIEmbedder._dense_payload(["a", "b"])
    assert payload["normalize"] is True
    assert payload["inputs"] == ["a", "b"]


def test_build_mapping_ik_and_fallback() -> None:
    ik = build_mapping(use_ik=True)
    props = ik["mappings"]["properties"]
    assert props["text"]["analyzer"] == "ik_max_word"
    assert props["acl_groups"]["type"] == "keyword"
    assert props["doc_id"]["type"] == "keyword"
    std = build_mapping(use_ik=False)
    assert std["mappings"]["properties"]["text"]["analyzer"] == "standard"


# ── §5.25 D3：Milvus HNSW 参数配置化 ──
def test_milvus_store_defaults_match_hardcoded_values() -> None:
    """D3：默认值 = 原硬编码值（M=16/efC=200/ef_base=64），零行为变化。"""
    from index.milvus_store import MilvusVectorStore

    store = MilvusVectorStore("localhost", 19530)
    assert store._hnsw_m == 16
    assert store._hnsw_ef_construction == 200
    assert store._search_ef_base == 64


def test_milvus_store_from_settings_reads_hnsw_config() -> None:
    """D3：from_settings 读 settings 的 HNSW 参数（不连 Milvus，只验实例字段）。"""
    from index.milvus_store import MilvusVectorStore
    from ingest.config import Settings

    settings = Settings(
        milvus_hnsw_m=32,
        milvus_hnsw_ef_construction=400,
        milvus_search_ef_base=128,
    )
    store = MilvusVectorStore.from_settings(settings)
    assert store._hnsw_m == 32
    assert store._hnsw_ef_construction == 400
    assert store._search_ef_base == 128


def test_milvus_store_custom_params_via_constructor() -> None:
    """D3：构造器直接传参（调优脚本用）。"""
    from index.milvus_store import MilvusVectorStore

    store = MilvusVectorStore(
        "localhost", 19530, hnsw_m=48, hnsw_ef_construction=500, search_ef_base=256
    )
    assert store._hnsw_m == 48
    assert store._hnsw_ef_construction == 500
    assert store._search_ef_base == 256


def test_es_client_retry_config() -> None:
    """ES 韧性：_c() 构造的 client 配了重试参数（防"上传一个全部消失"事故）。
    不连真 ES——只验 transport 配置，防未来误删重试参数。
    注：retry_on_timeout 在 elasticsearch 8.x transport 上实际无效（被 retry_on_status
    覆盖），故不断言它；只断言生效的 max_retries + retry_on_status。"""
    from index.es_store import ElasticFullTextStore

    store = ElasticFullTextStore("http://localhost:9200")
    client = store._c()
    assert client.transport.max_retries == 3
    assert {502, 503, 504}.issubset(set(client.transport.retry_on_status))

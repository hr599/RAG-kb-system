# index/ —— embedding + 双索引写入 + 对账

> v2 §4 · 设计文档第 5 章 · 里程碑 **M3**（W3–W6）

消费 chunk 产出的可索引 chunk，构建双索引并保证一致性。

## M3 现状（2026-07-10）

业务代码落地（镜像 ingest/parse/clean/chunk 分层）：

| 文件 | 职责 |
|---|---|
| `embedder.py` | BGE-M3 via TEI（dense `/embed` + sparse `/embed_sparse`）；`FakeEmbedder` 供离线测 |
| `milvus_store.py` | Milvus collection（dense HNSW + sparse 倒排 + 稳定粗过滤标量）；`InMemoryVectorStore` |
| `es_store.py` | ES mapping（BM25+ik+acl_groups）+ bulk 写；`InMemoryFullTextStore` |
| `core.py` | `index_one`：拉可索引 chunk → embed → 幂等重建双写 → `status=indexed` |
| `runner.py` | 批处理编排 + 失败率护栏（3%） |
| `reconcile.py` | 三方计数对账（PG vs Milvus vs ES） |
| `cli.py` | `--doc-id/--batch/--source/--reconcile/--fake/--sqlite` |

**可索引口径**（progress §7.5 H2/H4）：`NOT is_parent AND NOT is_duplicate AND
chunk_type != 'figure' AND doc.is_current`。parent 只回填、figure 噪声、dup 冗余，均不索引。

**索引单元文本**含 H1 面包屑标题前缀（progress §7.5 H1），embed 单元携带章节语义。

CLI（真跑需 Milvus/ES/TEI 就位；`--fake` 走内存索引离线冒烟）：
```
python -m index.cli --batch --limit 2000      # 全量索引
python -m index.cli --reconcile               # 对账
python -m index.cli --batch --source github --fake --sqlite t.db  # 离线冒烟
```

## 后续阶段交付物（v2 §4）

### 双索引（设计文档 §5.1）

| 索引 | 引擎 | 内容 |
|---|---|---|
| 向量索引 | Milvus | dense（1024 维 HNSW）+ sparse（BGE-M3 双输出） |
| 全文索引 | Elasticsearch | BM25 + ik_max_word + acl_groups |

### Milvus collection schema（v2 §4.1）

- 粗过滤字段：tenant_id / classification / dept（稳定字段）
- **易变 acl_groups 不进 Milvus**（改标量=整行重插，权限变更灾难）
- dense：HNSW M=16 efConstruction=200；sparse：SPARSE_INVERTED_INDEX

### Embedding 批处理（v2 §4.3）

Celery `index` 队列消费 → TEI batch=64 拿 dense+sparse → 双写 Milvus + ES → `status=indexed`。BGE-M3 在 4090 上数百 chunk/s，350 万 chunk 数小时～1 天，不是瓶颈。

### 增量更新与对账（v2 §4.4）

- 文档更新：新 version chunks 全量写入 → PG 事务原子切 version → 异步删旧 chunk_id
- 夜间对账 job：`count(PG chunks where indexed) == Milvus count == ES count`，不一致自动重索引并告警
- 量化触发点：向量数 >3000 万或单节点内存 >70% → dense 切 HNSW+SQ8（内存降 75%），门禁要求 recall@10 降 <1pt

## M3 DoD（v2 §4）

- 全量 chunk 双索引写入完成
- 对账 job 连续 3 天零差异
- 单条混合检索（不含 rerank）p95 <300ms

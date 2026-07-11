# index/ —— embedding + 双索引写入 + 对账

> v2 §4 · 设计文档第 5 章 · 里程碑 **M3**（W3–W6）

消费 chunk 产出的可索引 chunk，构建双索引并保证一致性。

## M3 现状（2026-07-10）

业务代码落地（镜像 ingest/parse/clean/chunk 分层）：

| 文件 | 职责 |
|---|---|
| `embedder.py` | BGE-M3 via TEI（dense `/embed`，显式 `normalize=true`；sparse `/embed_sparse` 待服务）；`FakeEmbedder` 供离线测 |
| `milvus_store.py` | Milvus collection（dense HNSW + 稳定粗过滤标量 doc_id/tenant_id/classification）；`InMemoryVectorStore` |
| `es_store.py` | ES mapping（BM25+ik+acl_groups）+ bulk 写 + `update_acl_by_doc`（ACL-only 刷新）；`InMemoryFullTextStore` |
| `core.py` | `index_one`：拉可索引 chunk → embed → 幂等重建双写 → `status=indexed`；`refresh_acl_one`（刷 ES acl_groups，不重 embed） |
| `runner.py` | 批处理编排 + 失败率护栏（3%）；`run_acl_refresh`（批量 ACL 刷新） |
| `reconcile.py` | 三方计数对账（PG vs Milvus vs ES） |
| `cli.py` | `--doc-id/--batch/--source/--reconcile/--refresh-acl/--fake/--sqlite` |

**可索引口径**（progress §7.5 H2/H4）：`NOT is_parent AND NOT is_duplicate AND
chunk_type != 'figure' AND doc.is_current`。parent 只回填、figure 噪声、dup 冗余，均不索引。

**索引单元文本**含 H1 面包屑标题前缀（progress §7.5 H1），embed 单元携带章节语义。

**sparse 现状**（progress §5.10⑥ / B1）：vanilla TEI 不暴露 BGE-M3 SPLADE sparse
（`/embed_sparse` 返 424），故 `index_enable_sparse=False`——**M3 走 Milvus 纯 dense
+ ES BM25 提供词法信号**。Milvus 未建 sparse 字段；库内 dense+sparse RRF 待 FlagEmbedding
sparse 服务就位。dense 度量 `metric=IP`，靠 TEI `normalize=true` 使 IP≈cos。

**ACL 字段**（progress B1）：ES 的 `acl_groups` 是**易变**细过滤字段（三层 ACL 第 2 层），
其值 = `documents.acl_groups`（由 `doc_acl` 权威表经 `acl_seed.sync_acl_groups` 回填）。
**acl_groups 不进 Milvus**（改标量=整行重插，违背红线2 撤销<5s）；Milvus 只做稳定粗过滤
（tenant_id/classification）。故 Milvus dense 命中须在检索期由 ES/PG 复核组权限（见 retrieval/ B2）。

CLI（真跑需 Milvus/ES/TEI 就位；`--fake` 走内存索引离线冒烟）：
```
python -m index.cli --batch --limit 2000      # 全量索引
python -m index.cli --reconcile               # 对账
python -m index.cli --refresh-acl             # 刷 ES acl_groups（不重 embed；先跑 acl_seed 回填）
python -m index.cli --batch --source github --fake --sqlite t.db  # 离线冒烟
```

## 后续阶段交付物（v2 §4）

### 双索引（设计文档 §5.1）

| 索引 | 引擎 | 内容 |
|---|---|---|
| 向量索引 | Milvus | dense（1024 维 HNSW）+ sparse（BGE-M3 双输出） |
| 全文索引 | Elasticsearch | BM25 + ik_max_word + acl_groups |

### Milvus collection schema（v2 §4.1）

- 粗过滤字段（当前实现）：doc_id / tenant_id / classification（稳定字段）。设计另留 dept，
  M4 粗过滤如需按部门再加列（当前 acl_seed 不产出 dept，未建）
- **易变 acl_groups 不进 Milvus**（改标量=整行重插，权限变更灾难）
- dense：HNSW M=16 efConstruction=200，metric=IP（向量 L2 归一 → IP≈cos）
- sparse：SPARSE_INVERTED_INDEX（设计目标；当前 `index_enable_sparse=False`，未建，见上"sparse 现状"）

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

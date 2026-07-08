# index/ —— embedding + 双索引写入 + 对账

> v2 §4 · 设计文档第 5 章 · 里程碑 **M3**（W3–W6）

消费 parse 产出的 chunk，构建双索引并保证一致性。

## M0 现状

占位，无业务代码。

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

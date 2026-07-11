# retrieval/ —— 检索与生成服务（FastAPI）

> v2 §5 · 设计文档第 5 章 · 里程碑 **M4**（W4–W8）

系统的核心服务模块。承载混合检索、rerank、grep 工具、查询理解、生成与引用溯源。

## M0 现状

仅 `main.py`，提供 `/` 与 `/health` 端点，用于基座健康检查验证（DoD #1）。

```bash
uvicorn retrieval.main:app --reload
curl http://localhost:8000/health
# {"status":"ok","app":"kb-system retrieval","version":"0.1.0", ...}
```

## 后续阶段交付物（v2 §5）

| 子项 | 章节 | 说明 |
|---|---|---|
| 混合检索管线 `retrieve()` | §5.1 | **单层跨引擎 RRF**：Milvus dense ⊕ ES BM25（progress §5.10⑥：sparse 服务未就位，库内 dense+sparse RRF 待 FlagEmbedding），见 main.py TODO |
| RRF 融合 | §5.1 | `score(d)=Σ 1/(k+rank_i(d))`，k=60 起步，golden set 调参 |
| agentic grep 工具 | §5.3 | ripgrep + ACL 视图，编号/错误码/代码符号类查询触发 |
| 查询理解 | §5.2 | rewrite（多轮指代消解）、HyDE（rerank 低分时二次检索），按需启用 |
| 生成与引用溯源 | §5.4 | 编号引用 + 引用后校验（NLI+重叠）+ 拒答策略 |
| 三层 ACL 接入 | §6.1 | 调用 authz.coarse_scope / authz.check |

### ⚠ B2：Milvus dense 命中的 ACL 复核（M4 硬约束，progress B2）

Milvus 只存稳定粗过滤字段（tenant_id / classification），**不存易变 acl_groups**（红线2 撤销<5s）。
因此纯向量命中**只经过了粗过滤**，未按用户组过滤——`retrieve()` 必须对 Milvus 命中做**检索后组权限复核**，
否则「同租户、同密级、错组」的文档会泄漏（违反 M5 越权 0 泄漏）。落地方式（择一）：

1. **ES 细过滤集求交**：对 dense 候选的 chunk_id，用 ES 带 `acl_groups ∈ 用户组` 的 filter 复查存在性；
2. **PG 兜底 join**：dense 候选 doc_id join `doc_acl`×`user_groups`（第 3 层，权威、实时）。

RRF 融合**在 ACL 过滤之后**执行（先各路 ACL 收敛再融合排序），避免被过滤项占据 rank 位。
ES BM25 一路天然带 `acl_groups` filter；Milvus 一路必须补这一步。

## M4 DoD（v2 §5.1）

- golden set 上 recall@10 ≥0.90、MRR ≥0.75
- 端到端 p95（不含生成流式）<1.5s
- grep 工具通过编号类查询用例集（50 条）准确率 ≥95%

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
| 混合检索管线 `retrieve()` | §5.1 | Milvus dense+sparse 库内 RRF + ES BM25 跨引擎 RRF，见 main.py TODO |
| RRF 融合 | §5.1 | `score(d)=Σ 1/(k+rank_i(d))`，k=60 起步，golden set 调参 |
| agentic grep 工具 | §5.3 | ripgrep + ACL 视图，编号/错误码/代码符号类查询触发 |
| 查询理解 | §5.2 | rewrite（多轮指代消解）、HyDE（rerank 低分时二次检索），按需启用 |
| 生成与引用溯源 | §5.4 | 编号引用 + 引用后校验（NLI+重叠）+ 拒答策略 |
| 三层 ACL 接入 | §6.1 | 调用 authz.coarse_scope / authz.check |

## M4 DoD（v2 §5.1）

- golden set 上 recall@10 ≥0.90、MRR ≥0.75
- 端到端 p95（不含生成流式）<1.5s
- grep 工具通过编号类查询用例集（50 条）准确率 ≥95%

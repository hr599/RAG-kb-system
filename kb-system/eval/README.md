# eval/ —— golden set + 评估脚本

> v2 §8 · 设计文档（贯穿）· W6 起持续，里程碑 **M4/M5 依赖**

门禁式质量控制的载体。产出《测试报告》的数据来源。

## M0 现状

占位，无业务代码。

## 后续阶段交付物（v2 §8）

### Golden set 构建 SOP（v2 §8.1）

1. 合成：RAGAS TestsetGenerator 分层抽样生成 600 候选 QA
2. 人工校对：2 人交叉审核收敛到 **300 条**；配比 30% 导航 / 50% 信息 / 20% 语义
3. 专项集：编号/精确串 50 条（grep）、表格 40 条、多跳 50 条、拒答陷阱 30 条
4. 版本化：`eval/golden/v1.jsonl`，月度用差评查询迭代

### 指标门禁 + CI 集成（v2 §8.2）

| 指标 | 门禁值 | 触发 |
|---|---|---|
| recall@10 / MRR | ≥0.90 / ≥0.75 | 检索 PR 冒烟 50 条；nightly 全量 300 |
| faithfulness | ≥0.85 | nightly + 发版前 |
| answer relevancy | ≥0.80 | nightly + 发版前 |
| 拒答正确率 | ≥0.90 | 发版前 |

DeepEval 以 pytest 断言进 CI，**门禁不过挂 PR**。

### 性能压测（v2 §8.3）

- 服务层（Locust）：纯检索 50 并发 p95 <1.5s；端到端流式 20 并发首 token <2s；峰值 2× 持续 10 min
- 容量轨（VectorDBBench + 合成向量）：Milvus 灌 5000 万×1024 维，HNSW-FP32 vs SQ8

### 安全测试（v2 §8.4）

注入对抗集（直接 30 + 文档间接 20 + PoisonedRAG 5）+ 越权矩阵 + PII 泄漏抽查（含 PII 问答 100 次，PII 明文出现 = 0）。

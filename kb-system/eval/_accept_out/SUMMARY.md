# M4 价值验收真跑证据（§5.34, 2026-07-13, 连本机 8 服务栈）

## 分层 golden 指标（chunk 粒度为门禁基准）
评估结果（information.jsonl, n=151）: {'n': 151, 'n_doc': 151, 'n_chunk': 151, 'recall@10_doc': 0.8742, 'mrr_doc': 0.7524, 'ndcg@10_doc': 0.7816, 'recall@10_chunk': 0.8278, 'mrr_chunk': 0.6096, 'ndcg@10_chunk': 0.6625}
评估结果（table.jsonl, n=40）: {'n': 40, 'n_doc': 40, 'n_chunk': 40, 'recall@10_doc': 0.975, 'mrr_doc': 0.8592, 'ndcg@10_doc': 0.8873, 'recall@10_chunk': 0.925, 'mrr_chunk': 0.7644, 'ndcg@10_chunk': 0.8036}
评估结果（navigation.jsonl, n=89）: {'n': 89, 'n_doc': 89, 'n_chunk': 0, 'recall@10_doc': 0.8876, 'mrr_doc': 0.7485, 'ndcg@10_doc': 0.7831}
评估结果（semantic.jsonl, n=60）: {'n': 60, 'n_doc': 60, 'n_chunk': 60, 'recall@10_doc': 0.6667, 'mrr_doc': 0.5706, 'ndcg@10_doc': 0.5933, 'recall@10_chunk': 0.5667, 'mrr_chunk': 0.4602, 'ndcg@10_chunk': 0.4859}
评估结果（grep_smoke.jsonl, n=5）: {'n': 5, 'n_doc': 5, 'n_chunk': 5, 'recall@10_doc': 0.9333, 'mrr_doc': 0.9, 'ndcg@10_doc': 0.8702, 'recall@10_chunk': 0.7, 'mrr_chunk': 0.5686, 'ndcg@10_chunk': 0.6208, 'grep_accuracy': 1.0}

## 瓶颈定位 recall@50 vs @10
评估结果（information.jsonl, n=151）: {'n': 151, 'n_doc': 151, 'n_chunk': 151, 'recall@50_doc': 0.9205, 'mrr_doc': 0.7545, 'ndcg@50_doc': 0.7921, 'recall@50_chunk': 0.8808, 'mrr_chunk': 0.6124, 'ndcg@50_chunk': 0.6747}
评估结果（semantic.jsonl, n=60）: {'n': 60, 'n_doc': 60, 'n_chunk': 60, 'recall@50_doc': 0.7333, 'mrr_doc': 0.5747, 'ndcg@50_doc': 0.6096, 'recall@50_chunk': 0.6, 'mrr_chunk': 0.4618, 'ndcg@50_chunk': 0.4933}

## HyDE A/B（semantic 60）
=== 汇总 ===
指标                     baseline       hyde      delta
recall@10_chunk          0.5667     0.5833    +0.0166
mrr_chunk                0.4602     0.4768    +0.0166
ndcg@10_chunk            0.4859     0.5026    +0.0167

HyDE 救回 1 条查询，丢失 0 条
HyDE 救回 1 条查询，丢失 0 条

## p95 压测（真实分布 golden，单 4050）
门禁未通过：p95 > 1.5s 的梯度：c=10(p95=1.565s), c=20(p95=3.114s)
  concurrency=  1 | n= 100 p50=    283ms p95=    375ms p99=    392ms mean=    296ms max=    508ms | fail=0
  concurrency=  5 | n= 100 p50=    510ms p95=    691ms p99=    923ms mean=    534ms max=    956ms | fail=0
  concurrency= 10 | n= 100 p50=   1159ms p95=   1565ms p99=   1600ms mean=   1225ms max=   1641ms | fail=0
  concurrency= 20 | n= 100 p50=   2157ms p95=   3114ms p99=   3381ms mean=   2279ms max=   3679ms | fail=0

---

# §5.35 always-on HyDE 融合臂 A/B（off vs always，诚实负结果）

| 子集 | recall@10_chunk off→always | rescued/lost |
|---|---|---|
| semantic (60) | 0.5667 → 0.5667 (+0.000) | 3 / 3 |
| information_sample (38) | 0.8158 → 0.7632 (-0.053) | 0 / 2 |
| table (40) | 0.9250 → 0.8250 (-0.100) | 0 / 4 |

结论：三层全退化、全局净负 → always 不采纳默认（保留 config toggle）。根因疑含 semantic golden 标注天花板。

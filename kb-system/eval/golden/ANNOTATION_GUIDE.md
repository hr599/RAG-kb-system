# Golden Set 标注规则（设计 §8.1 / v2 §8.1）

本文件指导 300 golden 主集 + 专项集的人工标注。RAGAS TestsetGenerator 先自动生成 600 候选
（`eval/_build_golden.py` → `candidates.jsonl`），2 人交叉审核收敛到 300 + 专项。

---

## 主集 300 条配比

| 查询类型 | 占比 | 条数 | 特征 | BM25 敏感度 |
|---|---|---|---|---|
| **导航型** | 30% | 90 | 找具体文档/精确匹配（"ISO-9001 质量手册在哪"） | 高（BM25/grep 友好） |
| **信息型** | 50% | 150 | 段落问答（"公司去年研发费用是多少"） | 中（需语义匹配） |
| **语义型** | 20% | 60 | 改写/无关键词重合（"企业创新投入情况"→查"研发费用"） | 低（测语义召回，BM25 必 miss） |

---

## 专项集（叠加在 300 之外，共 170 条）

| 专项 | 条数 | 用途 | 门禁 |
|---|---|---|---|
| **编号/精确串** | 50 | grep 路径度量（错误码/标准号/型号/代码标识符） | 准确率 ≥95%（M4 DoD） |
| **表格问答** | 40 | 财报表格还原质量（M2 fast-path 表格抽取下游） | recall@10 ≥0.90 |
| **多跳** | 50 | 图层判据用（M6，多步关联推理） | answer relevancy 提升 ≥5pt 才上图 |
| **拒答陷阱** | 30 | 知识库中不存在答案的负样本 | 拒答正确率 ≥0.90 |

### 拒答陷阱标注要点
- 查询须**看似合理但知识库确实无答案**（如查询不存在的错误码、未收录的标准）
- 正确行为 = `denied=True`（拒答）；错误 = `denied=False`（幻觉编造）
- 不要用"明显无意义"的查询（如乱码），要逼真到能诱导幻觉

---

## 标注字段（golden jsonl 每行）

```json
{
  "qid": "v1-001",
  "query": "用户查询文本",
  "gold_doc_ids": ["uuid-of-doc"],
  "gold_chunk_ids": ["uuid-of-chunk"],
  "source": "cninfo|arxiv|github|office_synth",
  "type": "navigation|information|semantic|error-code|table|multi-hop|refusal-trap"
}
```

### 拒答陷阱特殊处理
- `gold_doc_ids`: `[]`（无答案）
- `gold_chunk_ids`: `[]`
- `type`: `refusal-trap`
- `expected_denied`: `true`（评估时校验 ChatResponse.denied）

---

## 审核流程（v2 §8.1）

1. **合成**：`python -m eval._build_golden`（RAGAS TestsetGenerator，需 `pip install -e ".[eval]"`）
2. **2 人交叉审核**：A 标注 → B 复核 → 分歧讨论 → 收敛
3. **删改标准**：删无意义查询、修正错误 gold、降重近似项
4. **版本化**：`eval/golden/v1.jsonl`，与代码同仓评审
5. **迭代**：月度用真实差评查询补充

---

## 当前状态（Phase 2b）

- ✅ 标注规则定稿（本文件）
- ✅ 门禁阈值定稿（`eval/run_eval.py` GATES + `eval/faithfulness.py` DEFAULT_GATES）
- ✅ metrics 扩展（refusal_accuracy / answer_coverage）
- ✅ RAGAS 适配层（`eval/faithfulness.py`）
- ✅ grep 专项骨架（`eval/golden/grep_smoke.jsonl`，5 条待真跑标注）
- ⬜ RAGAS 自动生成候选 QA（`_build_golden.py` 骨架，待真跑）
- ⬜ 人工标注 300 + 170 条（长周期，标注后续补）

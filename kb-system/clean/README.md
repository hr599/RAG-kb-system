# clean/ —— 数据清洗环节

> 设计文档 §4 补充（清洗子环节）· 插入 M2 解析管线 B 点

现有计划原本没有独立的数据清洗环节（只有 SHA256 整文档去重 + M5 的 PII/安全清洗）。
本模块补上**文档级清洗**（去页眉页脚/去乱码/过滤空短）和 **chunk 级近似去重**（MinHash）。

## 插入位置：B 点（解析后、chunking 前）

```
[raw/] → 路由判定 → 解析产出 content.md + blocks.json (status=parsed)
                          │
                          ▼
              ★ clean.pipeline.clean_document ★   ← 本模块（文档级清洗）
                          │
                          ▼
              Chunking 六规则 (status=chunked)
                          │
                          ▼
              ★ clean.dedup.dedup_chunks ★        ← 本模块（chunk 近似去重）
                          │
                          ▼
              [M3: TEI embedding → Milvus + ES]
```

**为什么是 B 点**：A 点（解析前）是原始二进制不可靠清洗；C 点（chunk 后）已切片改动破坏 parent-child。B 点有明确的可读 markdown 输入，下游耦合最弱。

## 模块文件

| 文件 | 职责 |
|---|---|
| `rules.py` | 6 条文档级清洗规则（纯函数，输入/输出 markdown 字符串） |
| `pipeline.py` | 清洗管线编排（串接 rules + 丢弃判定 + 标志位记录） |
| `dedup.py` | chunk 级 MinHash + LSH 近似去重 |

## 6 条文档级清洗规则（rules.py）

| # | 规则 | 针对语料 | cleaning_flags 位 |
|---|---|---|---|
| 1 | 去重复页眉页脚（跨页高频重复行，≥3次） | cninfo 年报 | 1 |
| 2 | 去乱码/控制字符（零宽字符、Unicode 控制符、NFKC 规范化） | arxiv/cninfo PDF | 2 |
| 3 | 规整标题层级（修复破碎 H1–H3，保证 chunking 可用） | 全部 | — |
| 4 | 过滤空/过短文档（正文 <100 字符 → 整文档丢弃） | github 空 README | 4 |
| 5 | 去重复段落（文档内重复段保留首处） | office_synth/cninfo | — |
| 6 | 繁简归一（opencc 繁→简，可选，未装跳过） | cninfo 中文 | — |

**关键约束**：所有规则不得破坏 H1–H3 标题结构（chunking 规则1依赖）。

## chunk 级近似去重（dedup.py）

- MinHash + LSH，Jaccard 相似度 ≥0.85 视为近重复
- 每个近重复簇保留首个（确定性排序），其余 `is_duplicate=true` 不入索引
- chunks 表新增 `dedup_key`（MinHash 签名）+ `is_duplicate` 字段
- 依赖：`datasketch`（纯 Python）

## 数据承载

- `documents.cleaning_flags`（位标记，记录做了哪些清洗）
- `cleaning_discards` 表（与 parse_failures 解耦，不污染"失败率>3%暂停"逻辑）
- `chunks.dedup_key` / `chunks.is_duplicate`

## 设计约束

- **不动 M1**：清洗在 parsed 阶段（M2 之后），SHA256 去重在前，无冲突
- **不动 M5 的 PII/安全清洗**：那是检索后、prompt 前的安全侧，与本文档级清洗正交
- **不引入新 status 中间态**：原地覆盖 content.md，靠 cleaning_flags 区分
- **幂等**：cleaning_flags 非 0 表示已清洗，重跑跳过

## 测试

```bash
python -m pytest tests/test_clean_rules.py tests/test_clean_pipeline.py tests/test_dedup.py -v
# 32 用例（rules 18 + pipeline 8 + dedup 6），不依赖外部服务
```

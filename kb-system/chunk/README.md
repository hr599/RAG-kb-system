# chunk/ —— 切片管线（六规则 parent-child）

> 设计文档 §4.4 · v2 §3.2 · 里程碑 **M3 前置**（W3–W6）

消费已解析+清洗的 `content.md`，按六规则切成 parent-child chunk，写 `chunks` 表 +
`parsed/{doc_id}/chunks.jsonl`，`status → chunked`。是 M3 索引（embedding 双写）的输入。

## 为什么单独一个模块

设计 §1.3 模块表未列 `chunk/`（v2 把 chunking 归在"解析"阶段）。实际执行中 chunking
在 M2 未落地（progress §7.5 R1），移为 M3 头号前置。切分是解析（格式抽取）与索引
（embedding）之间独立的一步，故单列模块，平行 `ingest/parse/clean`，单一职责。

## 六规则（设计 §4.4 / v2 §3.2）

| # | 规则 | 实现 |
|---|---|---|
| 1 | MarkdownHeaderTextSplitter 按 H1–H3 切 section → parent（上限 3000 token） | `splitter._split_sections` + parent 截断 |
| 2 | section 内 RecursiveCharacterTextSplitter → child（512 token，overlap 15%） | `splitter._recursive_split` + `_merge_splits` |
| 3 | 表格整块（type=table）不拆行；超大表按行分块每块重复表头 | `_extract_blocks` + `_split_large_table` |
| 4 | 图片 `![](assets/..)` → chunk（type=figure），关联 asset 路径 | `_extract_blocks` figure 分支 |
| 5 | 代码按函数/类边界切（type=code） | `_split_code`（顶格关键字启发式） |
| 6 | child 记 parent_chunk_id → 回填 parent 上下文 | `core.chunk_one` seq→chunk_id 回填 |

## 关键实现决策

- **规则1/2 手写忠实等价，不引 langchain**：设计 §4.4 点名 LangChain 的 `MarkdownHeaderTextSplitter`
  / `RecursiveCharacterTextSplitter`。手写理由：切分器是稳定接口背后的内部实现，**下游（chunks
  表/index/dedup）产物一致、零影响**；两个 splitter 算法简单、可离线确定性单测；契合本仓零外部
  依赖风格。`splitter.py` 忠实复刻其分隔符递归 + 合并 + overlap 语义。
- **token 计数用 CJK 感知启发式**（`tokenizer.estimate_tokens`）：CJK 逐字≈1 token、拉丁~4 字符/token。
  chunk 大小是软目标，零依赖即可；可插拔，后续需与 embedding 精确对齐时替换为真 BGE tokenizer。
- **规则5 tree-sitter 延后**：设计写 tree-sitter 精确 AST 边界；本实现用顶格 `def/class/func/...`
  关键字启发式，对课题 1000 份 github 代码足够。真 tree-sitter 记为后续增强。
- **chunk 文本落 MinIO 而非 PG**：`chunks` 表无 text 列。每文档一个 `parsed/{doc_id}/chunks.jsonl`
  （避免 3.5 万个小对象），`md_uri = parsed/{doc_id}/chunks.jsonl#<seq>` 定位。M3 索引一次性读该
  jsonl；`clean.dedup` 的 `text_provider` 亦从此取（`core.make_chunk_text_provider`）。
- **C3 解（progress §7.5 R3）**：chunk 锚定**已清洗 content.md**（embedding/BM25/grep 的规范文本必须
  一致）。`blocks.json` 保留供 M4 引用溯源时**按文本近似定位页码**（非字节同步）。残留：精确 bbox
  高亮为近似——课题可接受。

## parent-child 语义

- **大 section**（正文 >1 child 或含表/图）：出 1 个 section parent（type=text，全文截断到 3000 token，
  供回填上下文）+ 若干 child（正文 512 粒度）+ 表/图块，child/表/图 的 `parent_chunk_id` 指向 parent。
- **小 section**（正文 ≤1 child、无表/图）：parent 即叶子，**不造重复 child**（避免 parent≈child 被
  dedup 误判）。
- 无标题文档（direct txt/md）→ 单一隐式 section，正文照常递归切。
- 代码文件（direct + 代码扩展名）→ 整档按边界切，不做 section。

## CLI 用法

```bash
# 切分单文档
python -m chunk.cli --doc-id <UUID>

# 批量切分某来源已解析文档
python -m chunk.cli --batch --source cninfo --limit 20

# 跨文档 chunk 近似去重（C 点，所有 chunk 落地后跑）
python -m chunk.cli --dedup

# 本地 sqlite 调试
python -m chunk.cli --doc-id <UUID> --sqlite test.db
```

幂等：`status=chunked/indexed` 自动跳过；重切先删旧 chunks 再重建。

## 模块文件

| 文件 | 职责 |
|---|---|
| `tokenizer.py` | token 估算（CJK 感知，可插拔） |
| `splitter.py` | 六规则切分核心（纯函数，无 DB/IO）：`split_document`/`ChunkSpec`/`ChunkConfig` |
| `core.py` | `chunk_one()` 单文档原子单元 + `get_parsed_doc_ids` + `make_chunk_text_provider` |
| `runner.py` | 批处理编排（失败率 >3% 暂停，镜像 parse/runner） |
| `cli.py` | CLI 入口（`--doc-id/--batch/--source/--limit/--dedup/--sqlite`） |

## 测试

```bash
python -m pytest tests/test_chunk_tokenizer.py tests/test_chunk_splitter.py \
  tests/test_chunk_core.py tests/test_chunk_runner.py -v
# 不依赖外部服务（sqlite + InMemoryParsedStorage）
```

## 范围边界（本模块不做）

- 不写 Milvus/ES（M3 下一子步：embedding 双写 + 对账，`index/`）。
- 不引 langchain / 真 BGE tokenizer / tree-sitter（均刻意简化，见上）。
- 不做 Contextual Retrieval（设计定为试点期可选增强）。
- 不加 DB 迁移（`chunks` 表 0001 已含所需列）。

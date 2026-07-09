# parse/ —— 解析路由 + 解析器 + 批处理编排

> v2 §3 · 设计文档第 4 章 · 里程碑 **M2**(W2–W5)

文档解析是全链路的**长杆**(决定整体进度),必须最早启动。

## M2 当前状态(2026-07-09)

**骨架 + VLM path 已落地,48 单测全过。** 驱动方式:**SSH 批处理**(非 Celery)。

因实际部署是「本机 PG/MinIO + AutoDL 云 GPU 分离」架构,云机是一次性实例,常驻
Celery broker 不划算;MinerU 一次性跑完(~1-2h),SSH 推送→远端解析→拉回最贴合现实。

| 组件 | 状态 | 文件 |
|---|---|---|
| 路由判定(ext/mime → 5 条路径,PDF 文本层检测) | ✅ | `router.py` |
| ParsedStorage 协议 + MinioParsedStorage + 内存 mock | ✅ | `storage.py` |
| parse_one() 单文档原子单元 + 失败处理(parse_failures) | ✅ | `core.py` |
| VLM path(SSH 驱动云 GPU 跑 MinerU) | ✅ | `parsers/vlm.py` |
| 批处理编排 + 失败率 >3% 暂停 | ✅ | `runner.py` |
| CLI(--doc-id / --batch / --route-only) | ✅ | `cli.py` |
| fast / native / mail / direct(CPU 路径) | ⬜ 后续第二批 | `parsers/` 待补 |

## 模块文件

| 文件 | 职责 |
|---|---|
| `router.py` | 路由判定(纯函数,5 条路径 + PDF 文本层检测) |
| `storage.py` | ParsedStorage 协议 + MinioParsedStorage(parsed 桶读写) + parsed_object_key |
| `core.py` | parse_one() 原子单元:取 raw → 路由 → 解析 → 写 parsed + status 流转 |
| `parsers/__init__.py` | Parser 协议 + ParsedOutput + ParseError(错误分类) |
| `parsers/vlm.py` | VLM/MinerU 解析器(scp 推 → ssh 跑 MinerU → scp 拉回) |
| `runner.py` | 批处理编排 + 失败率监控(>3% 暂停) |
| `cli.py` | CLI 入口(照 ingest/connectors/cli_util.py 风格) |

## 双路解析路由(v2 §3.1,吞吐关键)

| 输入 | 判定 | 路由 | 工具 | 状态 |
|---|---|---|---|---|
| PDF 有文本层(字符占比 >70%) | PyMuPDF 抽样检测 | **fast path** | PyMuPDF | ⬜ |
| PDF 扫描件/复杂版面/公式密集 | 文本层不达标 | **VLM path** | MinerU 2.5(云 GPU) | ✅ |
| docx/pptx/xlsx | 原生格式 | **native path** | python-docx/pptx/openpyxl | ⬜ |
| 图片 png/jpg | — | **VLM path** | MinerU OCR | ✅(同 vlm) |
| 邮件 eml/msg | — | **mail path** | mailparser(附件递归回路由) | ⬜ |
| 代码/纯文本/markdown | — | **direct** | 原文透传 | ⬜ |

约 50–60% 走 fast/native/direct(CPU),40–50% 进 GPU——1000 份规模下优先选数字原生 PDF,
约 80% 走 fast path,仅约 200 份进 GPU(v2.1 规模调整)。

## SSH 批处理工作流(本机 + 云 GPU 分离)

```
本机 (PG + MinIO)                           AutoDL 云 GPU (RTX 4090 24G)
┌─────────────────────────┐                ┌──────────────────────┐
│ 1. 查 status=ingested   │                │                      │
│ 2. scp 推原始 PDF ──────┼───────────────▶│                      │
│ 3. ssh 触发解析 ─────────┼───────────────▶│ 4. mineru -p x.pdf   │
│                         │                │    -o out/ -m auto   │
│ 6. 写 MinIO parsed/     │◀───────────────│ 5. scp 拉回结果       │
│    + PG status=parsed   │                │                      │
└─────────────────────────┘                └──────────────────────┘
```

云 GPU 连接:`~/.ssh/config` 的 `autodl-gpu` Host(SSH 公钥免密)。

## 失败处理(v2 §3.4)

超时(单文档 >10 min)→ `status=failed` + `parse_failures` 表 + 复核队列;
失败率 >3% 暂停批处理(`runner.py` 实时监控)。
错误分类:`encrypted_pdf / corrupted / oversized / timeout / unknown`。

## 清洗环节(B 点:解析后、chunking 前)

解析产出 `content.md` 后、chunking 前,插入数据清洗(见 `clean/` 模块):

- **文档级清洗**(`clean.pipeline.clean_document`):去重复页眉页脚、去乱码/控制字符、
  规整标题层级、过滤空/过短文档、去重复段落、繁简归一
- **chunk 级近似去重**(`clean.dedup.dedup_chunks`,chunking 后):MinHash + LSH
- 丢弃件入 `cleaning_discards` 表(与 parse_failures 解耦);清洗标志位记 `documents.cleaning_flags`

**接口契约**:parse 的 MinioParsedStorage 是 clean 的 ParsedStorage 协议超集
(clean 只用 read/write_content_md),clean 无需改动。

## 配置(ingest/config.py + .env.example)

```ini
PARSE_DOC_TIMEOUT_SEC=600       # 单文档超时(10min)
PARSE_MAX_FAILURE_RATE=0.03     # 失败率阈值(3%)
PARSE_PDF_TEXT_RATIO=0.7        # fast/VLM 分流阈值
PARSE_SSH_HOST=autodl-gpu       # 云 GPU SSH Host 别名
PARSE_REMOTE_WORKDIR=/root/parse-work
```

## CLI 用法

```bash
# 单文档解析(连云 GPU,真实跑)
python -m parse.cli --doc-id <UUID>

# 批量解析某来源
python -m parse.cli --batch --source cninfo --limit 20

# 仅路由判定(不实际解析,看路由分布)
python -m parse.cli --batch --route-only --limit 100

# 本地 sqlite 调试
python -m parse.cli --doc-id <UUID> --sqlite test.db
```

## 测试

```bash
python -m pytest tests/test_parse_router.py tests/test_parse_storage.py tests/test_parse_core.py tests/test_parse_runner.py -v
# 48 用例(router 21 + storage 11 + core 11 + runner 4 + 1 协议兼容),不依赖外部服务
```

## M2 DoD(v2 §3)

- ≥97% 文档 status ≥ parsed
- 抽检 200 篇:正文可读率 ≥95%、表格还原 ≥85%、标题层级 ≥90%
- 全部失败件有错误分类

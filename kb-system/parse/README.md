# parse/ —— 解析路由 + worker

> v2 §3 · 设计文档第 4 章 · 里程碑 **M2**（W2–W5）

文档解析是全链路的**长杆**（决定整体进度），必须最早启动。

## M0 现状

占位，无业务代码。

## 后续阶段交付物（v2 §3）

### 双路解析路由（v2 §3.1，吞吐关键）

| 输入 | 路由 | 工具 |
|---|---|---|
| PDF 有文本层（字符占比 >70%） | **fast path** | PyMuPDF |
| PDF 扫描件/复杂版面/公式密集 | **VLM path** | MinerU 2.5 |
| docx/pptx/xlsx | **native path** | python-docx/pptx/openpyxl |
| 图片 png/jpg | **VLM path** | MinerU OCR / Qwen-VL |
| 邮件 eml/msg | **mail path** | mailparser（附件递归回路由表） |
| 代码/纯文本/markdown | **direct** | 原文透传 |

约 50–60% 走 fast/native/direct（CPU），40–50% 进 GPU 队列——这是单机 4090 扛住 10 万文档的前提。

### MinerU worker（v2 §3.2）

```bash
celery -A parse.tasks worker -Q gpu_parse -c 1 --pool=solo   # 每张 4090 1 实例
celery -A parse.tasks worker -Q cpu_parse -c 8               # fast/native
```

吞吐：10 万文档 × 20 页 ≈ 90 万页进 GPU；4090 约 1–1.5 页/s → 单卡 7–10 天。

### Chunking 规则（v2 §3.3）

MarkdownHeader 切 section（parent，≤3000 token）→ RecursiveCharacterTextSplitter（child，512 token，overlap 15%）；表格/图片/代码专项；child 记 `parent_chunk_id`。

### 失败处理（v2 §3.4）

超时（单文档 >10 min）→ `status=failed` + `parse_failures` 表 + 复核队列；失败率 >3% 暂停。

## M2 DoD（v2 §3）

- ≥97% 文档 status ≥ parsed
- 抽检 200 篇：正文可读率 ≥95%、表格还原 ≥85%、标题层级 ≥90%
- 全部失败件有错误分类

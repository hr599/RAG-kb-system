# .ci/ —— 持续集成

> v2 §1.3 · 设计文档（贯穿）

CI 已落地（progress §5.24）。两个 workflow 在仓库根 `.github/workflows/`：
- **ci.yml**：push/PR 触发，跑 lint + 单测（550 用例，sqlite 内存库，不需要 docker 栈）
- **nightly.yml**：每天 UTC 18:00 定时 + 手动触发，跑 lint + 单测 + migration DDL 离线生成

⚠ **边界**：GitHub Actions runner 在云端，连不到本机 docker 栈（PG/Milvus/ES/TEI）。
连栈检查（`reconcile --job` / `eval --gate --smoke` / `load_test` / HyDE A/B）需在本机
docker 栈在线时手动跑——这些是"开发者本机"职责，不放云端。

## 本地运行（与 CI 同款）

```bash
cd kb-system
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

## 退出码约定（§5.24 三段区分）

CI/cron 据退出码区分失败类型。所有 `main()` 遵循：

| 退出码 | 语义 | 典型场景 |
|---|---|---|
| 0 | 成功 | 评估完成；带 `--gate` 则门禁通过 |
| 1 | 输入/配置错误 | golden 文件不存在、编程 bug |
| 2 | 门禁/对账失败 **或** argparse 参数缺失 | 指标低于阈值、全 N/A 兜底、三方不一致；`parser.error()`（参数缺失）按 argparse 标准库行为也走 2 |
| 3 | 基础设施错误 | 连不上 PG/Milvus/ES/TEI，评估/对账无法进行 |

> 注：argparse 的 `parser.error()` 硬编码退出码 2（标准库行为）。参数缺失（如未传
> `--golden`）走 `parser.error()` → 退出 2，与"门禁失败"撞码。这是 argparse 固有行为，
> 不强行对抗标准库；CI 判定时退出码 2 统一视为"需人工介入"（门禁失败或参数错都需看日志）。
> 退出码 3（基础设施）与 0（成功）语义独立，CI 可据 3 单独告警"栈挂了"。

## 阶段七：检索质量门禁（v2 §8.2，连栈后接入）

当检索/索引能力就绪后，在 CI 增加（需本机栈，不放云端 runner）：

| 门禁 | 工具 | 触发 |
|---|---|---|
| recall@10 / MRR ≥0.90/0.75 | 自研脚本 | 检索配置类 PR：50 条冒烟；nightly：全量 300 |
| faithfulness ≥0.85 | RAGAS/DeepEval（judge=chat-main） | nightly + 发版前 |
| answer relevancy ≥0.80 | 同上 | 同上 |
| 拒答正确率 ≥0.90 | 陷阱集 | 发版前 |

接入位置：`eval/` 模块产出脚本，CI job 调用 `uv run pytest eval/`。

## 配置文件

| 文件 | 作用 |
|---|---|
| `ruff.toml` | Ruff 配置（CI 单独引用副本；权威副本在 pyproject.toml） |


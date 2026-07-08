# .ci/ —— 持续集成

> v2 §1.3 · 设计文档（贯穿）

M0 阶段：CI 跑通 **lint + 单测**（v2 §1.3 DoD #4）。
阶段七（W6+）接入**检索质量门禁**（v2 §8.2）。

## M0 CI 流水线

M0 的 CI 只做两件事：lint（Ruff）、单测（pytest）。

### 本地运行

```bash
uv sync --extra dev
uv run ruff check .
uv run ruff format --check .
uv run pytest
```

### GitHub Actions 示例（.github/workflows/ci.yml，按需启用）

```yaml
name: ci
on:
  push:
    branches: [main]
  pull_request:

jobs:
  lint-test:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
      - uses: astral-sh/setup-uv@v3
      - run: uv sync --extra dev
      - name: Ruff lint
        run: uv run ruff check .
      - name: Ruff format check
        run: uv run ruff format --check .
      - name: pytest
        run: uv run pytest
```

> M0 阶段仓库根尚无 `tests/`，pytest 会报"no tests collected"但不失败（exit 0）。
> 首个单测随 M1 业务代码引入。

## 阶段七：检索质量门禁（v2 §8.2，W6+ 接入）

当检索/索引能力就绪后，在 CI 增加：

| 门禁 | 工具 | 触发 |
|---|---|---|
| recall@10 / MRR ≥0.90/0.75 | 自研脚本 | 检索配置类 PR：50 条冒烟；nightly：全量 300 |
| faithfulness ≥0.85 | RAGAS/DeepEval（judge=chat-main） | nightly + 发版前 |
| answer relevancy ≥0.80 | 同上 | 同上 |
| 拒答正确率 ≥0.90 | 陷阱集 | 发版前 |

DeepEval 以 **pytest 断言**形式进 CI，门禁不过直接挂 PR——检索参数（RRF k、top-k、rerank 阈值）的每次调整都有回归保护。

接入位置：`eval/` 模块产出脚本，CI job 调用 `uv run pytest eval/`。

## 配置文件

| 文件 | 作用 |
|---|---|
| `ruff.toml` | Ruff 配置（CI 单独引用副本；权威副本在 pyproject.toml） |

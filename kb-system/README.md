# kb-system

> 企业海量文档智能知识管理系统（基于 RAG）—— 代码仓库
>
> 设计依据：《企业海量文档智能知识管理系统-项目设计文档》
> 实施依据：《RAG企业知识管理系统实施流程_v2》（下称 **v2**）

本仓库是课题四项交付物中的"**系统本体**"。技术选型、阶段划分、数值指标均以 v2 为唯一权威。

---

## 仓库结构（v2 §1.3）

```
kb-system/
├── ingest/         # 连接器 + 入库（M1，v2 §2）
├── parse/          # 解析路由 + worker（M2，v2 §3）
├── index/          # embedding + 双索引写入 + 对账（M3，v2 §4）
├── retrieval/      # 检索服务 FastAPI（M4，v2 §5）← M0 起 /health 可跑
├── authz/          # 权限服务（M5，v2 §6）
├── eval/           # golden set + RAGAS/DeepEval（M6+，v2 §8）
├── deploy/         # docker-compose / litellm 配置 / k8s / vllm（v2 §1.1、§1.2）
└── .ci/            # lint + 单测 + 检索质量门禁（v2 §1.3）
```

---

## M0 基座（当前阶段，W1–W2）

M0 目标：基础设施栈可启动、LLM 双轨网关打通、embedding 自托管可返回 1024 维向量、CI 跑通 lint+单测。

### M0 DoD（v2 §1.3）逐条对照

| # | DoD 条目 | 验证方式 |
|---|---|---|
| 1 | compose 栈全部健康检查通过 | `docker compose -f deploy/docker-compose.infra.yml ps`，所有服务 `healthy` |
| 2 | `curl litellm/v1/chat/completions` 走通云 API | 见 `deploy/README.md` 验证命令 |
| 3 | TEI embedding 返回 1024 维向量 | 见 `deploy/README.md` 验证命令 |
| 4 | CI 跑通 lint + 单测 | `ruff check . && pytest`（见 `.ci/README.md`） |

### 快速启动

```bash
# 1. 配置环境变量
cp .env.example .env        # 按需改本地密码；DEEPSEEK_API_KEY 留空（见下）
export DEEPSEEK_API_KEY="你的真实key"   # 切勿写进项目文件，仅宿主环境变量

# 2. 启动基础设施栈
docker compose -f deploy/docker-compose.infra.yml up -d

# 3. 安装 ES ik 分词器（首次启动后执行一次，见 deploy/README.md）
docker compose -f deploy/docker-compose.infra.yml exec elasticsearch \
  bin/elasticsearch-plugin install analysis-ik

# 4. 健康检查（M0 DoD 验证）
docker compose -f deploy/docker-compose.infra.yml ps
# 逐条验证命令见 deploy/README.md

# 5. 检索服务（M0 仅 /health）
uv sync --extra dev         # 或 pip install -e ".[dev]"
uvicorn retrieval.main:app --reload
curl http://localhost:8000/health
```

### 开发环境

```bash
# 依赖管理用 uv（https://docs.astral.sh/uv/）
uv sync --extra dev
uv run ruff check .
uv run ruff format .
uv run pytest
```

---

## 三条不可碰的红线（全文反复引用）

1. **公开语料铁律**：开发期（W1–W9）只用公开语料，真实企业数据仅私有化切换（W10+）后才接入（v2 §2.1、§9.4）。
2. **权限撤销即时生效**：安全侧唯一不可妥协的方向性要求（<5s，v2 §6.1）。
3. **图层先判据后建图**：多跳关联占比 >10% 才启动（v2 §7.1）。

---

## 后续阶段交付物对照

| 阶段 | 模块 | 里程碑 | 内容 |
|---|---|---|---|
| 〇 基座 | deploy/ · .ci/ | **M0（当前）** | 基础设施栈 + Gateway + CI |
| 一 数据 | ingest/ | M1 | 语料池构建 + 入库规范（≥10 万 manifest） |
| 二 解析 | parse/ | M2 | 解析路由 + chunking 管线 |
| 三 索引 | index/ | M3 | 双索引构建 + 增量对账 |
| 四 检索生成 | retrieval/ | M4 | 混合检索 + rerank + grep + 引用 |
| 五 权限安全 | authz/ | M5 | 三层 ACL + PII + 注入防御 + 审计 |
| 六 图层 | (待定) | M6 | LightRAG + Neo4j（条件启动） |
| 七 评估 | eval/ | 持续 | golden set + CI 门禁 + 压测 |
| 八 私有化 | deploy/ | M7/M8 | vLLM + 影子评估 + 金丝雀 |
| 九 上线 | deploy/ · .ci/ | M9 | 监控 + 漂移 + 反馈闭环 |

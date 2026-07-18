# deploy/ —— 部署配置

本目录含基础设施栈、LLM 网关配置。生产期（W10+）在此追加 `k8s/`、`vllm/` 子目录。

| 文件 | 作用 | 对应 |
|---|---|---|
| `docker-compose.infra.yml` | 开发期单机全栈（8 服务） | v2 §1.1 / 设计文档 §9.1 |
| `litellm_config.yaml` | LLM 双轨配置（切换唯一开关点） | v2 §1.2 / 设计文档 §9.1 |

---

## 启动顺序

```bash
# 0. 拷贝占位配置（仅本地密码等，绝不含云 API key）
cp .env.example .env   # 按需改 PG/MinIO/ES 密码；DEEPSEEK_API_KEY 留空

# 1. 在宿主注入 DeepSeek API key（切勿写进任何项目文件）
export DEEPSEEK_API_KEY="你的真实key"
#    持久化（可选，写到家目录而非项目目录）：
#    echo 'export DEEPSEEK_API_KEY="你的真实key"' >> ~/.bashrc && source ~/.bashrc

# 2. 启动全栈（compose 自动把 $DEEPSEEK_API_KEY 透传进 litellm 容器）
docker compose -f deploy/docker-compose.infra.yml up -d

# 3. 查看启动状态（等所有服务变 healthy）
docker compose -f deploy/docker-compose.infra.yml ps
```

> 若未 `export DEEPSEEK_API_KEY`，第 2 步会直接报错退出（compose 用 `${DEEPSEEK_API_KEY:?}` 强制要求），避免空 key 静默失败。

服务启动有依赖链：`postgres` / `redis` / `minio` / `elasticsearch` / `milvus` 并行起 → `litellm` 等 redis healthy 后起 → `tei-embed` / `tei-rerank` 需下载权重，首次启动较慢（5–15 min）。

### 密钥安全说明

| 项 | 做法 |
|---|---|
| 真实 `DEEPSEEK_API_KEY` | 只存在宿主环境变量（`export` 或 `~/.bashrc`），**不写进任何项目文件** |
| `litellm_config.yaml` | 用 `os.environ/DEEPSEEK_API_KEY` 占位，运行时读取 |
| `docker-compose.infra.yml` | 用 `${DEEPSEEK_API_KEY:?}` 占位 + 防呆，compose 自动透传 |
| `.env.example` | `DEEPSEEK_API_KEY=` 留空，仅作文档；`.env` 被 `.gitignore` 忽略 |
| `LITELLM_MASTER_KEY` | 内部网关虚拟 key，默认占位值，生产期替换；非云密钥 |

---

## 已验证注意事项（实战踩坑记录）

M0 实跑验证中确认的要点，已固化在 compose 配置中：

| # | 问题 | 现象 | 已固化的修复 |
|---|---|---|---|
| 1 | Milvus standalone 嵌入式 etcd panic | 容器反复重启（exit 134），日志 `InitEtcdServer` 空指针 panic | `deploy/embedEtcd.yaml` 挂载到 `/milvus/configs/embedEtcd.yaml`（缺此文件则 etcd 初始化崩溃）+ 配置 `MINIO_BUCKET_NAME/ROOT_PATH` |
| 2 | LiteLLM 容器无 curl | healthcheck 用 `CMD curl` 失败，服务实际正常却显示 unhealthy | healthcheck 改用 `python -c "import urllib.request..."` 探活 |
| 3 | BGE-M3 权重首次下载慢 | TEI 首启 5–15 min，因 `model.safetensors` 在 HF 上 404，回退下 `pytorch_model.bin`（~2.4GB） | 现象，非错误；耐心等待或预下权重挂载 |
| 4 | DeepSeek-v4-pro 是推理模型 | 小 max_tokens（如 32）会全花在 reasoning，正文为空 | 开发期 chat 调用 max_tokens 建议 ≥512（或生产期换非推理档） |

---

## 首次启动后：安装 ES ik 分词器（v2 §1.1）

ik 是中文 BM25 质量的第一杠杆（v2 §4.2）。首次启动后执行一次：

```bash
# 安装 ik（版本须与 ES 版本一致：8.14.0）
docker compose -f deploy/docker-compose.infra.yml exec elasticsearch \
  bin/elasticsearch-plugin install \
  https://release.infinilabs.com/analysis-ik/stable/elasticsearch-analysis-ik-8.14.0.zip

# 重启 ES 使插件生效
docker compose -f deploy/docker-compose.infra.yml restart elasticsearch
```

验证：

```bash
curl -u "elastic:${ELASTICSEARCH_PASSWORD:-change-me}" \
  "http://localhost:9200/_analyze" -H 'Content-Type: application/json' -d'
  {"analyzer": "ik_max_word", "text": "企业海量文档智能知识管理系统"}'
# 应返回中文分词结果
```

---

## M0 DoD 验证命令

### DoD #1：compose 栈全部健康检查通过

```bash
docker compose -f deploy/docker-compose.infra.yml ps
# 期望：所有服务 STATUS = Up，且 health 列为 healthy
```

### DoD #2：`curl litellm/v1/chat/completions` 走通云 API

```bash
curl http://localhost:4000/v1/chat/completions \
  -H "Authorization: Bearer ${LITELLM_MASTER_KEY:-sk-internal-change-me}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "chat-main",
    "messages": [{"role": "user", "content": "说一句话证明链路通了"}],
    "max_tokens": 32
  }'
# 期望：返回 DeepSeek-v4-pro 的 chat completion 响应（content 非空）
```

> 注意：chat-main 走 DeepSeek 云 API（deepseek-v4-pro），**只允许跑公开语料，禁真实企业数据**（v2 §2.1）。

### DoD #3：TEI embedding 返回 1024 维向量

```bash
# BGE-M3 经 LiteLLM 的 embed-main 调用（业务代码的真实入口）
curl http://localhost:4000/v1/embeddings \
  -H "Authorization: Bearer ${LITELLM_MASTER_KEY:-sk-internal-change-me}" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "embed-main",
    "input": "企业海量文档智能知识管理系统"
  }'
# 期望：data[0].embedding 为长度 1024 的浮点数组

# 也可直接打 TEI（不经网关，验证 TEI 自身）
curl http://localhost:8080/embed \
  -H 'Content-Type: application/json' \
  -d '{"inputs":"企业海量文档智能知识管理系统"}'
```

### DoD #4：CI 跑通 lint + 单测

见 `.ci/README.md`。本地：

```bash
uv sync --extra dev
uv run ruff check .
uv run pytest
```

---

## 各服务健康检查速查

| 服务 | 健康检查命令 |
|---|---|
| PostgreSQL | `docker compose ... exec postgres pg_isready -U kb` |
| Redis | `docker compose ... exec redis redis-cli ping` |
| MinIO | 浏览器 http://localhost:9001（minioadmin / minioadmin） |
| Elasticsearch | `curl -u elastic:<pwd> http://localhost:9200/_cluster/health` |
| Milvus | `curl http://localhost:9091/healthz` |
| LiteLLM | `curl http://localhost:4000/health/liveliness` |
| TEI embed | `curl http://localhost:8080/health` |
| TEI rerank | `curl http://localhost:8081/health` |

---

## RAGFlow 接入说明（避免双份存储，v2 §1.1）

RAGFlow 按官方 compose 另起，**接入同一 ES/MinIO/Redis 实例**：修改 RAGFlow 的 `service_conf.yaml`，将 es / minio / redis 指向本 compose 起的服务（同 Docker 网络下用服务名访问）。

> RAGFlow 的 compose 与本栈不在同一文件，需确保二者共用一个 Docker 网络，或通过宿主机端口（9200/9000/6379）互通。M0 阶段不强制接入，RAGFlow 可在 M3/M4 再接入。

---

## 生产期（W10+）追加内容

届时在本目录追加：
- `k8s/`：Milvus standalone → cluster（helm）、ES 3 节点、GPU 节点池
- `vllm/`：Qwen3-32B-FP8 部署（`vllm serve`，单卡 80G）

私有化切换路径见设计文档 §9.3（影子评估 → 金丝雀 → 吊销云 key）。

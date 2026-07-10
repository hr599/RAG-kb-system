# 项目进度跟踪 —— 企业海量文档智能知识管理系统（基于 RAG）

| 项 | 内容 |
|---|---|
| 文档定位 | 项目进度跟踪，记录里程碑完成情况、当前状态、后续待办 |
| 更新日期 | 2026-07-10 |
| 当前阶段 | **M2 解析达产完成**（1239/1239 全解析、DoD 5/5 达标）。清洗环节 clean 模块就绪，待实跑（优化待办见 §7.1、架构增强见 §7.2） |
| 课题交付物 | 系统本体 / 项目设计文档 / 测试报告 / 操作手册（共 4 项） |
| 代码仓库 | https://github.com/hr599/RAG-kb-system（public） |

---

## §1 项目概览

### 1.1 课题目标

针对企业海量文档管理需求，开发 AI 知识管理系统，实现多源文档智能解析、高效搜索、权限管理、安全管控，解决文档检索效率低、知识分散的问题。

### 1.2 四项交付物

| 交付物 | 状态 | 说明 |
|---|---|---|
| 项目设计文档 | ✅ v1.1 完成 | 10 章 + 附录，含架构/存储/解析/索引/权限/图层/API/部署/ADR |
| 系统本体 | 🚧 M1 数据入库 | M0 基座 + M1 数据层/入库/ACL/连接器，已真实拉取 1180+ 份入库 |
| 测试报告 | ⬜ 未开始 | 阶段七（W6+）产出 |
| 操作手册 | ⬜ 未开始 | 阶段八、九运维沉淀 |

### 1.3 三阶段边界（16 周紧凑基线）

```
MVP（W1–W6）        试点（W6–W10）       全量+私有化（W10–W16）
基座+数据+解析+索引   检索+权限+评估        图层+私有化+上线
```

### 1.4 规模调整说明（v2.1）

原 v2 按 **10 万份语料**规划。实际执行因课题交付在本地笔记本（RTX 4050 Laptop 6G 显存、C 盘空间有限）上进行，**开发期语料降为 1000 份**：

| 项 | 原计划 | 调整后 |
|---|---|---|
| 语料规模 | 10 万份 | 1000 份 |
| MinerU 解析 | 本地 4090，7-10 天 | AutoDL 云租 4090，约 ¥30 / 2-3 小时 |
| embedding/reranker | 本地 4090 | 本地 4050 6G（已验证可跑） |
| 磁盘需求 | ~350-500 GB | ~5 GB |
| 质量门禁 | recall@10≥0.90 等 | **不变**（质量标准与文档量无关） |

---

## §2 技术栈总览

| 层 | 选型 | 实际配置 | 部署 |
|---|---|---|---|
| LLM 网关 | LiteLLM | `chat-main`=GLM-5.2 / `chat-cheap`=GLM-4-Flash / `embed-main`=BGE-M3 | Docker |
| Embedding | BGE-M3（1024维 dense+sparse） | TEI 自托管，本地 4050 | Docker, GPU |
| Reranker | bge-reranker-v2-m3 | TEI 自托管，本地 4050 | Docker, GPU |
| 文档解析 | MinerU 2.5 + fast path 路由 | 云租 4090 一次性跑 | 云 GPU |
| 向量库 | Milvus 2.4+ | standalone，dense+sparse 混合 | Docker |
| 全文索引 | Elasticsearch 8.14 + ik 分词 | BM25 + 易变 ACL 过滤 | Docker |
| 元数据/权限 | PostgreSQL 16 | manifest / ACL / 血缘 / 审计 | Docker |
| 对象存储 | MinIO | 原始层 + 解析层 | Docker |
| 任务队列 | Celery + Redis 7 | 解析/索引批处理 | Docker |
| 图层（条件） | LightRAG + Neo4j | 仅高价值子集（M6 判据后启动） | Docker |
| 评估 | RAGAS + DeepEval + Locust | CI 门禁式质量控制 | CI |

**密钥安全**：智谱 API key 只存宿主环境变量（`export ZHIPU_API_KEY`），项目内零落盘。compose 用 `${ZHIPU_API_KEY:?}` 强制注入（未设置则启动报错）。

---

## §3 三条红线（贯穿全项目，不可妥协）

1. **公开语料铁律**：开发期（W1–W9）只用公开语料，真实企业数据仅私有化切换（W10+）后才接入。
2. **权限撤销即时生效**：安全侧唯一不可妥协的方向性要求，撤销 <5s 生效（新授权可晚几分钟）。
3. **图层先判据后建图**：多跳关联类查询占比 >10% 才启动图层，否则整体跳过，防止"为了图而图"。

---

## §4 里程碑进度总表（M0–M9）

| 里程碑 | 周 | 验收标准 | 状态 | 完成情况 |
|---|---|---|---|---|
| **M0 基座就绪** | W2 | 全栈健康，云 API 与本地 embedding 打通，CI 可用 | ✅ **已完成** | 8 服务全 healthy；GLM-5.2 链路通；TEI 返回 1024 维；ruff+pytest 通过 |
| M1 语料入库 | W3 | ≥1000 文档 manifest 就位，去重与模拟 ACL 生效 | ✅ **DoD 达成** | 实拉 1180+ 份（cninfo755/arxiv199/github200/office_synth）；去重+ACL+断点续传全验证 |
| M2 解析达产 | W5 | ≥97% 解析成功；抽检可读率 ≥95%、表格还原 ≥85% | ✅ **DoD 达成** | 1239/1239 全解析、0 失败；抽检 200 篇：可读率 100%、标题层级 97%、cninfo 表格还原 100%。四路解析器落地（fast/vlm/direct/native），见 §5.7 |
| M3 索引完成 | W6 | 双索引对账连续 3 天零差异，检索 p95 <300ms | ⬜ 未开始 | |
| M4 检索达标 | W8 | recall@10 ≥0.90、MRR ≥0.75，grep 专项 ≥95% | ⬜ 未开始 | |
| M5 安全验收 | W9 | 越权 0 泄漏，撤销 <5s，注入拦截 ≥90%，审计全覆盖 | ⬜ 未开始 | |
| M6 图层决策 | W11 | 判据报告 + 结论；若建图：多跳提升 ≥5pt | ⬜ 未开始 | 条件启动 |
| M7 影子达标 | W13 | 私有栈 ≥ 云基线 90% | ⬜ 未开始 | 课题可简化 |
| M8 切换完成 | W14 | 金丝雀 100%，云 API 零流量 | ⬜ 未开始 | 课题可简化 |
| M9 全量上线 | W16 | 监控/反馈闭环在线，四项交付物齐套 | ⬜ 未开始 | |

---

## §5 M0 基座详细成果（已完成）

### 5.1 四条 DoD 验证结果

| # | DoD 条目 | 结果 | 证据 |
|---|---|---|---|
| 1 | compose 栈全部健康检查通过 | ✅ | 8/8 服务 healthy（postgres/redis/minio/es/milvus/litellm/tei-embed/tei-rerank） |
| 2 | `curl litellm/v1/chat/completions` 走通云 API | ✅ | LiteLLM → 智谱 GLM-5.2 返回 chat completion |
| 3 | TEI embedding 返回 1024 维向量 | ✅ | BGE-M3 `/embed` 返回 dim=1024 |
| 4 | CI 跑通 lint+单测 | ✅ | ruff check 全过 + ruff format 8 文件已格式化 + pytest 2 passed |

### 5.2 已验证注意事项（实战踩坑，已固化到配置）

| # | 问题 | 现象 | 修复 |
|---|---|---|---|
| 1 | Milvus standalone 嵌入式 etcd panic | 容器反复重启（exit 134），`InitEtcdServer` 空指针 | 新建 `deploy/embedEtcd.yaml` 挂载进容器 + 配 minio bucket/rootPath |
| 2 | LiteLLM 容器无 curl | healthcheck 失败，服务正常却 unhealthy | healthcheck 改用 `python -c "import urllib.request..."` |
| 3 | BGE-M3 权重首次下载慢 | TEI 首启 5-15 min（safetensors 404 回退 pytorch_model.bin ~2.4GB） | 现象非错误，耐心等待 |
| 4 | GLM-5.2 是推理模型 | 小 max_tokens 全花在 reasoning，正文为空 | 调用时 max_tokens 建议 ≥512 |
| 5 | Docker Hub 国内拉取超时 | 直连 registry-1.docker.io 失败 | 配镜像加速器（daocloud + 1ms.run） |

### 5.3 代码骨架现状

**M1 + 清洗后：53 文件，9 模块（新增 clean）**：

| 模块 | 文件数 | 现状 | 业务代码 |
|---|---|---|---|
| deploy/ | 4 | ✅ 完整配置（compose + litellm + embedEtcd + README） | docker-compose.infra.yml / litellm_config.yaml |
| retrieval/ | 3 | M0 起活跃，`/health` 可跑 | main.py（FastAPI app，`/` + `/health`） |
| ingest/ | 13 | ✅ **M1 业务代码完成** | config/models/db/storage/core/acl_seed + connectors/（7 连接器+base+cli_util+http_util） |
| clean/ | 5 | ✅ **清洗环节完成** | rules（6 规则）/ pipeline（编排）/ dedup（MinHash）+ README |
| alembic/ | 4 | ✅ 迁移 | env.py + 0001_init_schema（6 表）+ 0002_cleaning（清洗字段/表） |
| tests/ | 8 | ✅ 57 用例全过 | smoke(2)+ingest_core(6)+acl_seed(10)+connector_resume(7)+clean_rules(18)+clean_pipeline(8)+dedup(6) |
| .ci/ | 2 | CI 配置 | ruff.toml + README |
| parse/ | 2 | M2 占位 | 无（清洗环节在 clean/，解析路由待 M2） |
| index/ | 2 | M3 占位 | 无 |
| authz/ | 2 | M5 占位 | 无 |
| eval/ | 2 | W6+ 占位 | 无 |
| 根级 | 5 | pyproject.toml / .env.example / .gitignore / README.md / alembic.ini | — |

**业务代码**：ingest（入库去重+ACL+连接器）+ clean（清洗规则+管线+去重）+ alembic（2 迁移）。

### 5.4 GitHub 仓库

- 地址：https://github.com/hr599/RAG-kb-system
- 可见性：public
- 分支：master
- 首次提交：`00f582d` Initial commit
- 安全确认：无密钥泄露（全占位符），.zcode/ 已忽略

### 5.5 M1 数据入库详细成果（代码完成，待真实拉取）

**四项 DoD 实际达成情况（2026-07-09 真实拉取验证）**：

| # | DoD 条目 | 实际结果 | 证据 |
|---|---|---|---|
| 1 | manifest ≥1000 行 | ✅ **1239 份** | cninfo 775 + arxiv 204 + github 200 + office_synth 60（用可用源补足 SEC/国标/Enron 受限缺口） |
| 2 | SHA256 去重生效 | ✅ | 全链路对账抽样 50 份 sha256 零差异（MinIO 原始层 ↔ PG manifest）；`test_ingest_core` 6 用例 |
| 3 | 五类模拟用户 ACL | ✅ | `acl_seed` 实跑：5 用户、**ACL 100% 覆盖**（1239/1239）、来源→组映射正确、classification 0/2≈91%/9% |
| 4 | 每连接器断点续传 | ✅ | 多连接器 `--resume` 实测续传：github 50→200、cninfo 20→775、arxiv 100→204 |

**数据层（PG）**：SQLAlchemy 2.0 ORM（`ingest/models.py`，6 张表）+ Alembic 迁移（`0001_init_schema.py`）。
离线生成 PG DDL 验证：`gen_random_uuid()` / `TEXT[]` / `INET` / `BIGSERIAL` / FK CASCADE 全部正确，与设计文档 §3.3 一致。

**入库核心（`ingest/core.py`）**：`ingest_one()` = SHA256 去重 + MinIO 幂等写入 + PG manifest 落库。
顺序设计：先 MinIO（幂等，失败可重试）后 PG（事务原子点），避免 manifest 指向不存在的原始对象。

**连接器（7 个）**：cninfo（巨潮公告 JSON API）/ sec_edgar（submissions API）/ govstandards（国标系统）/ arxiv（OAI-PMH）/ enron（maildir）/ github（raw 下载）/ office_synth（LLM 合成 Office，走 chat-cheap）。
统一 CLI：`python -m ingest.connectors.<name> [--limit N] [--resume] [--dry-run]`。
断点续传：state JSON 持久化到 `.ingest-state/{source}.json`，`--resume` 从 last_cursor 续。

**测试**：25 用例全过（smoke 2 + ingest_core 6 + acl_seed 10 + connector_resume 7），ruff check + format 干净，不依赖外部服务。

**真实拉取实测记录（2026-07-09）**：
- Docker 栈起 PG+MinIO+Redis+LiteLLM，`alembic upgrade head` 在真 PG 建出 6 表
- 4 个连接器实测可用并入库 1239 份：cninfo 775 / arxiv 204 / github 200 / office_synth 60
- 3 个连接器本机网络受限（代码保留）：sec_edgar（www.sec.gov 对本机 IP 403）、govstandards（PDF 加密查看器）、enron（cmu.edu 不可达）
- arXiv OAI 端点已迁移至 `oaipmh.arxiv.org/oai`（旧 export.arxiv.org/oai2 301），set 用 `cs` 非 `cs.AI`
- 对账抽样 50 份（随机）sha256 零差异，MinIO 原始层与 PG manifest 严格一致
- acl_seed 实跑：1239 份全部赋权（ACL 覆盖率 100%），classification 分布 {0:1124, 2:115}，5 用户就位
- 已提交 git（commit `2135457`，33 文件 +3208 行）

---

## §5.7 M2 解析达产详细成果（2026-07-10 完成）

**四路解析器全部落地**（parse/parsers/）：

| 路径 | 来源 | 引擎/位置 | 产出 |
|---|---|---|---|
| fast | cninfo 768 | PyMuPDF 本机 CPU | 文本层 + 启发式标题 + **find_tables 表格还原** + 页码 furniture 剔除 |
| vlm | arxiv 204 + cninfo 7 | MinerU，SSH 驱动 AutoDL 云 GPU | 公式 LaTeX + HTML 表 + 图片 assets |
| direct | github 200 | 本机透传 | txt/md/code 原文 |
| native | office_synth 60 | python-docx/openpyxl 本机 | 段落 + 表格 + 中文序号标题 |

**DoD 5/5 达成**（抽检 200 篇，脚本 `parse/_dod_qc.py`）：解析成功率 100%(1239/1239)、失败件分类 0、可读率 100%、标题层级 97%、cninfo 表格还原 100%。

**本轮修复的三个真实质量问题**（均对着实测数据发现并回归）：
1. **fast path 页码误升标题**：字号启发式把「N / 264」升成 `###`，~40% 年报中招（每份 100–291 个）→ 源头丢弃页码 furniture + clean 兜底规则；实测 291/225/128→0。
2. **fast path 表格全丢**：FastParser 从不提表，财报表被拍平成孤儿数字（单份 3507 行）→ 集成 `find_tables()`；孤儿数字 3507→3~52，cninfo 表格还原 0→100%。
3. **中文序号标题识别缺失**：office_synth「一、二、」不被识别 → 共享 helper `_headings.py`（带长度护栏防长条款误判），office_synth 含标题 27/50→47/50，标题层级 86.5%→97%。

**A 方案（arxiv 云上解析，抗 kill）**：重活跑在云机 nohup、与本地会话解耦；本地幂等增量拉回。全程 204 份零失败。执行脚本见 §7.1 末。

**arxiv 公式保真抽检**：`$$` 块含规范 LaTeX（`\frac`/`\operatorname`/上下标/`\tag{n}` 编号）。遗留两项 MinerU 上游特性（数学 token 内插空格、ff/fi 连字丢字母），cosmetic 级，记为 C6/C7 备查。

**测试**：新增 test_parse_headings(7) + test_parse_native(5) + fast 表格/页码用例，parse 相关全过；全套 171 passed（1 例 test_dedup 既有 flaky，见 §7 #10）。

---

## §6 后续阶段待办（M1–M9）

### M1 数据入库（W1–W3）✅ DoD 达成
- **内容**：7 类数据源连接器；MinIO `raw/` 目录约定；PG `documents`/`chunks` 表 DDL；SHA256 去重；模拟 ACL 赋权（5 类用户）。
- **DoD**：manifest 表 ≥1000 行 ✅（实拉 1180+）、去重生效 ✅、五类模拟用户 ACL 就位 ✅、每个连接器有断点续传 ✅。
- **实测**：4 源可用（cninfo/arxiv/github/office_synth）、3 源网络受限（sec_edgar/govstandards/enron，连接器代码保留待代理环境）。
- **遗留**：cninfo fetch 的 limit 在 resume 跨页场景有越界（已修，多拉无害）。ACL 已 100% 覆盖，无遗留收尾项。

### M2 解析达产（W2–W5）
- **内容**：双路解析路由（fast/native/VLM/mail/direct）；MinerU worker 云上跑（AutoDL 4090，约 ¥30/2-3h）；Chunking 六规则（parent-child）；失败处理（parse_failures 表）。
- **DoD**：≥97% 文档 status ≥ parsed；抽检 200 篇正文可读率 ≥95%、表格还原 ≥85%、标题层级 ≥90%；全部失败件有错误分类。
- **关键**：MinerU 单实例 6-8G 显存，本地 4050 放不下，必须云上跑；解析结果存云端 MinIO。

### M3 索引完成（W3–W6）
- **内容**：Milvus collection（dense+sparse，粗过滤字段）+ ES mapping（BM25+ik+acl_groups）；embedding 批处理（TEI batch=64）；增量对账 job。
- **DoD**：全量 chunk 双索引写入完成，对账连续 3 天零差异，单条混合检索（不含 rerank）p95 <300ms。
- **关键**：易变 acl_groups 不进 Milvus（只放稳定粗粒度字段）；量化触发点 >3000 万（1000 份规模约 3.5 万，不触发）。

### M4 检索达标（W4–W8）
- **内容**：混合检索 `retrieve()`（Milvus 库内 RRF + ES 跨引擎 RRF，k=60）；rerank（bge-reranker-v2-m3）；agentic grep 工具；查询理解（rewrite/HyDE 按需）；生成与引用溯源（编号引用 + 后校验 + 拒答）。
- **DoD**：golden set 上 recall@10 ≥0.90、MRR ≥0.75；端到端 p95 <1.5s；grep 50 条准确率 ≥95%。
- **关键**：三层 ACL 接入（Milvus 粗 / ES 细 / PG 兜底）。

### M5 安全验收（W5–W9）
- **内容**：三层 ACL 过滤 + 权限变更传播（撤销即时生效）；PII 检测脱敏（Presidio + 中文识别器）；Prompt injection 六项纵深防御；审计日志（audit_log 表，6 类 action）。
- **DoD**：越权用例（5 用户 × 20 条）0 泄漏；撤销 <5s；注入拦截 ≥90%；审计覆盖 6 类 action。
- **关键**：撤销即时生效是硬约束（acl_version 缓存失效 + PG 兜底）。

### M6 图层决策（W8–W11，条件启动）
- **内容**：查询分类分析（多跳占比 >10% 才启动）；高价值子集圈定（50-100 篇）；LightRAG 增量构建。
- **DoD**：判据分析报告 + 上/不上结论；若上：多跳测试集 50 条 answer relevancy 提升 ≥5pt。
- **关键**：不满足判据则整体跳过，资源转投检索调优。

### M7/M8 私有化切换（W10–W14）
- **内容**：vLLM 部署（Qwen3-32B-FP8）；影子评估（≥云基线 90%）；金丝雀放量（10%→50%→100%）。
- **DoD**：M7 影子评估达标报告；M8 金丝雀 100%，云 API 零流量。
- **关键**：课题交付可简化——embedding 已私有化，双栈差异仅剩 chat LLM；GLM-5.2 质量已够用，私有化主要为合规。

### M9 全量上线（W14–W16）
- **内容**：监控告警（Prometheus+Grafana）；质量漂移检测；反馈闭环（👍/👎 + 差评快照）。
- **DoD**：监控在线并完成一次演练；反馈闭环走通首个月度循环；**四项交付物**齐套。
- **关键**：交付物终版归档（系统本体 + 设计文档 + 测试报告 + 操作手册）。

---

## §7 已知问题与文档瑕疵

| # | 问题 | 影响 | 处理建议 |
|---|---|---|---|
| 1 | v2 §10 DoD 写"三份交付物"，但 §13 里程碑表和 §11 写"四项" | 数字不一致 | **以四项为准**（系统本体+设计文档+测试报告+操作手册） |
| 2 | kb-system 各模块 README（ingest/parse/index/authz/eval）仍引用 10 万档数字 | 与 v2.1 规模调整不一致 | ✅ **已修**：ingest/README（M1）+ parse/README（清洗阶段）已对齐 1000 份；index/authz/eval 经核查无残留 |
| 3 | .ci/README.md 有句"尚无 tests 目录"已过时 | 误导 | ✅ **M1 已修**：改为反映 test_smoke.py 已存在、M1 起新增单测 |
| 4 | 容量轨 5000 万向量压测在 1000 份规模下不执行 | 无影响（扩容预案） | 保留作扩容参考，标注"课题不强制" |
| 5 | 3000 万量化触发点在 1000 份规模下不触发 | 无影响 | 保留为扩容预案 |
| 6 | RAGFlow 列入技术栈但 v2 全文无实际调用点 | 架构组成 vs 运行依赖 | 设计文档里定位为"参考架构"；18.3G 镜像可清理 |
| 7 | 原计划无独立数据清洗环节（仅 SHA256 去重 + M5 PII/安全清洗） | 页眉页脚/乱码/近似去重等空白 | ✅ **清洗阶段已补**：新增 `clean/` 模块（6 条文档级规则 + chunk MinHash 去重），插入 M2 B 点；32 单测 |
| 8 | `sha256 UNIQUE` 约束与版本治理设计冲突 | 内容变=新文档，version 字段无法 bump | ✅ **schema 已对齐**（migration 0003：`logical_key`/`is_current` + 复合唯一 `UNIQUE(logical_key, version)` + 部分唯一索引；ORM + 设计文档 §3.3.1/§5.5 + v2 §4.4 同步改"多行版本+is_current 指针切换"模型；ingest_one 加 `logical_key` 兜底取 sha256，dedup 分支不动）。reingest 代码（logical_key 命中但 sha256 不同 → 新版本插入+指针切换）留私有化阶段（连接器提供真实业务键时）。M3 影响：对账 job count 过滤升级为 `is_current AND indexed`（老版本 chunk 不计入对账基数），此 row 不再是 M3 阻塞项 |
| 9 | FastParser 字号启发式把页码（"N / 264"）误升成 `### 标题`，实测 ~40% cninfo 年报中招（每份 100–291 个），污染 chunking 依赖的 H1–H3 结构 | 命中 M2 标题层级 DoD ≥90% + M3 chunking 切分 | ✅ **已修（2026-07-10）**：`parse/parsers/fast.py` 源头丢弃页码 furniture（`_is_page_furniture`，兼容 `N/M`/`第N页`/`- 5 -`）+ clean 兜底规则 `remove_page_furniture`；3 份实测 291/225/128→0，残留裸页码 0；768 份 fast-path cninfo 已重解析（7 份 VLM 产出无此问题，保持）。回归测试 fast +9 / clean +3 |
| 10 | `test_dedup.py::test_dedup_marks_near_duplicates` 全量套件里偶发失败、单跑必过（既有 flaky，本会话未碰 dedup） | 测试可信度（非功能缺陷） | 根因：测试用 `uuid4()` 随机 chunk_id，近重复簇"保留字典序最小者"，断言却盯特定 chunk → 谁被保留随 UUID 波动。改用固定 chunk_id 或断言"簇内恰一个非重复"即可。M3 dedup 实跑前修 |

---

## §7.1 M2 清洗环节优化待办（2026-07-10 复核；C1/C2/C4/C5 已实现，C3/C6/C7 待决策）

**背景**：`clean/` 的规则在真实 content.md 产出**之前**写就。用实际语料（cninfo 年报 fast-path 为主、arxiv/github 混合）复核后发现下列待优化项。页码误升标题已修（见 §7 #9）。**C1/C2/C4/C5 已于 2026-07-10 实现并带测试（clean 34 用例全过）；C3/C6/C7 经专业分诊缓/弃，理由见下。**

| # | 待办 | 影响 | 处置 |
|---|---|---|---|
| C1 | **幂等标记缺陷**：pipeline 用 `cleaning_flags != 0` 判"已清洗"，但 `normalize_headings`/去重复段/繁简的 `flag=0`，"清洗后无规则命中"的干净文档永远不被标记、每轮重扫 | 效率 + 状态可判定性 | ✅ **已实现**：加 `FLAG_CLEANED=16` 位，成功时无条件置位；幂等 guard 改为 `cleaning_flags & FLAG_CLEANED or 有 discard 记录` |
| C2 | **NFKC + 繁简无差别套所有来源**：伤 github 代码全角字面量/grep 精确匹配（M4 DoD）、伤 arxiv 公式 math-italic/上下标 | 正确性（代码/公式保真） | ✅ **已实现**：`_rules_for_source` 按来源分档——github 仅去控制符（`remove_garbled_chars(apply_nfkc=False)`，1 条规则）；arxiv 不 NFKC/不繁简（5 条）；中文全量（6 条） |
| C3 | **content.md 清洗后 blocks.json 不同步**：删行/删段后两者错位，引用溯源定位漂移 | 潜在正确性（M4 引用溯源） | ⏸ **缓（待决策）**：是架构决策非机械修。当前清洗只删版面家具/重复（本就非引用目标），漂移小。建议 M4 建引用溯源时定：引用锚 blocks.json（未清洗结构）而正文用 content.md（已清洗）；或清洗提到 block 级、两产物同源重生成 |
| C4 | **`is_too_short` 100 字符一刀切**：github 合法短代码/短配置被整份丢弃 | 数据损失（代码检索） | ✅ **已实现**：`_min_chars_for_source` github→1（仅挡真空文件），其余→100 |
| C5 | **缺批处理 CLI** | 卡执行 | ✅ **已实现**：`clean/cli.py`（`--doc-id/--batch/--source/--limit/--sqlite`），镜像 parse.cli，幂等靠 FLAG_CLEANED；sqlite 冒烟通过 |
| C6 | **arxiv 数学 token 内插空格**：MinerU 产出 `c _ { t }` 而非 `c_{t}`，伤公式精确匹配 | 检索（公式精确匹配） | ⏸ **缓/弃**：折叠 `$...$` 内空格有破坏 LaTeX 风险（`\alpha \beta`→误并），收益边际。除非 golden set 证实伤检索，否则不做 |
| C7 | **arxiv ff/fi 连字丢字母**：`efective`/`dificulty`（PDF 提取上游丢字符） | 可读率/检索召回 | ⏸ **弃/记**：字符已在上游丢失，修需词典纠错、易误伤真词、ROI 低。记为已知限制 |

**执行脚本产物（M2 本轮新增，parse/ 下 `_` 前缀）**：`_arxiv_push.py`（推 PDF+清单到云机）/ `_cloud_runner.sh`（云机 nohup 跑 MinerU，断点续）/ `_arxiv_pull.py`（拉回+写 MinIO+标 parsed，幂等）/ `_arxiv_drive.sh`（本地增量拉回驱动）/ `_rescue_pull.py`（抢救已产出但 scp 失败件）/ `_table_probe.py`（表格还原打样）/ `_arxiv_qc.py`（解析质量抽检）。A 方案：重活在云机 nohup，和本地会话解耦，抗 kill。

---

## §7.2 架构增强待办（2026-07-10 全栈架构复盘新增，非 M2 范围，M4/M9 决策）

**背景**：对照标准 RAG 能力清单复盘设计文档，18 项能力中 **15 项已设计完备**——版本管理（§3.3.1/§5.5 `logical_key`+`is_current` 多版本指针切换）、三层 ACL（§6.1）、元数据 manifest（§3.3.1）、混合检索（§5.2 库内+跨引擎双层 RRF）、关键词检索（ES BM25+ik §3.5 + agentic grep §5.3）、rerank（§5.2）、topk/阈值（§5.2/§5.4/§5.6）、两级去重（SHA256 + chunk MinHash）、生成边界（§5.6 无来源不陈述）、拒答（§5.6 + golden 拒答陷阱 30 条，门禁≥0.90）、引用后校验（字符重叠+NLI，faithfulness≥0.85）、评估分层（§8 golden 300 + 专项集 + CI 门禁 + 压测/容量轨）、反馈闭环（§10.2）、差评快照（§8.5）。仅下列 2 项为增强空间，**均经专业审视附前置条件/风险，避免过度设计**。

| # | 待办 | 归属 | 专业结论（含风险与前置） |
|---|---|---|---|
| A1 | **送 LLM 前上下文裁剪**：现 rerank → `attach_parents` 回填 parent，无裁剪 | M4 生成 | **非架构缺口，属 measure-first 调参级增强**。本规模（1000 份 + 32k 上下文）token 不是瓶颈，真实收益是**降噪提 faithfulness/引用精度**而非省 token。**风险**：句级裁剪破坏表格/代码/指代（删定义句致保留句不可解读），对刚还原的财报表格尤危。**前置**：先在 golden set 上验证上下文噪声是否确实拉低 faithfulness；证实才做，且**按 block 粒度裁剪、表格/代码整块保留**，复用现有 reranker 打分零新依赖。不满足证据不做。 |
| A2 | **用户追问作隐式负反馈**：现反馈仅显式 👍/👎（真实点击率通常 <5%），追问/改写这一失败信号被浪费 | M9 反馈闭环 | **成立且低成本**：同一 conversation 内短时重问语义高相似问题（embedding 相似度阈值）→ 标 `implicit_negative`，复用现有 feedback 快照管线。**风险**：须区分"改写重问同一问题（不满）"vs"顺势追问更深（满意的 drill-down）"，否则误报污染标注队列。**护栏**：隐式信号进**独立低置信队列**，人工评审后才可进 golden set，不自动提级；§5.4 多轮意图解析可复用做此区分。 |

---

## §8 文档清单

| 文档 | 版本 | 位置 | 说明 |
|---|---|---|---|
| v2 实施流程 | v2.1 | `RAG企业知识管理系统实施流程_v2.md` | 16 周 WBS，1000 份规模，工程执行版 |
| 项目设计文档 | v1.1 | `RAG企业知识管理系统-项目设计文档.md` | 10 章+附录，1000 份规模 |
| 项目进度 | v1.0 | `progress.md`（本文档） | 里程碑跟踪与当前状态 |
| 系统代码 | M1 + 清洗 | `kb-system/` | 9 模块，53 文件，M0 基座 + M1 数据入库 + clean 清洗环节（57 单测） |

---

*本文档随项目进展持续更新。下次更新节点：M2 解析达产启动时。*

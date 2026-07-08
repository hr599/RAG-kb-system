# ingest/ —— 多源连接器 + 入库

> v2 §2 · 设计文档 §3.2/§3.3/§8.3 · 里程碑 **M1**（W1–W3）

负责从多源拉取文档、SHA256 去重、写入 MinIO 原始层与 PostgreSQL manifest，并生成模拟 ACL。

## M1 现状（已实现）

| 模块 | 文件 | 职责 |
|---|---|---|
| `config.py` | Settings | 运行配置（pydantic-settings，从 .env 读） |
| `models.py` | ORM | SQLAlchemy 2.0 六张表（设计文档 §3.3） |
| `db.py` | engine/session | 全局 Engine/sessionmaker |
| `storage.py` | MinIO 封装 | RawStorage 协议（InMemory 测试 / Minio 生产） |
| `core.py` | `ingest_one()` | SHA256 去重 + MinIO 写入 + manifest 落库 |
| `acl_seed.py` | 模拟 ACL | 来源→组映射 + 5 测试用户 + classification |
| `connectors/base.py` | 框架 | BaseConnector 抽象基类 + 断点续传契约 |
| `connectors/*.py` | 7 连接器 | 见下表 |
| `connectors/cli_util.py` | CLI | 统一 --limit/--resume/--dry-run 入口 |
| `connectors/http_util.py` | HTTP | 共享请求工具（UA/超时/重试） |

## 数据源连接器（v2 §2.1）

| 连接器 | 来源 | 目标量 | cursor |
|---|---|---|---|
| `cninfo` | 巨潮资讯公告接口 | 400 PDF | 分页 pageNum |
| `sec_edgar` | SEC EDGAR submissions API | 150 | 公司序号 |
| `govstandards` | 国标全文公开系统 | 100 | 分页 pageNum |
| `arxiv` | arXiv OAI-PMH | 100 | arxiv_id |
| `enron` | Enron maildir 数据集 | 100 封 | 文件序号 |
| `github` | GitHub raw（docs+src） | 50 文件 | 文件序号 |
| `office_synth` | LLM 合成 + python-docx/pptx | 100 | seed |

合计 **1000 份**（v2.1 规模调整；原 v2 为 10 万级试点目标，因本地硬件降级，见 v2 顶部规模说明）。

### 连接器实测状态（2026-07-09 拉取验证）

实际拉取时，7 个源中 4 个在本机网络环境可用、3 个受限，用可用源补量到 1000+：

| 连接器 | 实测状态 | 说明 |
|---|---|---|
| `cninfo` | ✅ 可用（596 份） | 公告 JSON API 稳定，PDF 直链下载，限速 0.55s |
| `arxiv` | ✅ 可用（157 份） | OAI 端点已迁至 `oaipmh.arxiv.org/oai`，限速 3s，set 用 `cs`（非 cs.AI） |
| `github` | ✅ 可用（200 份） | raw 下载不限速；API 未认证 60 req/h，配 `GITHUB_TOKEN` 提至 5000/h |
| `office_synth` | ✅ 可用（100 份） | 依赖 LiteLLM chat-cheap（GLM-4-Flash），每份 ~25s；需 `pip install python-docx python-pptx` |
| `sec_edgar` | ⚠ 网络受限 | `www.sec.gov` 对本机 IP 返回 403（文档下载被封），仅 `data.sec.gov/submissions` 元数据可用；连接器代码保留，待代理/海外环境再用 |
| `govstandards` | ⚠ 部分受限 | 列表 HTML 可解析（`showInfo('hcno')`），但 PDF 经加密查看器，非直接下载；连接器代码保留 |
| `enron` | ⚠ 网络受限 | `www.cs.cmu.edu` 下载 422MB 不可达/极慢；连接器代码保留，建议预下载 maildir 到本地用 `--local-path` |

> 三条红线遵守：已入库的 4 个源（cninfo/arxiv/github/office_synth）均为公开语料，office_synth 生成虚构企业内容（公司名 ACME-KB），符合公开语料铁律（§2.1）。

运行示例：
```bash
python -m ingest.connectors.cninfo --limit 400          # 拉取巨潮年报
python -m ingest.connectors.sec_edgar --limit 150       # SEC 财报
python -m ingest.connectors.cninfo --limit 400 --resume # 断点续传
python -m ingest.connectors.cninfo --dry-run            # 只拉不入库
python -m ingest.acl_seed                               # 入库后赋模拟 ACL
```

## 入库规范（v2 §2.2，设计文档 §3.2）

- MinIO 目录约定：`raw/{source}/{sha256[:2]}/{sha256}.{ext}`（sha256 前两位分桶）
- PostgreSQL `documents` manifest 表（设计文档 §3.3.1）
- `sha256 UNIQUE` 天然去重，重复投递不产生新行（`core.ingest_one`）
- 顺序：先写 MinIO（幂等）再插 PG（事务原子点）

## 权限标注模拟（v2 §2.3，`acl_seed.py`）

公开语料无权限属性 → 赋权脚本按来源映射模拟组织架构：
年报/SEC→`grp_finance`、国标→`grp_legal`、代码/arXiv→`grp_rd`、邮件→`grp_hr`、Office→`grp_general`；
10% 随机标 classification=2（核心），邮件固定 1。生成 5 个测试用户。
**此模拟 ACL 是 M5 越权测试的数据基础。** 固定随机种子（42）保证可复现。

## M1 DoD（v2 §2）—— 全部达成

- [x] **manifest 表 ≥1000 行** —— 实测入库 1000+ 份（cninfo596 + arxiv157 + github200 + office_synth100，用可用源补足 SEC/国标/Enron 受限的缺口）
- [x] **SHA256 去重生效** —— `core.ingest_one` + 全链路对账抽样 20 份 sha256 零差异（MinIO 原始层 ↔ PG manifest）
- [x] **五类模拟用户 ACL 就位** —— `acl_seed.py` 实跑：5 用户、来源→组映射正确、classification 分布 0/2≈90%/9%
- [x] **每个来源连接器有断点续传** —— 多连接器用 `--resume` 实测续传成功（github 50→200、cninfo 20→596）

## 测试

```bash
python -m pytest                          # 25 用例全过（不依赖外部服务）
python -m ruff check . && python -m ruff format --check .
```

集成验证（需 Docker 栈，本地手动）：`alembic upgrade head` 在真 PG 建表；连接器真实拉取。

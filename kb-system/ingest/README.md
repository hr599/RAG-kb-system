# ingest/ —— 多源连接器 + 入库

> v2 §2 · 设计文档第 2.2 节、第 3 章 · 里程碑 **M1**（W1–W3）

负责从多源拉取文档、SHA256 去重、写入 MinIO 原始层与 PostgreSQL manifest。

## M0 现状

占位，无业务代码。

## 后续阶段交付物（v2 §2）

### 数据源连接器（v2 §2.1）

| 来源 | 获取方式 | 目标量 |
|---|---|---|
| 巨潮资讯网 | 官方接口分页，限速 ≤2 req/s，断点续传 | 6 万 PDF |
| SEC EDGAR 10-K/10-Q | 官方 bulk 下载 | 1 万 |
| 国标/政策文件 | 国家标准全文公开系统 + 部委官网 | 5 千 |
| arXiv bulk (S3) | requester-pays 批量拉取 | 1 万 |
| Enron 邮件 | 官方数据集直下 | 2 万封抽样 |
| GitHub 仓库 | clone 高星项目 docs+src | 5 千文件 |
| Office 合成 | LLM 生成 → python-docx/pptx 渲染 | 8 千 |

每个来源一个 `connectors/` 下独立脚本，统一输出到入库接口。**断点续传是硬要求。**

### 入库规范（v2 §2.2）

- MinIO 目录约定：`raw/{source}/{sha256[:2]}/{sha256}.{ext}`
- PostgreSQL `documents` manifest 表（设计文档 §3.3.1）
- `sha256 UNIQUE` 天然去重，重复投递不产生新行

### 权限标注模拟（v2 §2.3）

公开语料无权限属性 → 赋权脚本按来源映射模拟组织架构（年报→`grp_finance`、国标→`grp_legal`、代码→`grp_rd`、邮件→`grp_hr`），10% 随机标 classification=2（核心）。生成 5 个测试用户。**此模拟 ACL 是 M5 越权测试的数据基础。**

## M1 DoD（v2 §2）

- manifest 表 ≥10 万行
- SHA256 去重生效（重复投递不产生新行）
- 五类模拟用户 ACL 就位
- 每个来源连接器有断点续传

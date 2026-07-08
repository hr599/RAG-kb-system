# authz/ —— 权限服务

> v2 §6 · 设计文档第 6 章 · 里程碑 **M5**（W5–W9）

权限与安全硬约束模块。**核心方向性要求：权限撤销即时生效（<5s）。**

## M0 现状

占位，无业务代码。

## 后续阶段交付物（v2 §6）

### 三层 ACL 过滤（v2 §6.1）

| 层 | 实现 | 时效 |
|---|---|---|
| 1. Milvus 粗过滤 | `tenant_id=='t1' and classification<=1 and dept in [...]` | 索引期写死 |
| 2. ES 细过滤 | terms filter on `acl_groups` | update_by_query 秒~分钟级 |
| 3. PG 兜底校验 | `check(user, doc_id) -> bool`，缓存 key 含 `acl_version` | 实时 |

权限变更传播：管理端改 ACL → PG 事务内 `acl_version+1` → webhook → ES `update_by_query`。撤销即时生效（第 3 层 PG 兜底 + 缓存失效），新增授权异步可见。

### PII 检测与脱敏（v2 §6.2）

Presidio + 中文识别器（身份证/手机/银行卡 Luhn/姓名 NER）→ 脱敏副本（姓名→`张*`、手机→`138****0000`）→ `has_pii=true`。导出/下载走脱敏副本除非有 `perm_export`。

### Prompt injection 纵深防御（v2 §6.3，六项）

输入侧检测 / 检索内容清洗 / 结构隔离（`<document>` 定界）/ 投毒面收敛 / 工具最小权限 / 输出审查。

### 审计日志（v2 §6.4）

`audit_log` 表（只追加、按月分区、≥6 个月在线 + 归档 MinIO），覆盖 6 类 action：query/view_doc/export/acl_change/admin_op/denied。

## M5 DoD（v2 §6）

- 越权用例（5 模拟用户 × 20 条跨权限查询）**0 泄漏**
- 权限撤销后 <5s 生效
- 注入用例集拦截/无效化率 ≥90% 且全部留痕
- 审计日志覆盖全部 6 类 action

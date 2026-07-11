# authz/ —— 权限服务

> v2 §6 · 设计文档第 6 章 · 里程碑 **M5**（W5–W9）

权限与安全硬约束模块。**核心方向性要求：权限撤销即时生效（<5s）。**

## 现状（M4 Phase 1 落检索期部分）

`core.py` 已落**检索所必需**的两件（M4，非 M5 全量）：
- `User` / `coarse_scope(user) -> Scope`（第 1 层：tenant_id + classification≤clearance；**dept 设计预留、acl_seed 未产出，未含**）。
- `AclChecker.check(session, user, doc_id)` / 模块级 `check(...)`（第 3 层：PG `doc_acl × user.groups` 交集，按 `(doc_id, acl_version)` 缓存）。
- `load_user(session, user_id)`：groups 查 `user_groups`；**clearance 暂从 `acl_seed.TEST_USERS` 取（dev 模拟用户专用），生产需持久化，留 M5**。

第 2 层（ES `acl_groups` terms）在 `index/es_store.search_bm25` 就近做。PII/注入/审计/变更传播仍 M5。

## 后续阶段交付物（v2 §6）

### 三层 ACL 过滤（v2 §6.1）

| 层 | 实现 | 时效 | 状态 |
|---|---|---|---|
| 1. Milvus 粗过滤 | `tenant_id=='t1' and classification<=N`（dept 预留） | 索引期写死 | ✅ M4 |
| 2. ES 细过滤 | terms filter on `acl_groups` | update_by_query 秒~分钟级 | ✅ M4（search_bm25 + B1 update_acl_by_doc） |
| 3. PG 兜底校验 | `check(user, doc_id) -> bool`，缓存 key 含 `acl_version` | 实时 | ✅ M4（AclChecker） |

权限变更传播：管理端改 ACL → PG 事务内 `acl_version+1` → webhook → ES `update_by_query`。撤销即时生效（第 3 层 PG 兜底 + 缓存失效），新增授权异步可见。**传播 webhook/worker 与 acl_version bump 逻辑留 M5**（本轮 check 已按 acl_version 缓存，bump 即失效）。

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

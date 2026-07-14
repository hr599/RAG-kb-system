# authz/ —— 权限服务

> v2 §6 · 设计文档第 6 章 · 里程碑 **M5**（W5–W9）

权限与安全硬约束模块。**核心方向性要求：权限撤销即时生效（<5s）。**

## 现状（M4 Phase 1 落检索期部分）

`core.py` 已落**检索所必需**的两件（M4，非 M5 全量）：
- `User` / `coarse_scope(user) -> Scope`（第 1 层：tenant_id + classification≤clearance；**dept 设计预留、acl_seed 未产出，未含**）。
- `AclChecker.check(session, user, doc_id)` / 模块级 `check(...)`（第 3 层：PG `doc_acl × user.groups` 交集，按 `(doc_id, acl_version)` 缓存）。
- `load_user(session, user_id)`：groups 查 `user_groups`；**clearance 暂从 `acl_seed.TEST_USERS` 取（dev 模拟用户专用），生产需持久化，留 M5**。

第 2 层（ES `acl_groups` terms）在 `index/es_store.search_bm25` 就近做。`admin.py` 已落撤销/赋权原语（§5.33）。PII/注入/审计仍 M5。

## 后续阶段交付物（v2 §6）

### 三层 ACL 过滤（v2 §6.1）

| 层 | 实现 | 时效 | 状态 |
|---|---|---|---|
| 1. Milvus 粗过滤 | `tenant_id=='t1' and classification<=N`（dept 预留） | 索引期写死 | ✅ M4 |
| 2. ES 细过滤 | terms filter on `acl_groups` | update_by_query 秒~分钟级 | ✅ M4（search_bm25 + B1 update_acl_by_doc） |
| 3. PG 兜底校验 | `check(user, doc_id) -> bool`，缓存 key 含 `acl_version` | 实时 | ✅ M4（AclChecker） |

权限变更传播：管理端改 ACL → PG 事务内 `acl_version+1` → ES `update_by_query(refresh=True)`。撤销即时生效（第 3 层 PG 兜底 + 缓存失效），新增授权异步可见。

**§5.33 已落地**：`admin.py` 提供 `revoke_doc_acl` / `grant_doc_acl` 单事务原子原语（删/加 doc_acl 行 + `refresh_acl_one` bump + ES 传播），端到端实测撤销传播 **~1s 生效**（<5s 红线②达标，见 `eval/_revoke_probe.py`）。**webhook / Celery worker 异步传播 + HTTP admin 端点（含鉴权）仍留后续**——当前同步事务已满足 <5s，异步是 M7 运维态。

### PII 检测与脱敏（v2 §6.2）

Presidio + 中文识别器（身份证/手机/银行卡 Luhn/姓名 NER）→ 脱敏副本（姓名→`张*`、手机→`138****0000`）→ `has_pii=true`。导出/下载走脱敏副本除非有 `perm_export`。

### Prompt injection 纵深防御（v2 §6.3，六项）

输入侧检测 / 检索内容清洗 / 结构隔离（`<document>` 定界）/ 投毒面收敛 / 工具最小权限 / 输出审查。

### 审计日志（v2 §6.4）

`audit_log` 表（只追加、按月分区、≥6 个月在线 + 归档 MinIO），覆盖 6 类 action：query/view_doc/export/acl_change/admin_op/denied。

## M5 DoD（v2 §6）

- 越权用例（5 模拟用户 × 20 条跨权限查询）**0 泄漏** — ✅ §5.33（100 次 0 泄漏；覆盖范围说明：u_legal/u_hr/u_admin 无语料，0 命中验 fail-closed 但非独立充分证据）
- 权限撤销后 <5s 生效 — ✅ §5.33（实测 ~1s，`eval/_revoke_probe.py` A 段）
- 注入用例集拦截/无效化率 ≥90% 且全部留痕 — ⬜ M5 主体②
- 审计日志覆盖全部 6 类 action — ⬜ M5 主体③

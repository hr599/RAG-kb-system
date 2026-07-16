/**
 * 后端 API 类型镜像（kb-system/retrieval/main.py 的 Pydantic 模型）。
 * 字段名严格对齐，避免后端漂移。改后端契约时同步改这里。
 */

// ── /chat 请求（main.py:127-134） ──
export interface ChatRequest {
  query: string;
  user_id: string;
  top_k?: number; // 默认 8，范围 1-20
}

// ── /chat 响应（main.py:154-172） ──

/** 单条引用句的校验结果（main.py:144-151）。 */
export interface CitationOut {
  sentence: string;
  refs: number[]; // [n] 编号
  passed: boolean;
  reason: "" | "overlap_pass" | "nli_pass" | "degraded";
  overlap_score: number;
}

/** [n] 编号 → chunk 回溯（main.py:137-152）。富字段供证据抽屉渲染。
 * 富字段后端默认带值，但旧进程/降级路径可能只回 chunk_id/doc_id——前端按 optional 处理。 */
export interface ChunkRefOut {
  chunk_id: string;
  doc_id: string;
  chunk_type?: string; // text/table/figure/code
  score?: number; // rerank 分（非 BM25/内积原生分）
  text?: string;
  parent_text?: string;
  classification?: number; // 密级 0 普通 / 1 重要 / 2 核心
  acl_groups?: string[];
}

export interface ChatResponse {
  answer: string;
  citations: CitationOut[];
  chunks: ChunkRefOut[];
  denied: boolean;
  denied_reason: DeniedReason;
  n_degraded: number;
  /** refused 子因：库里有但越权剔除光了（权限受限）。结构化字段，避免前端靠 answer 文本匹配（F1/F2）。 */
  truncated_by_acl?: boolean;
}

/**
 * denied_reason 枚举（main.py:158-161 + gen/refusal.py）。
 * - "refused"：检索无有效结果（含 ACL 收窄 truncated_by_acl）
 * - "injection_blocked"：query 命中注入攻击形态（§6.3 项1）
 * - "output_blocked"：生成答案泄漏系统提示/顺从注入（§6.3 项6）
 * - "generation_unavailable"：检索成功但生成失败
 * - "retrieval_unavailable"：检索基础设施失败
 */
export type DeniedReason =
  | "refused"
  | "injection_blocked"
  | "output_blocked"
  | "generation_unavailable"
  | "retrieval_unavailable"
  | "";

// ── /chat/stream SSE 事件（main.py:479-584） ──
//
// 事件序列：refused（早发，可选） → token(0..N) → done | error
// reasoning_content 服务端丢弃；引用后校验留 done 事件后整段做（不边流边校验）。

export interface SseRefusedEvent {
  event: "refused";
  answer: string;
  denied_reason?: DeniedReason; // injection_blocked 时带；普通 refused 不带
  /** ACL 收窄子因（库里有但越权剔除）。结构化字段，避免前端靠 answer 文本匹配（F1/F2）。 */
  truncated_by_acl?: boolean;
  request_id?: string; // M9：供 /feedback 回链快照
}

export interface SseTokenEvent {
  event: "token";
  content: string;
}

export interface SseDoneEvent {
  event: "done";
  citations: CitationOut[];
  chunks: ChunkRefOut[];
  n_degraded: number;
  request_id?: string; // M9：供 /feedback 回链快照
}

export interface SseErrorEvent {
  event: "error";
  reason: DeniedReason; // generation_unavailable / retrieval_unavailable / output_blocked
  category?: string; // output_blocked 时带（审查类别）
}

export type SseEvent =
  | SseRefusedEvent
  | SseTokenEvent
  | SseDoneEvent
  | SseErrorEvent;

// ── /health（main.py:57-67） ──
export interface HealthStatus {
  status: string;
  app: string;
  version: string;
  uptime_s: number;
  env: string;
  dependencies: Record<string, string>;
}

// ── auth（自服务层 §3，authz/router.py）──

export interface LoginRequest {
  email: string;
  password: string;
}

/** 用户出参（authz/router.py UserOut）。 */
export interface AppUser {
  user_id: string;
  email: string;
  display_name: string | null;
  clearance: number;
  is_admin: boolean;
  can_upload: boolean;
  disabled: boolean;
  groups: string[];
}

export interface LoginResponse {
  token: string;
  user: AppUser;
}

export interface MeResponse {
  user: AppUser;
}

// ── admin（自服务层 §4，authz/router.py）──

export interface CreateUserRequest {
  user_id: string;
  email: string;
  display_name?: string;
  password: string;
  clearance?: number;
  is_admin?: boolean;
  can_upload?: boolean;
  groups?: string[];
}

export interface PatchUserRequest {
  clearance?: number;
  is_admin?: boolean;
  can_upload?: boolean;
  disabled?: boolean;
  display_name?: string;
}

export interface GroupOut {
  group_id: string;
  name: string;
  description: string | null;
}

export interface CreateGroupRequest {
  group_id: string;
  name: string;
  description?: string;
}

// ── /documents（自服务层 §5 模块 C 上传 + §6 模块 D 版本治理，authz/router.py）──

/** documents.status 合法取值（ingested→parsed→chunked→indexed | failed）。 */
export type DocStatus =
  | "ingested"
  | "parsed"
  | "chunked"
  | "indexed"
  | "failed";

/** 后台管线 job 状态（tasks.py STAGES + failed）。done=管线完成。 */
export type JobStatus =
  | "queued"
  | "parsing"
  | "cleaning"
  | "chunking"
  | "indexing"
  | "done"
  | "failed";

/** 文档出参（router.py DocumentOut）。 */
export interface DocumentOut {
  doc_id: string;
  logical_key: string;
  version: number;
  is_current: boolean;
  status: DocStatus;
  filename: string | null; // 后端存 uri 列（复用），展示用
  classification: number; // 0/1/2
  acl_groups: string[];
  owner_id: string | null;
  source: string;
  size_bytes: number | null;
  mime: string | null;
  created_at: string | null;
  /** 软删除时间戳（非 null = 已下架，可恢复）。migration 0009。 */
  archived_at: string | null;
}

/** 版本治理信息（reingest_doc new_version 时返回）。 */
export interface VersionInfo {
  is_version: boolean;
  old_doc_id: string | null;
  old_version: number | null;
  new_version: number | null;
}

/** 上传响应（router.py UploadResponse）。 */
export interface UploadResponse {
  doc_id: string;
  job_id: string | null;
  status: "queued" | "duplicate";
  version_info: VersionInfo | null;
}

/** 后台 job 进度（tasks.py JobRecord.to_dict）。 */
export interface JobOut {
  job_id: string;
  doc_id: string;
  status: JobStatus;
  error: string | null;
  started_at: string | null;
  finished_at: string | null;
  needs_switch: boolean;
  old_doc_id: string | null;
}

/** GET /documents/{id}/status 响应。 */
export interface DocumentStatusResponse {
  doc_id: string;
  status: DocStatus;
  version: number;
  is_current: boolean;
  jobs: JobOut[];
}

// ── /retrieve（main.py:93-121） ──
// 检索台模式用：只检索不生成，展示越权剔除指标 + hits。

export type UseGrep = "auto" | "off" | "on";
export type HydeMode = "off" | "fallback" | "always";

export interface RetrieveRequest {
  query: string;
  user_id: string;
  top_k?: number; // 默认 8
  use_grep?: UseGrep; // 默认 auto
  hyde_mode?: HydeMode | null; // 默认用服务端设置（off）
}

/** /retrieve 的单条命中（main.py:107-113）。全 optional 防御字段缺失。 */
export interface RetrievedChunkOut {
  chunk_id: string;
  doc_id: string;
  score?: number; // rerank 分
  chunk_type?: string; // text/table/figure/code
  text?: string;
  parent_text?: string;
}

export interface RetrieveResponse {
  hits: RetrievedChunkOut[];
  truncated_by_acl: boolean; // 有越权剔除且授权项未填满 fuse_top（结果质量受影响）
  truncated_by_fuse_top?: boolean; // 达 fuse_top 上限（正常截断，非越权）
  refused: boolean; // rerank top-1 低于阈值 / 无命中
  n_candidates: number; // 融合后（ACL 前）候选数
  n_acl_filtered: number; // 第 3 层剔除的越权候选数（"越权剔除"指标，后端默认 0）
  request_id?: string; // M9：供 /feedback 回链快照
}

// ── /feedback（M9 §10.2，main.py FeedbackRequest/FeedbackResponse） ──

export interface FeedbackRequest {
  request_id: string;
  user_id: string;
  rating: 1 | -1; // +1 👍 / -1 👎
  bad_reason?: string; // wrong_citation / missing_info / hallucination / off_topic / other
  wrong_ref_n?: number; // 纠错：哪个 [n] 引用错
  note?: string;
}

export interface FeedbackResponse {
  ok: boolean;
  feedback_id?: number;
}

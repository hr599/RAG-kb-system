/**
 * API client。集中 base URL、token 管理、错误处理。
 *
 * 身份（自服务层 §3.4 dev 轻量自建）：登录拿 session token（HMAC 签名），存 localStorage，
 * 所有鉴权请求带 Authorization: Bearer。401 时清 token 并触发登录跳转（onUnauthorized 回调）。
 * 旧路径（body user_id）仍向后兼容 eval/_demo.py，前端升级后走 token。
 */

import type {
  AppUser,
  ChatRequest,
  ChatResponse,
  CreateGroupRequest,
  CreateUserRequest,
  DocumentOut,
  DocumentStatusResponse,
  FeedbackRequest,
  FeedbackResponse,
  GroupOut,
  HealthStatus,
  LoginRequest,
  LoginResponse,
  MeResponse,
  PatchUserRequest,
  RetrieveRequest,
  RetrieveResponse,
  UploadResponse,
} from "./types";

/** dev 走 vite proxy（/api → :8000），prod 同源或显式配。 */
export const BASE_URL = import.meta.env.VITE_API_BASE ?? "/api";

const TOKEN_KEY = "kb_session_token";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

// ── token 管理 ──

export function getToken(): string | null {
  return localStorage.getItem(TOKEN_KEY);
}

export function setToken(token: string): void {
  localStorage.setItem(TOKEN_KEY, token);
}

export function clearToken(): void {
  localStorage.removeItem(TOKEN_KEY);
}

/** 401 时调（App 注册跳登录页）。默认 alert + reload。 */
let _onUnauthorized: () => void = () => {
  clearToken();
  if (location.pathname !== "/login") location.href = "/login";
};

export function setOnUnauthorized(fn: () => void): void {
  _onUnauthorized = fn;
}

/** 统一的"未授权"处理：清 token + 触发跳登录（authFetch 与 streamChat 共用，审视 important#1）。 */
export function handleUnauthorized(): void {
  clearToken();
  _onUnauthorized();
}

/** 带鉴权头的 fetch wrapper。token 存在则带 Authorization: Bearer。401 触发登出。 */
export async function authFetch(
  path: string,
  options: RequestInit = {},
): Promise<Response> {
  const token = getToken();
  const headers = new Headers(options.headers);
  if (token) headers.set("Authorization", `Bearer ${token}`);
  if (options.body && !headers.has("Content-Type")) {
    headers.set("Content-Type", "application/json");
  }
  const res = await fetch(`${BASE_URL}${path}`, { ...options, headers });
  if (res.status === 401) {
    handleUnauthorized();
    throw new ApiError("未认证或登录已过期", 401);
  }
  return res;
}

/** 构造 RequestInit，signal 仅在提供时带上（exactOptionalPropertyTypes 友好）。 */
export function init(signal?: AbortSignal, json?: unknown): RequestInit {
  const init: RequestInit = {};
  if (signal) init.signal = signal;
  if (json !== undefined) {
    init.method = "POST";
    init.headers = { "Content-Type": "application/json" };
    init.body = JSON.stringify(json);
  }
  return init;
}

async function jsonOrThrow<T>(res: Response, failMsg: string): Promise<T> {
  if (!res.ok) {
    throw new ApiError(`${failMsg}：HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as T;
}

// ── auth 端点 ──

export async function postLogin(req: LoginRequest): Promise<LoginResponse> {
  const res = await authFetch("/auth/login", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return jsonOrThrow<LoginResponse>(res, "登录失败");
}

export async function getMe(): Promise<MeResponse> {
  const res = await authFetch("/auth/me");
  return jsonOrThrow<MeResponse>(res, "获取身份失败");
}

// ── admin 端点（自服务层 §4，is_admin gate）──

export async function adminListUsers(): Promise<AppUser[]> {
  const res = await authFetch("/admin/users");
  return jsonOrThrow<AppUser[]>(res, "获取用户列表失败");
}

export async function adminCreateUser(req: CreateUserRequest): Promise<AppUser> {
  const res = await authFetch("/admin/users", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return jsonOrThrow<AppUser>(res, "建号失败");
}

export async function adminPatchUser(user_id: string, req: PatchUserRequest): Promise<AppUser> {
  const res = await authFetch(`/admin/users/${encodeURIComponent(user_id)}`, {
    method: "PATCH",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return jsonOrThrow<AppUser>(res, "修改用户失败");
}

export async function adminAddGroup(user_id: string, group_id: string): Promise<AppUser> {
  const res = await authFetch(`/admin/users/${encodeURIComponent(user_id)}/groups`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ group_id }),
  });
  return jsonOrThrow<AppUser>(res, "加组失败");
}

export async function adminRemoveGroup(user_id: string, group_id: string): Promise<AppUser> {
  const res = await authFetch(
    `/admin/users/${encodeURIComponent(user_id)}/groups/${encodeURIComponent(group_id)}`,
    { method: "DELETE" },
  );
  return jsonOrThrow<AppUser>(res, "移组失败");
}

export async function adminListGroups(): Promise<GroupOut[]> {
  const res = await authFetch("/admin/groups");
  return jsonOrThrow<GroupOut[]>(res, "获取组列表失败");
}

export async function adminCreateGroup(req: CreateGroupRequest): Promise<GroupOut> {
  const res = await authFetch("/admin/groups", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(req),
  });
  return jsonOrThrow<GroupOut>(res, "建组失败");
}

export async function adminDeleteGroup(group_id: string): Promise<{ ok: boolean }> {
  const res = await authFetch(`/admin/groups/${encodeURIComponent(group_id)}`, {
    method: "DELETE",
  });
  return jsonOrThrow<{ ok: boolean }>(res, "删组失败");
}

// ── 既有端点（改走 authFetch） ──

export async function getHealth(signal?: AbortSignal): Promise<HealthStatus> {
  const res = await fetch(`${BASE_URL}/health`, init(signal));
  if (!res.ok) throw new ApiError(`健康检查失败：HTTP ${res.status}`, res.status);
  return (await res.json()) as HealthStatus;
}

/** 非流式 /chat（main.py:466）。流式见 streamChat.ts。 */
export async function postChat(req: ChatRequest, signal?: AbortSignal): Promise<ChatResponse> {
  const res = await authFetch("/chat", init(signal, req));
  return jsonOrThrow<ChatResponse>(res, "问答请求失败");
}

/** POST /retrieve（main.py:283）。只检索不生成，检索台模式用。 */
export async function postRetrieve(
  req: RetrieveRequest,
  signal?: AbortSignal,
): Promise<RetrieveResponse> {
  const res = await authFetch("/retrieve", init(signal, req));
  return jsonOrThrow<RetrieveResponse>(res, "检索请求失败");
}

/** POST /feedback（M9 §10.2）。提交 👍/👎 + 可选纠错/根因，经 request_id 回链快照。 */
export async function postFeedback(
  req: FeedbackRequest,
  signal?: AbortSignal,
): Promise<FeedbackResponse> {
  const res = await authFetch("/feedback", init(signal, req));
  return jsonOrThrow<FeedbackResponse>(res, "反馈提交失败");
}

// ── /documents 端点（自服务层 §5 模块 C 上传 + §6 模块 D 版本治理）──

export interface UploadOptions {
  target_groups?: string; // 逗号分隔；空则后端用上传者组（红线3 默认仅本组可见）
  classification?: number; // 0/1/2，默认 0
  parent_doc_id?: string; // 显式版本：指定父文档 → 取其 logical_key
}

/** POST /documents（multipart）。不走 authFetch 的 JSON 默认头——手动带 token + multipart。 */
export async function uploadDocument(
  file: File,
  opts: UploadOptions = {},
): Promise<UploadResponse> {
  const fd = new FormData();
  fd.append("file", file);
  if (opts.target_groups) fd.append("target_groups", opts.target_groups);
  if (opts.classification !== undefined)
    fd.append("classification", String(opts.classification));
  if (opts.parent_doc_id) fd.append("parent_doc_id", opts.parent_doc_id);
  // FormData 不能预设 Content-Type（浏览器自动加 boundary），故手动构 headers
  const headers: Record<string, string> = {};
  const token = getToken();
  if (token) headers["Authorization"] = `Bearer ${token}`;
  const res = await fetch(`${BASE_URL}/documents`, { method: "POST", headers, body: fd });
  if (res.status === 401) {
    handleUnauthorized();
    throw new ApiError("未认证或登录已过期", 401);
  }
  return jsonOrThrow<UploadResponse>(res, "上传失败");
}

export interface ListDocumentsParams {
  mine?: boolean;
  group?: string;
  status_filter?: string;
  /** 含版本候选文档（is_current=false，仅 owner 自己的）。审视前端 review B1。 */
  include_candidates?: boolean;
  /** 含已软删除文档（archived_at 非空，仅 owner 自己的）。供"已下架"区显示 + 恢复。 */
  include_archived?: boolean;
  limit?: number;
}

/** GET /documents。列文档（owner 或组交集权限过滤）。 */
export async function listDocuments(
  params: ListDocumentsParams = {},
): Promise<DocumentOut[]> {
  const qs = new URLSearchParams();
  if (params.mine) qs.set("mine", "true");
  if (params.group) qs.set("group", params.group);
  if (params.status_filter) qs.set("status_filter", params.status_filter);
  if (params.include_candidates) qs.set("include_candidates", "true");
  if (params.include_archived) qs.set("include_archived", "true");
  if (params.limit) qs.set("limit", String(params.limit));
  const q = qs.toString();
  const res = await authFetch(`/documents${q ? `?${q}` : ""}`);
  return jsonOrThrow<DocumentOut[]>(res, "获取文档列表失败");
}

/** GET /documents/{id}。文档详情。 */
export async function getDocument(doc_id: string): Promise<DocumentOut> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}`);
  return jsonOrThrow<DocumentOut>(res, "获取文档详情失败");
}

/** GET /documents/{id}/status。入库进度（doc.status + 内存 job registry）。 */
export async function getDocumentStatus(
  doc_id: string,
): Promise<DocumentStatusResponse> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}/status`);
  return jsonOrThrow<DocumentStatusResponse>(res, "获取入库进度失败");
}

/** GET /documents/{id}/versions。版本历史（同 logical_key 所有版本）。 */
export async function listDocumentVersions(
  doc_id: string,
): Promise<DocumentOut[]> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}/versions`);
  return jsonOrThrow<DocumentOut[]>(res, "获取版本历史失败");
}

/** POST /documents/{id}/retry。重跑入库管线（failed 时）。 */
export async function retryDocument(doc_id: string): Promise<UploadResponse> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}/retry`, {
    method: "POST",
  });
  return jsonOrThrow<UploadResponse>(res, "重试失败");
}

/** POST /documents/{id}/soft-delete。软删除/下架（owner+admin）。可恢复。 */
export async function softDeleteDocument(
  doc_id: string,
): Promise<{ ok: boolean; doc_id: string }> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}/soft-delete`, {
    method: "POST",
  });
  return jsonOrThrow<{ ok: boolean; doc_id: string }>(res, "下架失败");
}

/** POST /documents/{id}/restore。恢复软删除的文档（owner+admin）。 */
export async function restoreDocument(
  doc_id: string,
): Promise<{ ok: boolean; doc_id: string }> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}/restore`, {
    method: "POST",
  });
  return jsonOrThrow<{ ok: boolean; doc_id: string }>(res, "恢复失败");
}

/** DELETE /documents/{id}。硬删除/彻底清除（⚠ 仅 admin）。不可恢复。 */
export async function hardDeleteDocument(
  doc_id: string,
): Promise<{ ok: boolean; doc_id: string }> {
  const res = await authFetch(`/documents/${encodeURIComponent(doc_id)}`, {
    method: "DELETE",
  });
  return jsonOrThrow<{ ok: boolean; doc_id: string }>(res, "彻底删除失败");
}

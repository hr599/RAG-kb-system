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

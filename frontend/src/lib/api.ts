/**
 * API client。集中 base URL 与错误处理。
 *
 * 身份：当前 user_id 走请求体（后端 ChatRequest.user_id，main.py:133）。私有化后挪到
 * 网关头 X-User-Id，届时只改这里（frontend-design §8）。
 *
 * 连不上后端时抛 ApiError，调用方给清晰错态（对齐 eval/_demo.py:72-75）。
 */

import type {
  ChatRequest,
  ChatResponse,
  FeedbackRequest,
  FeedbackResponse,
  HealthStatus,
  RetrieveRequest,
  RetrieveResponse,
} from "./types";

/** dev 走 vite proxy（/api → :8000），prod 同源或显式配。 */
export const BASE_URL = import.meta.env.VITE_API_BASE ?? "/api";

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status?: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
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

export async function getHealth(signal?: AbortSignal): Promise<HealthStatus> {
  const res = await fetch(`${BASE_URL}/health`, init(signal));
  if (!res.ok) {
    throw new ApiError(`健康检查失败：HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as HealthStatus;
}

/** 非流式 /chat（main.py:466）。流式见 streamChat.ts。 */
export async function postChat(req: ChatRequest, signal?: AbortSignal): Promise<ChatResponse> {
  const res = await fetch(`${BASE_URL}/chat`, init(signal, req));
  if (!res.ok) {
    throw new ApiError(`问答请求失败：HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as ChatResponse;
}

/** POST /retrieve（main.py:283）。只检索不生成，检索台模式用。 */
export async function postRetrieve(
  req: RetrieveRequest,
  signal?: AbortSignal,
): Promise<RetrieveResponse> {
  const res = await fetch(`${BASE_URL}/retrieve`, init(signal, req));
  if (!res.ok) {
    throw new ApiError(`检索请求失败：HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as RetrieveResponse;
}

/** POST /feedback（M9 §10.2）。提交 👍/👎 + 可选纠错/根因，经 request_id 回链快照。 */
export async function postFeedback(
  req: FeedbackRequest,
  signal?: AbortSignal,
): Promise<FeedbackResponse> {
  const res = await fetch(`${BASE_URL}/feedback`, init(signal, req));
  if (!res.ok) {
    throw new ApiError(`反馈提交失败：HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as FeedbackResponse;
}

/**
 * 流式问答：POST /chat/stream + SSE 解析（main.py:587-594）。
 *
 * 返回 AsyncGenerator<SseEvent>，调用方（useChat）按 event 分派：token 累积、done 收尾、
 * refused/error 切拒答章。
 *
 * 不用 EventSource（只支持 GET）—— POST + fetch ReadableStream（§3.4）。
 */

import { ApiError, BASE_URL, getToken, handleUnauthorized, init } from "./api";
import { parseSseStream } from "./sse";
import type {
  ChatRequest,
  DeniedReason,
  SseDoneEvent,
  SseErrorEvent,
  SseEvent,
  SseRefusedEvent,
  SseTokenEvent,
} from "./types";

/**
 * 发起流式问答。
 *
 * 网络层失败（连不上后端 / 非 2xx）抛 ApiError；SSE 协议内的 error 事件（生成/检索失败）
 * 作为正常事件 yield（前端切"暂不可用"章），不抛。这区分"连不上"vs"连上了但服务报错"。
 *
 * @param onAbort 可选，注册 AbortSignal 的回调（让调用方后续能 abort）
 */
export async function* streamChat(
  req: ChatRequest,
  signal?: AbortSignal,
): AsyncGenerator<SseEvent> {
  const reqInit = init(signal, req);
  const token = getToken();
  if (token) {
    const headers = new Headers(reqInit.headers);
    headers.set("Authorization", `Bearer ${token}`);
    reqInit.headers = headers;
  }
  const res = await fetch(`${BASE_URL}/chat/stream`, reqInit);
  if (res.status === 401) {
    handleUnauthorized();
    throw new ApiError("登录已过期", 401);
  }
  if (!res.ok) {
    throw new ApiError(`流式问答请求失败：HTTP ${res.status}`, res.status);
  }

  for await (const raw of parseSseStream(res)) {
    const evt = coerceEvent(raw);
    if (evt) yield evt;
  }
}

/** 把原始 JSON dict 收敛成类型化 SseEvent（防御后端字段缺失/脏值）。 */
function coerceEvent(raw: Record<string, unknown>): SseEvent | null {
  const event = raw["event"];
  switch (event) {
    case "token": {
      const content = raw["content"];
      if (typeof content !== "string") return null;
      return { event: "token", content } satisfies SseTokenEvent;
    }
    case "refused": {
      const answer = raw["answer"];
      const deniedReason = raw["denied_reason"];
      const truncated = raw["truncated_by_acl"];
      const rid = raw["request_id"];
      return {
        event: "refused",
        answer: typeof answer === "string" ? answer : "",
        ...(typeof deniedReason === "string" && deniedReason
          ? { denied_reason: deniedReason as DeniedReason }
          : {}),
        ...(truncated === true ? { truncated_by_acl: true } : {}),
        ...(typeof rid === "string" && rid ? { request_id: rid } : {}),
      } satisfies SseRefusedEvent;
    }
    case "done": {
      const rid = raw["request_id"];
      return {
        event: "done",
        citations: Array.isArray(raw["citations"]) ? (raw["citations"] as SseDoneEvent["citations"]) : [],
        chunks: Array.isArray(raw["chunks"]) ? (raw["chunks"] as SseDoneEvent["chunks"]) : [],
        n_degraded: typeof raw["n_degraded"] === "number" ? raw["n_degraded"] : 0,
        ...(typeof rid === "string" && rid ? { request_id: rid } : {}),
      } satisfies SseDoneEvent;
    }
    case "error":
      return {
        event: "error",
        reason: (typeof raw["reason"] === "string" ? raw["reason"] : "generation_unavailable") as DeniedReason,
        ...(typeof raw["category"] === "string" && raw["category"]
          ? { category: raw["category"] }
          : {}),
      } satisfies SseErrorEvent;
    default:
      return null; // 未知事件忽略（前向兼容）
  }
}

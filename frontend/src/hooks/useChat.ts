import { useCallback, useRef, useState } from "react";
import { streamChat } from "@/lib/streamChat";
import type {
  ChatResponse,
  ChunkRefOut,
  CitationOut,
  DeniedReason,
  SseEvent,
} from "@/lib/types";

/** 单轮问答的展示状态。 */
export interface Turn {
  id: string;
  query: string;
  /** 逐 token 累积的答案（流式中途也有值）。 */
  answer: string;
  /** done 事件到达后才填充（引用后校验是整段后做的，§3.4）。 */
  citations: CitationOut[];
  chunks: ChunkRefOut[];
  n_degraded: number;
  status: TurnStatus;
  /** denied/error 时的原因（answered 时为 undefined）。 */
  denied_reason?: DeniedReason;
  /** refused 子因：ACL 收窄（权限受限）。结构化字段（F1/F2）。 */
  truncated_by_acl?: boolean;
  /** error 事件的 category（仅 output_blocked 时有值）。 */
  errorCategory?: string;
  /** M9：本轮请求 id（done/refused 事件带），供 /feedback 回链快照。 */
  requestId?: string;
}

export type TurnStatus =
  | "streaming" // 正在收 token
  | "answered" // done，正常作答
  | "denied" // refused / injection_blocked / output_blocked
  | "error"; // generation_unavailable / retrieval_unavailable / 网络断

export interface ChatState {
  turns: Turn[];
  /** 当前流式中的轮次（status=streaming）；无则 null。 */
  active: Turn | null;
}

export interface ActiveRef {
  turnId: string;
  n: number;
}

export interface UseChatApi {
  state: ChatState;
  /** 当前点开的 [n]（带 turnId，避免多轮错位）。null=关。 */
  activeRef: ActiveRef | null;
  /** 发起新一轮问答。user_id 由调用方从 useUser 传入。 */
  ask: (query: string, userId: string) => Promise<void>;
  /** 点 [n] 开/关证据抽屉。turnId 锁定所属轮次。 */
  selectRef: (turnId: string, n: number | null) => void;
  /** 是否正在流式（禁用输入框）。 */
  isStreaming: boolean;
}

export function useChat(): UseChatApi {
  const [state, setState] = useState<ChatState>({ turns: [], active: null });
  const [activeRef, setActiveRef] = useState<ActiveRef | null>(null);
  const abortRef = useRef<AbortController | null>(null);

  /** 用 reducer 风格更新指定 id 的 turn（setState updater 拿最新 state，无 stale）。 */
  const update = useCallback((id: string, mut: (t: Turn) => Turn) => {
    setState((s) => {
      const turns = s.turns.map((t) => (t.id === id ? mut(t) : t));
      const nextActive = s.active && s.active.id === id ? turns.find((t) => t.id === id) ?? null : s.active;
      return { turns, active: nextActive };
    });
  }, []);

  const ask = useCallback(
    async (query: string, userId: string) => {
      const id = crypto.randomUUID();
      const seed: Turn = {
        id,
        query,
        answer: "",
        citations: [],
        chunks: [],
        n_degraded: 0,
        status: "streaming",
      };
      setActiveRef(null); // 新一轮提问：关掉上一轮的证据抽屉
      setState((s) => ({ turns: [...s.turns, seed], active: seed }));

      const controller = new AbortController();
      abortRef.current = controller;

      try {
        for await (const evt of streamChat(
          { query, user_id: userId },
          controller.signal,
        )) {
          // setState updater 拿最新 state，applyEvent 纯函数累积 token，无 stale
          update(id, (t) => applyEvent(evt, t));
        }
      } catch (err) {
        if ((err as Error).name === "AbortError") return;
        update(id, (t) => ({ ...t, status: "error" }));
      } finally {
        if (abortRef.current === controller) abortRef.current = null;
      }
    },
    [update],
  );

  const selectRef = useCallback((turnId: string, n: number | null) => {
    setActiveRef((cur) =>
      cur && cur.turnId === turnId && cur.n === n ? null : n == null ? null : { turnId, n },
    );
  }, []);

  return {
    state,
    activeRef,
    ask,
    selectRef,
    isStreaming: state.active?.status === "streaming",
  };
}

/** 把单个 SSE 事件应用到 turn，返回新 turn（pure）。 */
function applyEvent(evt: SseEvent, t: Turn): Turn {
  switch (evt.event) {
    case "token":
      return { ...t, answer: t.answer + evt.content };
    case "done": {
      // 校验印 + chunks 在 done 才到（引用后校验是整段后做的，如实呈现）
      const turn: Turn = {
        ...t,
        status: "answered",
        citations: evt.citations,
        chunks: evt.chunks,
        n_degraded: evt.n_degraded,
      };
      if (evt.request_id) turn.requestId = evt.request_id;
      return turn;
    }
    case "refused": {
      // injection_blocked 带 denied_reason；普通 refused（无据/ACL 收窄）按 answer 文本呈现。
      // truncated_by_acl 结构化区分权限受限 vs 真无内容（F1/F2），不再靠 answer 文本匹配。
      const turn: Turn = {
        ...t,
        status: "denied",
        answer: evt.answer,
        denied_reason: (evt.denied_reason ?? "refused") as DeniedReason,
      };
      if (evt.truncated_by_acl) turn.truncated_by_acl = true;
      if (evt.request_id) turn.requestId = evt.request_id;
      return turn;
    }
    case "error": {
      const base: Turn = { ...t, status: "error", denied_reason: evt.reason };
      if (evt.reason === "output_blocked") {
        base.status = "denied";
        // 审视：token 已流出无法撤回（后端架构局限 main.py:640），但前端不应把可疑文本
        // （可能泄漏系统提示/顺从注入）固化在 DOM——清空 answer，只留 VerdictStamp。
        base.answer = "";
        if (evt.category !== undefined) base.errorCategory = evt.category;
      }
      return base;
    }
  }
}

/** 从 ChatResponse（非流式 /chat，备用）构造 Turn。当前主路径是流式。 */
export function turnFromResponse(query: string, resp: ChatResponse): Turn {
  const turn: Turn = {
    id: crypto.randomUUID(),
    query,
    answer: resp.answer,
    citations: resp.citations,
    chunks: resp.chunks,
    n_degraded: resp.n_degraded,
    status: resp.denied ? "denied" : "answered",
  };
  if (resp.denied) {
    turn.denied_reason = resp.denied_reason;
    if (resp.truncated_by_acl) turn.truncated_by_acl = true;
  }
  return turn;
}

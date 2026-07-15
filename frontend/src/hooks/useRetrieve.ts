import { useCallback, useRef, useState } from "react";
import { postRetrieve, ApiError } from "@/lib/api";
import type { RetrieveResponse } from "@/lib/types";

/**
 * 检索台编排：调 /retrieve（不生成），展示越权剔除指标 + hits（frontend-design §3.7）。
 *
 * 与 useChat 分离：检索台是"看内部"的演示视图，不混入问答 history。state 只保留最近一次
 * 结果（演示场景是切角色对比，不需要历史栈）。
 */
export interface RetrieveState {
  result: RetrieveResponse | null;
  query: string;
  loading: boolean;
  error: string | null; // 网络层错误文案；SSE 内 refused 不算 error（是正常结果）
}

export interface UseRetrieveApi {
  state: RetrieveState;
  run: (query: string, userId: string) => Promise<void>;
  isRunning: boolean;
}

export function useRetrieve(): UseRetrieveApi {
  const [state, setState] = useState<RetrieveState>({
    result: null,
    query: "",
    loading: false,
    error: null,
  });
  const abortRef = useRef<AbortController | null>(null);

  const run = useCallback(async (query: string, userId: string) => {
    // 中止上一个在途请求（连点两次时，前一个的 setState 不会晚到覆盖新结果）
    abortRef.current?.abort();
    const controller = new AbortController();
    abortRef.current = controller;
    setState({ result: null, query, loading: true, error: null });
    try {
      const result = await postRetrieve({ query, user_id: userId }, controller.signal);
      setState({ result, query, loading: false, error: null });
    } catch (err) {
      if ((err as Error).name === "AbortError") return;
      const msg = err instanceof ApiError ? err.message : "检索请求失败";
      setState({ result: null, query, loading: false, error: msg });
    } finally {
      if (abortRef.current === controller) abortRef.current = null;
    }
  }, []);

  return { state, run, isRunning: state.loading };
}

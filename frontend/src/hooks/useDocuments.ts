import { useCallback, useEffect, useRef, useState } from "react";
import {
  ApiError,
  hardDeleteDocument,
  listDocuments,
  restoreDocument,
  retryDocument,
  softDeleteDocument,
  uploadDocument,
  type UploadOptions,
} from "@/lib/api";
import type { DocumentOut, UploadResponse } from "@/lib/types";

/**
 * 文档列表 + 上传 + 入库进度轮询（自服务层 §5 模块 C）。
 *
 * 审视前端 review（多轮收敛）：
 * - I1：按需激活（enabled 仅文档模式时 true），非文档模式不调 listDocuments/不轮询。
 * - I2 + 第2轮🔴：inFlight 提升为 state（触发 effect 重跑，保证轮询在首次 refresh
 *   完成、inFlight 变 true 后真能启动）；enabled 用 enabledRef（防闭包过时，切走模式
 *   时 tick 读到最新 false 而停止）。后台轮询 silent=true 不触发 loading（防刷新图标闪烁）。
 * - I3/I4：retry 返回结果/抛错，让调用方给行内反馈。
 * - B1：listDocuments 带 include_candidates=true，让版本候选文档（is_current=false，
 *   先索引后切 §6.5.5）也能被 owner 看到（否则新版本上传后不可见）。
 * - upload 返回 UploadResponse（含 version_info），让 UploadPanel 能提示"v2 候选版排队中"。
 */

const POLL_INTERVAL = 2000;

/** status 是否为在途（需继续轮询）。 */
function isInFlight(d: DocumentOut): boolean {
  return d.status !== "indexed" && d.status !== "failed";
}

export interface UseDocumentsApi {
  docs: DocumentOut[];
  loading: boolean; // 仅首次加载/手动刷新时 true（后台轮询不触发）
  uploading: boolean;
  error: string | null;
  upload: (file: File, opts: UploadOptions) => Promise<UploadResponse>;
  retry: (doc_id: string) => Promise<void>;
  softDelete: (doc_id: string) => Promise<void>;
  restore: (doc_id: string) => Promise<void>;
  hardDelete: (doc_id: string) => Promise<void>;
  refresh: () => Promise<void>;
}

export function useDocuments(enabled: boolean): UseDocumentsApi {
  const [docs, setDocs] = useState<DocumentOut[]>([]);
  const [loading, setLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  // inFlight 作 state（第2轮🔴1）：refresh 完成后 setInFlight(true) 会触发轮询 effect 重跑，
  // 保证"首次进文档模式 → refresh 异步完成 → inFlight 变 true → 轮询真启动"。
  const [inFlight, setInFlight] = useState(false);
  // enabledRef（第2轮🔴2）：tick 回调读 ref 而非闭包 enabled，防切走模式时读到旧值导致泄漏。
  const enabledRef = useRef(enabled);
  enabledRef.current = enabled;

  const refresh = useCallback(async (silent = false) => {
    if (!silent) setLoading(true);
    setError(null);
    try {
      // include_candidates + include_archived：版本候选 + 已下架文档都能被 owner 看到
      const list = await listDocuments({ include_candidates: true, include_archived: true });
      setDocs(list);
      setInFlight(list.some(isInFlight)); // 作 state，触发轮询 effect 重跑
    } catch (err) {
      const msg = err instanceof ApiError ? err.message : "获取文档列表失败";
      setError(msg);
    } finally {
      if (!silent) setLoading(false);
    }
  }, []);

  const upload = useCallback(
    async (file: File, opts: UploadOptions) => {
      setUploading(true);
      setError(null);
      try {
        const resp = await uploadDocument(file, opts);
        await refresh(true); // 静默刷新（新文档入列表，inFlight 变 true 触发轮询）
        return resp;
      } catch (err) {
        const msg = err instanceof ApiError ? err.message : "上传失败";
        setError(msg);
        throw err;
      } finally {
        setUploading(false);
      }
    },
    [refresh],
  );

  const retry = useCallback(
    async (doc_id: string) => {
      setError(null);
      try {
        await retryDocument(doc_id);
        await refresh(true);
      } catch (err) {
        throw err; // 让 DocumentList 给行内反馈（I3/I4：409 版本冲突等）
      }
    },
    [refresh],
  );

  const softDelete = useCallback(
    async (doc_id: string) => {
      setError(null);
      try {
        await softDeleteDocument(doc_id);
        await refresh(true);
      } catch (err) {
        throw err;
      }
    },
    [refresh],
  );

  const restore = useCallback(
    async (doc_id: string) => {
      setError(null);
      try {
        await restoreDocument(doc_id);
        await refresh(true);
      } catch (err) {
        throw err;
      }
    },
    [refresh],
  );

  const hardDelete = useCallback(
    async (doc_id: string) => {
      setError(null);
      try {
        await hardDeleteDocument(doc_id);
        await refresh(true);
      } catch (err) {
        throw err;
      }
    },
    [refresh],
  );

  // 挂载 + enabled 变化时加载一次
  useEffect(() => {
    if (!enabled) return;
    void refresh(false);
  }, [enabled, refresh]);

  // 轮询（第3轮🔴修复）：tick 自调度成链（setTimeout 内排下一个 setTimeout），不依赖
  // effect 重跑——因 setInFlight(true) 在 true→true 时 React bailout 不重跑。
  // 停止靠：① inFlight 变 false（refresh 完成后稳定）→ effect deps 变 → cleanup cancelled=true；
  //        ② enabled 变 false（切走模式）→ effect cleanup cancelled=true。
  // tick 内 await 前后各判一次 cancelled（防 await 期间 cleanup 的竞态多排 timer）。
  useEffect(() => {
    if (!enabled || !inFlight) return;
    let cancelled = false;
    let timer: number;
    const tick = async () => {
      if (cancelled || !enabledRef.current) return;
      await refresh(true);
      if (cancelled || !enabledRef.current) return; // await 后再审（防 cleanup 竞态）
      timer = window.setTimeout(tick, POLL_INTERVAL); // 自调度成链
    };
    timer = window.setTimeout(tick, POLL_INTERVAL);
    return () => {
      cancelled = true;
      window.clearTimeout(timer);
    };
  }, [enabled, inFlight, refresh]);

  return { docs, loading, uploading, error, upload, retry, softDelete, restore, hardDelete, refresh };
}

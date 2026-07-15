import { useState } from "react";
import { ChevronDown, ChevronRight, RefreshCw } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ApiError, listDocumentVersions } from "@/lib/api";
import type { DocStatus, DocumentOut } from "@/lib/types";
import type { useDocuments } from "@/hooks/useDocuments";

/**
 * 文档列表（自服务层 §7.5）。印章式入库进度（ingested→indexed）。
 *
 * 审视前端 review：
 * - B1：列表含版本候选文档（is_current=false，后端 include_candidates），用"候选版"Badge 标记，
 *   让上传者能看到新版本的入库进度（否则不可见）。版本血缘细节通过展开 /versions 看。
 * - I3/I4：retry 行内反馈（retrying 状态 + 失败显示 409 等具体错误）。
 * - I5：status 直接展示 doc.status 映射（粗粒度但准确）；细粒度 job 阶段待后续接 getDocumentStatus。
 */

interface Props {
  api: ReturnType<typeof useDocuments>;
}

/** status → 中文标签 + 语义色（印章式）。 */
function statusLabel(s: DocStatus): { label: string; variant: "neutral" | "verify" | "amber" | "seal" } {
  switch (s) {
    case "indexed":
      return { label: "已索引", variant: "verify" };
    case "failed":
      return { label: "失败", variant: "seal" };
    case "ingested":
      return { label: "已入库·排队解析", variant: "amber" };
    case "parsed":
      return { label: "已解析", variant: "neutral" };
    case "chunked":
      return { label: "已切分", variant: "neutral" };
    default:
      return { label: s, variant: "neutral" };
  }
}

export function DocumentList({ api }: Props) {
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  const [versions, setVersions] = useState<DocumentOut[]>([]);
  const [loadingVersions, setLoadingVersions] = useState(false);
  // 行级 retry 状态（I3/I4）：doc_id → "retrying" | errorMsg
  const [retryState, setRetryState] = useState<Record<string, string>>({});

  const toggleVersions = async (d: DocumentOut) => {
    if (expandedKey === d.doc_id) {
      setExpandedKey(null);
      return;
    }
    setExpandedKey(d.doc_id);
    setLoadingVersions(true);
    try {
      const v = await listDocumentVersions(d.doc_id);
      setVersions(v);
    } catch {
      setVersions([]);
    } finally {
      setLoadingVersions(false);
    }
  };

  const onRetry = async (doc_id: string) => {
    setRetryState((s) => ({ ...s, [doc_id]: "retrying" }));
    try {
      await api.retry(doc_id);
      setRetryState((s) => {
        const next = { ...s };
        delete next[doc_id];
        return next;
      });
    } catch (err) {
      // I4：解析 status 给具体提示（409 版本冲突 / 403 无权限 等）
      const status = err instanceof ApiError ? err.status : undefined;
      let msg = (err as Error).message || "重试失败";
      if (status === 409) msg = "此候选版无法成为当前版（已有更高版本在位）";
      else if (status === 403) msg = "无上传权限";
      setRetryState((s) => ({ ...s, [doc_id]: msg }));
    }
  };

  if (api.loading && api.docs.length === 0) {
    return <p className="font-mono text-sm text-ink-muted">加载文档列表…</p>;
  }
  if (api.docs.length === 0) {
    return (
      <div className="rounded-card border border-hairline bg-surface p-8 text-center">
        <p className="text-sm text-ink-muted">
          还没有文档。用上面的面板上传公开/合成 PDF。
        </p>
      </div>
    );
  }

  return (
    <div className="rounded-card border border-hairline bg-surface shadow-card">
      <div className="flex items-center justify-between border-b border-hairline px-4 py-3">
        <h2 className="font-display text-base text-ink">我的文档</h2>
        <Button variant="ghost" size="sm" onClick={() => void api.refresh()} disabled={api.loading}>
          <RefreshCw className={"h-4 w-4 " + (api.loading ? "animate-spin" : "")} />
          刷新
        </Button>
      </div>

      <div className="divide-y divide-hairline">
        {api.docs.map((d) => {
          const st = statusLabel(d.status);
          const expanded = expandedKey === d.doc_id;
          const rs = retryState[d.doc_id];
          return (
            <div key={d.doc_id} className="px-4 py-3">
              <div className="flex items-center gap-3">
                <button
                  onClick={() => void toggleVersions(d)}
                  className="text-ink-muted hover:text-ink"
                  aria-label={expanded ? "收起版本" : "展开版本"}
                >
                  {expanded ? (
                    <ChevronDown className="h-4 w-4" />
                  ) : (
                    <ChevronRight className="h-4 w-4" />
                  )}
                </button>

                <div className="min-w-0 flex-1">
                  <p className="truncate text-sm text-ink">
                    {d.filename ?? d.doc_id}
                  </p>
                  <div className="mt-1 flex flex-wrap items-center gap-2">
                    <Badge variant="neutral">v{d.version}</Badge>
                    <Badge variant={st.variant}>{st.label}</Badge>
                    <Badge variant="amber">L{d.classification}</Badge>
                    {d.acl_groups.map((g) => (
                      <Badge key={g} variant="focus">{g}</Badge>
                    ))}
                    <span className="font-mono text-xs text-ink-muted" title={d.doc_id}>
                      {d.doc_id.slice(0, 8)}…
                    </span>
                    {d.size_bytes != null && (
                      <span className="font-mono text-xs text-ink-muted">
                        {(d.size_bytes / 1024).toFixed(1)}KB
                      </span>
                    )}
                  </div>
                </div>

                {/* 版本候选标记（B1）：is_current=false = 先索引后切指针的新版本候选。
                    入库完成后 finalize 切指针 → 变 true。此处让上传者看到候选进度。 */}
                {!d.is_current && (
                  <Badge variant="amber">候选版·索引中</Badge>
                )}

                {/* failed → 重试（I3/I4 行内反馈） */}
                {d.status === "failed" && (
                  <div className="flex flex-col items-end gap-1">
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() => void onRetry(d.doc_id)}
                      disabled={rs === "retrying"}
                    >
                      {rs === "retrying" ? "重试中…" : "重试"}
                    </Button>
                    {rs && rs !== "retrying" && (
                      <span className="font-mono text-xs text-seal">{rs}</span>
                    )}
                  </div>
                )}
              </div>

              {/* 展开版本历史 */}
              {expanded && (
                <div className="mt-3 ml-8 border-l border-hairline pl-4">
                  {loadingVersions ? (
                    <p className="font-mono text-xs text-ink-muted">加载版本历史…</p>
                  ) : versions.length === 0 ? (
                    <p className="font-mono text-xs text-ink-muted">无版本历史。</p>
                  ) : (
                    <ul className="space-y-1.5">
                      {versions.map((v) => {
                        const vst = statusLabel(v.status);
                        return (
                          <li key={v.doc_id} className="flex items-center gap-2">
                            <span className="font-mono text-xs text-ink-muted">
                              v{v.version}
                            </span>
                            <Badge variant={vst.variant}>{vst.label}</Badge>
                            {v.is_current ? (
                              <Badge variant="verify">当前版</Badge>
                            ) : (
                              <span className="font-mono text-xs text-ink-muted">
                                {v.status === "indexed" ? "旧版（已下架向量）" : "候选版"}
                              </span>
                            )}
                            <span className="font-mono text-xs text-ink-muted" title={v.doc_id}>
                              {v.doc_id.slice(0, 8)}…
                            </span>
                          </li>
                        );
                      })}
                    </ul>
                  )}
                </div>
              )}
            </div>
          );
        })}
      </div>
    </div>
  );
}

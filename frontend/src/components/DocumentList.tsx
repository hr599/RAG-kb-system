import { useState } from "react";
import { ArchiveRestore, ChevronDown, ChevronRight, RefreshCw, Trash2 } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { ApiError, listDocumentVersions } from "@/lib/api";
import type { DocStatus, DocumentOut } from "@/lib/types";
import type { useDocuments } from "@/hooks/useDocuments";

/**
 * 文档列表（自服务层 §7.5）。印章式入库进度（ingested→indexed）。
 *
 * 文档生命周期操作（删除/弃用功能）：
 * - 正常文档：显示"下架"按钮（owner+admin，软删除）
 * - 已下架（archived_at 非空）：灰色行 + "已下架" Badge + "恢复"按钮 + （admin）"彻底删除"按钮
 * - 版本候选（is_current=false + archived_at=null）：显示"候选版" Badge（索引中）
 * - failed：显示"重试"按钮
 *
 * 权限：软删/恢复 = owner+admin；硬删除 = 仅 admin（后端 gate）。
 */

interface Props {
  api: ReturnType<typeof useDocuments>;
  isAdmin: boolean;
  /** 当前用户 user_id（审视 I2：判断文档 owner，非 owner 非 admin 隐藏下架/恢复按钮）。 */
  currentUserId: string;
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

export function DocumentList({ api, isAdmin, currentUserId }: Props) {
  const [expandedKey, setExpandedKey] = useState<string | null>(null);
  // 审视：versions/loadingVersions 按 doc_id 分键，避免多文档切换/轮询刷新时
  // 单一 state 互相覆盖（一个文档的请求 finally 设 false 会把另一个在途的也清掉 → 卡在加载中）。
  const [versionsMap, setVersionsMap] = useState<Record<string, DocumentOut[]>>({});
  const [loadingMap, setLoadingMap] = useState<Record<string, boolean>>({});
  // 行级操作状态：doc_id → 状态字符串（"xxxing" 表示进行中，其它为错误文案）
  const [opState, setOpState] = useState<Record<string, string>>({});

  const toggleVersions = async (d: DocumentOut) => {
    if (expandedKey === d.doc_id) {
      setExpandedKey(null);
      return;
    }
    setExpandedKey(d.doc_id);
    setLoadingMap((m) => ({ ...m, [d.doc_id]: true }));
    try {
      const v = await listDocumentVersions(d.doc_id);
      setVersionsMap((m) => ({ ...m, [d.doc_id]: v }));
    } catch {
      setVersionsMap((m) => ({ ...m, [d.doc_id]: [] }));
    } finally {
      setLoadingMap((m) => ({ ...m, [d.doc_id]: false }));
    }
  };

  /** 通用行内操作执行器：设进行中态 → 调 api → 失败显示具体错误（409/403 等）。 */
  const runOp = async (
    doc_id: string,
    busyKey: string,
    fn: (id: string) => Promise<void>,
    errHints?: Record<number, string>,
  ) => {
    setOpState((s) => ({ ...s, [doc_id]: busyKey }));
    try {
      await fn(doc_id);
      setOpState((s) => {
        const next = { ...s };
        delete next[doc_id];
        return next;
      });
    } catch (err) {
      const status = err instanceof ApiError ? err.status : undefined;
      let msg = (err as Error).message || "操作失败";
      if (status && errHints?.[status]) msg = errHints[status];
      setOpState((s) => ({ ...s, [doc_id]: msg }));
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
          const os = opState[d.doc_id];
          const isArchived = d.archived_at != null;
          // 审视 I1：区分三种 is_current=false 的文档：
          //   候选版：未完成索引（status≠indexed），先索引后切指针中
          //   已 finalize 旧版：已 indexed，被新版本顶替（archived_at=null）
          //   已下架：archived_at 非空（软删除）
          const isCandidate = !d.is_current && !isArchived && d.status !== "indexed";
          const isStaleVersion = !d.is_current && !isArchived && d.status === "indexed";
          // 审视 I2：owner 自己或 admin 才显示下架/恢复按钮
          const canManage = d.owner_id === currentUserId || isAdmin;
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

                {/* 审视 I3：opacity-60 只作用信息区（已下架灰显），不淡操作按钮 */}
                <div className={"min-w-0 flex-1 " + (isArchived ? "opacity-60" : "")}>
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
                    {/* 状态标记（审视 I1）：候选版(索引中) / 已 finalize 旧版 / 已下架 */}
                    {isCandidate && <Badge variant="amber">候选版·索引中</Badge>}
                    {isStaleVersion && <Badge variant="neutral">旧版（已被顶替）</Badge>}
                    {isArchived && <Badge variant="seal">已下架</Badge>}
                  </div>
                </div>

                {/* 操作区（按文档状态分支）*/}
                <div className="flex flex-col items-end gap-1">
                  {isArchived && canManage ? (
                    /* 已下架：恢复（owner+admin）+ 彻底删除（仅 admin） */
                    <div className="flex gap-1.5">
                      <Button
                        variant="outline"
                        size="sm"
                        onClick={() =>
                          void runOp(d.doc_id, "restoring", api.restore, {
                            403: "仅文档 owner 或管理员可恢复",
                            409: "文档已是当前版",
                          })
                        }
                        disabled={os === "restoring"}
                      >
                        <ArchiveRestore className="h-3.5 w-3.5" />
                        {os === "restoring" ? "恢复中…" : "恢复"}
                      </Button>
                      {isAdmin && (
                        <Button
                          variant="seal"
                          size="sm"
                          onClick={() => {
                            if (
                              window.confirm(
                                "⚠ 彻底删除不可恢复！将永久删除文档及所有向量/文件。\n\n确定要彻底删除该文档吗？",
                              )
                            ) {
                              void runOp(d.doc_id, "hardDeleting", api.hardDelete, {
                                403: "需要管理员权限",
                              });
                            }
                          }}
                          disabled={os === "hardDeleting"}
                        >
                          <Trash2 className="h-3.5 w-3.5" />
                          {os === "hardDeleting" ? "删除中…" : "彻底删除"}
                        </Button>
                      )}
                    </div>
                  ) : d.status === "failed" ? (
                    /* failed：重试（can_upload gate 在后端） */
                    <Button
                      variant="outline"
                      size="sm"
                      onClick={() =>
                        void runOp(d.doc_id, "retrying", api.retry, {
                          403: "无上传权限",
                          409: "此候选版无法成为当前版（已有更高版本在位）",
                        })
                      }
                      disabled={os === "retrying"}
                    >
                      {os === "retrying" ? "重试中…" : "重试"}
                    </Button>
                  ) : d.is_current && !isCandidate && canManage ? (
                    /* 正常当前文档：下架（软删除，owner+admin） */
                    <Button
                      variant="ghost"
                      size="sm"
                      onClick={() => {
                        if (window.confirm("下架后该文档从检索消失（可恢复）。确定下架？")) {
                          void runOp(d.doc_id, "archiving", api.softDelete, {
                            403: "仅文档 owner 或管理员可下架",
                          });
                        }
                      }}
                      disabled={os === "archiving"}
                    >
                      <ArchiveRestore className="h-3.5 w-3.5" />
                      {os === "archiving" ? "下架中…" : "下架"}
                    </Button>
                  ) : null}
                  {/* 行内错误反馈 */}
                  {os && !os.endsWith("ing") && (
                    <span className="font-mono text-xs text-seal">{os}</span>
                  )}
                </div>
              </div>

              {/* 展开版本历史（按 doc_id 分键取 loading/versions）*/}
              {expanded && (
                <div className="mt-3 ml-8 border-l border-hairline pl-4">
                  {loadingMap[d.doc_id] ? (
                    <p className="font-mono text-xs text-ink-muted">加载版本历史…</p>
                  ) : (versionsMap[d.doc_id] ?? []).length === 0 ? (
                    <p className="font-mono text-xs text-ink-muted">无版本历史。</p>
                  ) : (
                    <ul className="space-y-1.5">
                      {(versionsMap[d.doc_id] ?? []).map((v) => {
                        const vst = statusLabel(v.status);
                        return (
                          <li key={v.doc_id} className="flex items-center gap-2">
                            <span className="font-mono text-xs text-ink-muted">
                              v{v.version}
                            </span>
                            <Badge variant={vst.variant}>{vst.label}</Badge>
                            {v.is_current ? (
                              <Badge variant="verify">当前版</Badge>
                            ) : v.archived_at ? (
                              <span className="font-mono text-xs text-seal">已下架</span>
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

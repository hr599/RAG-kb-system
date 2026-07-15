import { useState } from "react";
import { ChevronDown, ChevronRight, Filter } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { cn } from "@/lib/utils";
import type { RetrieveResponse, RetrievedChunkOut } from "@/lib/types";

/**
 * 检索台（frontend-design §3.7）—— "看内部"的演示视图。
 *
 * 调 /retrieve（不生成），顶部指标条把 ACL 越权隔离**量化可见**：
 *   候选 {n_candidates} · 越权剔除 {n_acl_filtered} · 命中 {hits.length}
 *
 * 戏点：研发用户查财务 → 指标条显示「候选 100 · 越权剔除 100 · 命中 0」，
 * 把"为什么看不到"变成可量化、可解释的安全证据。
 */
export function RetrievalInspector({
  state,
}: {
  state: {
    result: RetrieveResponse | null;
    query: string;
    loading: boolean;
    error: string | null;
  };
}) {
  const { result, query, loading, error } = state;

  if (loading) {
    return (
      <div className="mx-auto max-w-4xl space-y-3">
        <p className="font-mono text-sm text-ink-muted">检索中…「{query}」</p>
        <div className="h-1 w-32 animate-pulse rounded bg-surface-sunken" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="mx-auto max-w-4xl rounded-card border border-hairline bg-surface p-5">
        <p className="text-sm text-seal">{error}</p>
        <p className="mt-2 font-mono text-xs text-ink-muted">
          检索服务不可达时检查 uvicorn 是否在跑（run_server.py）。
        </p>
      </div>
    );
  }

  if (!result) {
    return (
      <div className="mx-auto max-w-4xl">
        <p className="text-sm text-ink-muted">
          检索台：只检索不生成。切到研发身份查财务，看「越权剔除」如何把候选清零。
        </p>
      </div>
    );
  }

  const nHits = result.hits.length;
  const aclScoped = result.truncated_by_acl;

  return (
    <div className="mx-auto max-w-4xl space-y-4">
      {/* 指标条 —— 把 ACL 隔离量化可见 */}
      <div
        className={cn(
          "flex flex-wrap items-center gap-4 rounded-card border p-4 font-mono text-sm",
          aclScoped
            ? "border-amber/40 bg-amber/10"
            : "border-hairline bg-surface",
        )}
      >
        <span className="text-ink-muted">查询</span>
        <span className="text-ink">「{query}」</span>
        <span className="ml-auto flex items-center gap-4">
          <Metric label="候选" value={result.n_candidates} />
          <Metric
            label="越权剔除"
            value={result.n_acl_filtered}
            tone={result.n_acl_filtered > 0 ? "amber" : "neutral"}
          />
          <Metric
            label="命中"
            value={nHits}
            tone={nHits === 0 ? "seal" : "verify"}
          />
        </span>
      </div>
      {aclScoped && (
        <p className="flex items-center gap-1.5 text-sm text-amber">
          <Filter className="h-4 w-4" />
          结果受权限收窄影响——库里有相关内容，但超出当前身份的部门权限范围。
        </p>
      )}
      {result.refused && !aclScoped && nHits === 0 && (
        <p className="text-sm text-ink-muted">
          无有效命中（rerank 最高分低于阈值，或无召回）。
        </p>
      )}

      {/* hits 表 */}
      {nHits > 0 ? (
        <div className="space-y-2">
          <p className="font-mono text-xs uppercase tracking-wide text-ink-muted">
            命中 {nHits} 条
          </p>
          {result.hits.map((hit, idx) => (
            <HitRow key={hit.chunk_id ?? `${hit.doc_id}-${idx}`} hit={hit} />
          ))}
        </div>
      ) : (
        !result.refused && (
          <p className="rounded-card border border-hairline bg-surface p-8 text-center font-mono text-sm text-ink-muted">
            0 命中
          </p>
        )
      )}
    </div>
  );
}

function Metric({
  label,
  value,
  tone = "neutral",
}: {
  label: string;
  value: number;
  tone?: "neutral" | "amber" | "seal" | "verify";
}) {
  const toneClass = {
    neutral: "text-ink",
    amber: "text-amber",
    seal: "text-seal",
    verify: "text-verify",
  }[tone];
  return (
    <span className="flex items-baseline gap-1">
      <span className="text-ink-muted">{label}</span>
      <span className={cn("text-base font-medium", toneClass)}>{value}</span>
    </span>
  );
}

function chunkTypeTone(chunkType: string | undefined): "focus" | "amber" | "verify" | "neutral" {
  if (chunkType === "table") return "focus";
  if (chunkType === "figure") return "amber";
  if (chunkType === "code") return "verify";
  return "neutral";
}

function HitRow({ hit }: { hit: RetrievedChunkOut }) {
  const [open, setOpen] = useState(false);
  const score = typeof hit.score === "number" ? hit.score : 0;
  const chunkType = hit.chunk_type || "text";
  const text = hit.text || "(无原文)";

  return (
    <div className="rounded-card border border-hairline bg-surface">
      <button
        onClick={() => setOpen((v) => !v)}
        className="flex w-full items-center gap-3 px-4 py-2.5 text-left hover:bg-surface-sunken"
        aria-expanded={open}
      >
        {open ? (
          <ChevronDown className="h-4 w-4 shrink-0 text-ink-muted" />
        ) : (
          <ChevronRight className="h-4 w-4 shrink-0 text-ink-muted" />
        )}
        <span className="w-12 shrink-0 font-mono text-xs text-verify">
          {score.toFixed(2)}
        </span>
        <Badge variant={chunkTypeTone(hit.chunk_type)} className="shrink-0">
          {chunkType}
        </Badge>
        <span className="truncate font-mono text-xs text-ink-muted">{hit.doc_id}</span>
        <span className="ml-auto truncate text-sm text-ink">{text.slice(0, 50)}</span>
      </button>
      {open && (
        <div className="space-y-2 border-t border-hairline px-4 py-3">
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 font-mono text-xs">
            <dt className="text-ink-muted">doc_id</dt>
            <dd className="break-all text-ink">{hit.doc_id}</dd>
            <dt className="text-ink-muted">chunk_id</dt>
            <dd className="break-all text-ink">{hit.chunk_id}</dd>
            <dt className="text-ink-muted">rerank</dt>
            <dd className="text-ink">{score.toFixed(4)}</dd>
          </dl>
          <p className="whitespace-pre-wrap pt-1 text-sm text-ink">{text}</p>
          {hit.parent_text && (
            <div className="pt-1">
              <p className="font-mono text-xs text-ink-muted">上下文（parent）</p>
              <p className="whitespace-pre-wrap text-sm text-ink-muted">{hit.parent_text}</p>
            </div>
          )}
        </div>
      )}
    </div>
  );
}

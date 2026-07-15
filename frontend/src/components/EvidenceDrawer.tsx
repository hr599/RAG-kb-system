import * as Dialog from "@radix-ui/react-dialog";
import { X } from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { clearanceLabel } from "@/lib/roles";
import type { ChunkRefOut, CitationOut } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 证据抽屉（frontend-design §3.6）—— 签名主场。点 [n] 滑入，展示该编号对应的 chunk。
 * 桌面用右侧 sheet（Radix Dialog）；role="complementary" 有标题（无障碍 §6）。
 *
 * 证据链高亮（§4 签名）：抽屉内原文与答案句 3-gram 重叠处高亮——复用后端 verify 的重叠观感，
 * "这就是它据以作答的字句"。
 */
export function EvidenceDrawer({
  refNum,
  chunk,
  citations,
  open,
  onOpenChange,
}: {
  refNum: number | null;
  chunk: ChunkRefOut | null;
  /** 引用句校验结果——高亮 gram 源取自引用了当前 refNum 且 passed 的句子。 */
  citations: CitationOut[];
  open: boolean;
  onOpenChange: (open: boolean) => void;
}) {
  return (
    <Dialog.Root open={open} onOpenChange={onOpenChange}>
      <Dialog.Portal>
        <Dialog.Overlay className="fixed inset-0 z-40 bg-ink/20" />
        <Dialog.Content
          className="fixed right-0 top-0 z-50 flex h-full w-[440px] max-w-[92vw] flex-col border-l border-hairline bg-surface shadow-drawer animate-drawer-in"
        >
          <div role="complementary" aria-label={`证据 ${refNum ?? ""}`}>
            <header className="flex items-center justify-between border-b border-hairline px-5 py-4">
              <Dialog.Title className="flex items-center gap-2 font-display text-lg text-ink">
                <span className="text-ink-muted">▣ 证据</span>
                <Badge variant="focus">[{refNum ?? "-"}]</Badge>
              </Dialog.Title>
              <Dialog.Close asChild>
                <button
                  className="rounded-md p-1 text-ink-muted hover:bg-surface-sunken"
                  aria-label="关闭证据抽屉"
                >
                  <X className="h-4 w-4" />
                </button>
              </Dialog.Close>
            </header>
            {/* Radix Dialog 要求 Description（否则控制台 warn + 某些版本 focus 管理异常）。
                视觉上隐藏，仅供无障碍读屏。 */}
            <Dialog.Description className="sr-only">
              引用 [{refNum ?? "-"}] 的证据卡片，含文档标识、密级、原文与上下文。
            </Dialog.Description>

            {chunk ? (
              <div className="flex-1 space-y-4 overflow-y-auto px-5 py-4">
                <ChunkMeta chunk={chunk} />
                <HighlightedText
                  text={chunk.text}
                  refNum={refNum}
                  citations={citations}
                  muted={false}
                />
                {chunk.parent_text && (
                  <div className="space-y-1">
                    <p className="font-mono text-xs text-ink-muted">上下文（parent）</p>
                    <HighlightedText
                      text={chunk.parent_text}
                      refNum={refNum}
                      citations={citations}
                      muted
                    />
                  </div>
                )}
              </div>
            ) : (
              <p className="px-5 py-8 text-sm text-ink-muted">该引用无对应证据。</p>
            )}
          </div>
        </Dialog.Content>
      </Dialog.Portal>
    </Dialog.Root>
  );
}

function ChunkMeta({ chunk }: { chunk: ChunkRefOut }) {
  // 防御：后端旧进程可能只发 chunk_id/doc_id，其余字段缺失——全部兜底
  const chunkType = chunk.chunk_type || "text";
  const typeTone =
    chunkType === "table"
      ? "focus"
      : chunkType === "figure"
        ? "amber"
        : chunkType === "code"
          ? "verify"
          : "neutral";
  const classification = chunk.classification ?? 0;
  const aclGroups = chunk.acl_groups ?? [];
  const score = typeof chunk.score === "number" ? chunk.score : 0;
  const docId = chunk.doc_id ?? "—";
  const chunkId = chunk.chunk_id ?? "—";
  const fieldsComplete = Boolean(chunk.text);
  return (
    <dl className="space-y-2 rounded-card bg-surface-sunken p-3 font-mono text-xs">
      <MetaRow label="doc_id" value={docId} />
      <MetaRow label="chunk_id" value={chunkId} />
      <div className="flex items-center gap-2">
        <dt className="text-ink-muted">类型</dt>
        <dd>
          <Badge variant={typeTone}>{chunkType}</Badge>
        </dd>
      </div>
      <div className="flex items-center gap-2">
        <dt className="text-ink-muted">密级</dt>
        <dd>
          <Badge variant={classification >= 2 ? "seal" : "amber"}>
            {clearanceLabel(classification)}
          </Badge>
        </dd>
        {aclGroups.length > 0 && (
          <dd className="text-ink-muted">{aclGroups.join(", ")}</dd>
        )}
      </div>
      <MetaRow label="rerank" value={score.toFixed(2)} />
      {!fieldsComplete && (
        <p className="pt-1 text-amber">
          ⚠ 证据字段不全（后端可能为旧进程，重启 uvicorn 即可补齐）。
        </p>
      )}
    </dl>
  );
}

function MetaRow({ label, value }: { label: string; value: string }) {
  return (
    <div className="flex items-baseline gap-2">
      <dt className="w-16 shrink-0 text-ink-muted">{label}</dt>
      <dd className="break-all text-ink">{value}</dd>
    </div>
  );
}

/**
 * 高亮 chunk 原文中"支撑了某条 passed 引用句"的字句（§4 证据链）。
 *
 * 对齐后端 verify 的语义（gen/verify.py）：校验是**逐引用句**做的——"这句 claim 是否被它
 * 引用的 chunk 支持"。故高亮 gram 源只取**引用了当前 refNum 且 passed=true** 的句子（剥除
 * [n] 编号 token，对齐后端 _CITATION_STRIP_RE），而不是整段答案。
 *
 * 加最小连续命中长度阈值（MIN_RUN ≥4 字符）：即便引用句含数字，零散 3 字符命中（如「7GW」）
 * 也不标亮，只有连续 ≥4 字符重叠才算"字句级"支撑——挡掉数字/单位/年份的假命中。
 */
const MIN_RUN = 4;

function HighlightedText({
  text,
  refNum,
  citations,
  muted,
}: {
  text: string | undefined;
  refNum: number | null;
  citations: CitationOut[];
  muted?: boolean;
}) {
  // 防御：后端旧进程或字段缺失时 text 可能是 undefined / 空——兜底占位，不崩溃
  if (!text) {
    return <p className={cn("italic text-sm text-ink-muted")}>(无原文)</p>;
  }
  const grams = buildCitationGrams(citations, refNum);
  if (grams.size === 0) {
    return <p className={cn("whitespace-pre-wrap text-sm", muted ? "text-ink-muted" : "text-ink")}>{text}</p>;
  }
  return (
    <p
      className={cn(
        "whitespace-pre-wrap leading-relaxed",
        muted ? "text-sm text-ink-muted" : "text-base text-ink",
      )}
    >
      {highlightSegments(text, 3, MIN_RUN, grams, muted)}
    </p>
  );
}

/**
 * 从 citations 提取 gram 源：引用了 refNum 且 passed 的句子，剥除 [n] 编号 token。
 * 对齐后端 verify 的 _CITATION_STRIP_RE（编号 token 污染 n-gram）。
 */
const CITATION_TOKEN_RE = /\[\d+(?:[,\s\-，]+\d+)*\]/g;

function buildCitationGrams(citations: CitationOut[], refNum: number | null): Set<string> {
  if (refNum == null) return new Set();
  const grams = new Set<string>();
  for (const c of citations) {
    if (!c.passed || !c.refs.includes(refNum)) continue;
    // 剥除编号 token（[1] / [1,2] 等），与后端 _CITATION_STRIP_RE 一致
    const cleaned = c.sentence.replace(CITATION_TOKEN_RE, "").replace(/[\s，。、；：？！,.;:!?'""'（）()【】\[\]]/g, "");
    for (let i = 0; i + 3 <= cleaned.length; i++) {
      grams.add(cleaned.slice(i, i + 3));
    }
  }
  return grams;
}

/**
 * 标亮 text 中与 gram 集合重叠的连续段，但只保留连续命中长度 ≥ minRun 的段。
 * minRun 过滤掉零散 3 字符命中（数字/单位如「7GW」），只标"字句级"支撑。
 */
function highlightSegments(
  text: string,
  n: number,
  minRun: number,
  grams: Set<string>,
  muted: boolean | undefined,
): React.ReactNode[] {
  // 第一步：滑窗标记每个字符是否属于命中 3-gram
  const hitChar = new Array(text.length).fill(false);
  for (let i = 0; i + n <= text.length; i++) {
    if (grams.has(text.slice(i, i + n))) {
      for (let k = i; k < i + n; k++) hitChar[k] = true;
    }
  }
  // 第二步：把连续命中段切成 runs，丢弃长度 < minRun 的（挡数字/单位假命中）
  const runs: Array<[number, number]> = []; // [start, end) 半开
  let runStart = -1;
  for (let i = 0; i <= text.length; i++) {
    if (i < text.length && hitChar[i]) {
      if (runStart < 0) runStart = i;
    } else if (runStart >= 0) {
      if (i - runStart >= minRun) runs.push([runStart, i]);
      runStart = -1;
    }
  }
  // 第三步：按 runs 切分文本渲染
  const out: React.ReactNode[] = [];
  let cursor = 0;
  runs.forEach(([s, e], idx) => {
    if (s > cursor) out.push(<span key={`t${idx}`}>{text.slice(cursor, s)}</span>);
    out.push(
      <mark key={`h${idx}`} className={muted ? "bg-verify/15 text-ink" : "bg-verify/25 text-ink rounded-sm"}>
        {text.slice(s, e)}
      </mark>,
    );
    cursor = e;
  });
  if (cursor < text.length) out.push(<span key="tail">{text.slice(cursor)}</span>);
  return out;
}

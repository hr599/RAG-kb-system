import { Fragment, type ReactNode } from "react";
import { Badge } from "@/components/ui/badge";
import { CitationBadge } from "@/components/CitationBadge";
import { Feedback } from "@/components/Feedback";
import { expandRefs } from "@/lib/refs";
import type { CitationOut, ChunkRefOut } from "@/lib/types";

/**
 * 卷宗回答（frontend-design §3.3）—— 不是气泡，是一页批注文档。
 *
 * - 正文里的 [n] 替换为可点 Mono 徽章（CitationBadge）。
 * - 降级句（verify 把无法确认的句改成固定短语「根据检索结果无法确认[n]」）染 amber 底。
 * - 底部引用条：列出现的 [n]，每个带 ✓有据；右侧「降级 N 句」。
 *
 * 证据链高亮（§4）：点 [n] 时答案里引用同一编号的徽章组进 active 态（focus 边框）。
 */
export function DossierAnswer({
  answer,
  citations,
  chunks,
  n_degraded,
  activeRef,
  onRefClick,
  requestId,
  userId,
}: {
  answer: string;
  citations: CitationOut[];
  chunks: ChunkRefOut[];
  n_degraded: number;
  activeRef: number | null;
  onRefClick: (n: number) => void;
  /** M9：本轮 request_id + 当前身份，供答案下方反馈条回链快照。 */
  requestId?: string | undefined;
  userId?: string | undefined;
}) {
  return (
    <article className="rounded-card border border-hairline bg-surface p-5 shadow-card">
      <div className="prose-answers max-w-none text-base leading-relaxed text-ink">
        {renderAnswerWithCitations(answer, activeRef, onRefClick)}
      </div>

      {(citations.length > 0 || n_degraded > 0) && (
        <footer className="mt-4 flex flex-wrap items-center gap-2 border-t border-hairline pt-3">
          <span className="font-mono text-xs text-ink-muted">引用</span>
          {citations
            .flatMap((c) => c.refs)
            .filter((v, i, a) => a.indexOf(v) === i)
            .sort((a, b) => a - b)
            .map((n) => (
              <Badge key={n} variant="verify">
                [{n}] ✓有据
              </Badge>
            ))}
          {n_degraded > 0 && (
            <span className="ml-auto font-mono text-xs text-amber">降级 {n_degraded} 句</span>
          )}
        </footer>
      )}
      <span className="sr-only">
        共 {chunks.length} 条可溯源证据，{n_degraded} 句降级。
      </span>
      {userId && <Feedback requestId={requestId} userId={userId} citations={citations} />}
    </article>
  );
}

/**
 * 把 answer 按引用徽章 [n] 切分，并标出降级句（固定短语「根据检索结果无法确认[n]」）。
 * 降级短语染 amber 底 + 〔⚠ 无法确认〕（§3.3）。
 */
function renderAnswerWithCitations(
  text: string,
  activeRef: number | null,
  onRefClick: (n: number) => void,
): ReactNode {
  // 先按降级短语切段（含其引用编号），再对每段做 [n] 徽章替换
  // 降级短语形如：根据检索结果无法确认[1,2] / 根据...无法确认[3]
  const degradedRe = /根据检索结果无法确认\[(\d+(?:[,\s\-，]+\d+)*)\]/g;
  const nodes: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let key = 0;

  while ((m = degradedRe.exec(text)) !== null) {
    // 短语前的正常段
    if (m.index > last) {
      nodes.push(
        <Fragment key={key++}>
          {renderCitations(text.slice(last, m.index), activeRef, onRefClick)}
        </Fragment>,
      );
    }
    // 降级段：amber 底 + 警示印
    const refNums = expandRefs(m[1]);
    nodes.push(
      <span key={key++} className="degraded-sentence">
        根据检索结果无法确认
        {refNums.map((n) => (
          <CitationBadge key={n} n={n} active={activeRef === n} onClick={onRefClick} />
        ))}
        <span className="ml-1 font-mono text-xs text-amber">〔⚠ 无法确认〕</span>
      </span>,
    );
    last = m.index + m[0].length;
  }
  // 尾部剩余
  if (last < text.length) {
    nodes.push(
      <Fragment key={key++}>{renderCitations(text.slice(last), activeRef, onRefClick)}</Fragment>,
    );
  }
  return nodes;
}

/** 在普通文本里把 [n] / [n,m] / [n-m] 替成 CitationBadge。 */
function renderCitations(
  text: string,
  activeRef: number | null,
  onRefClick: (n: number) => void,
): ReactNode {
  const refRe = /\[(\d+(?:[,\s\-，]+\d+)*)\]/g;
  const parts: ReactNode[] = [];
  let last = 0;
  let m: RegExpExecArray | null;
  let key = 0;
  while ((m = refRe.exec(text)) !== null) {
    if (m.index > last) parts.push(<Fragment key={key++}>{text.slice(last, m.index)}</Fragment>);
    const nums = expandRefs(m[1]);
    parts.push(
      <Fragment key={key++}>
        {nums.map((n, i) => (
          <CitationBadge key={`${n}-${i}`} n={n} active={activeRef === n} onClick={onRefClick} />
        ))}
      </Fragment>,
    );
    last = m.index + m[0].length;
  }
  if (last < text.length) parts.push(<Fragment key={key++}>{text.slice(last)}</Fragment>);
  return parts;
}

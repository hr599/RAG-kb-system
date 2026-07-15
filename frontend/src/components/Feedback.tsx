import { useState } from "react";
import { postFeedback } from "@/lib/api";
import type { CitationOut } from "@/lib/types";

/**
 * 答案反馈条（M9 §10.2 反馈闭环）—— 👍/👎 + 差评根因 + 引用纠错。
 *
 * 差评带 bad_reason / wrong_ref_n，经 request_id 回链后端 audit_log 全链路快照，
 * 是月度评审定位根因、补 golden 的输入（见 eval/_feedback_cycle.py）。
 * 无 requestId（旧进程/降级路径不回 request_id）时不渲染。
 */
const BAD_REASONS: { key: string; label: string }[] = [
  { key: "missing_info", label: "答非所问/缺内容" },
  { key: "hallucination", label: "疑似编造" },
  { key: "off_topic", label: "跑题" },
  { key: "other", label: "其它" },
];

export function Feedback({
  requestId,
  userId,
  citations,
}: {
  requestId: string | undefined;
  userId: string;
  citations: CitationOut[];
}) {
  const [sent, setSent] = useState<null | "up" | "down">(null);
  const [showBad, setShowBad] = useState(false);
  const [busy, setBusy] = useState(false);

  // 出现过的引用编号（供"标错哪个 [n]"下拉）
  const refs = [...new Set(citations.flatMap((c) => c.refs))].sort((a, b) => a - b);

  if (!requestId) return null;

  async function send(rating: 1 | -1, bad_reason?: string, wrong_ref_n?: number) {
    if (!requestId || busy) return;
    setBusy(true);
    try {
      await postFeedback({
        request_id: requestId,
        user_id: userId,
        rating,
        ...(bad_reason ? { bad_reason } : {}),
        ...(wrong_ref_n ? { wrong_ref_n } : {}),
      });
      setSent(rating > 0 ? "up" : "down");
      setShowBad(false);
    } catch {
      // 反馈失败不打断阅读；控制台可见（ApiError）
    } finally {
      setBusy(false);
    }
  }

  if (sent) {
    return (
      <p className="mt-3 border-t border-hairline pt-3 font-mono text-xs text-ink-muted">
        {sent === "down" ? "已收到反馈，将进入月度评审改进。" : "已收到反馈，谢谢。"}
      </p>
    );
  }

  return (
    <div className="mt-3 flex flex-wrap items-center gap-2 border-t border-hairline pt-3">
      <span className="font-mono text-xs text-ink-muted">这条回答有帮助吗？</span>
      <button
        type="button"
        onClick={() => void send(1)}
        disabled={busy}
        aria-label="有帮助"
        className="rounded-md border border-hairline px-2 py-0.5 text-sm hover:bg-surface-sunken disabled:opacity-50"
      >
        👍
      </button>
      <button
        type="button"
        onClick={() => setShowBad((v) => !v)}
        disabled={busy}
        aria-label="没帮助"
        aria-expanded={showBad}
        className="rounded-md border border-hairline px-2 py-0.5 text-sm hover:bg-surface-sunken disabled:opacity-50"
      >
        👎
      </button>
      {showBad && (
        <span className="flex flex-wrap items-center gap-1">
          {BAD_REASONS.map((r) => (
            <button
              key={r.key}
              type="button"
              onClick={() => void send(-1, r.key)}
              disabled={busy}
              className="rounded-md border border-amber/40 bg-amber/5 px-2 py-0.5 font-mono text-xs text-amber hover:bg-amber/10 disabled:opacity-50"
            >
              {r.label}
            </button>
          ))}
          {refs.length > 0 && (
            <select
              defaultValue=""
              disabled={busy}
              aria-label="标错哪个引用编号"
              onChange={(e) => {
                if (e.target.value) void send(-1, "wrong_citation", Number(e.target.value));
              }}
              className="rounded-md border border-hairline px-1 py-0.5 font-mono text-xs text-ink"
            >
              <option value="" disabled>
                标错哪个 [n]
              </option>
              {refs.map((n) => (
                <option key={n} value={n}>
                  [{n}] 引用错
                </option>
              ))}
            </select>
          )}
        </span>
      )}
    </div>
  );
}

import { cn } from "@/lib/utils";

/**
 * [n] 引用徽章（frontend-design §3.3）。Mono 字体，可 Tab 聚焦（无障碍 §6）。
 * 点击 → 打开证据抽屉 + 触发证据链高亮（§4 签名）。
 * active 态：答案里引用同一 [n] 的徽章组染 focus 左边框（证据链锚点）。
 */
export function CitationBadge({
  n,
  active,
  onClick,
}: {
  n: number;
  active: boolean;
  onClick: (n: number) => void;
}) {
  return (
    <button
      type="button"
      onClick={() => onClick(n)}
      className={cn(
        "mx-0.5 inline-flex items-center rounded-md border border-focus/40 bg-focus/5 px-1 font-mono text-xs text-focus align-baseline",
        "transition-colors hover:bg-focus/15",
        active && "border-focus bg-focus/20 ring-1 ring-focus",
      )}
      aria-label={`查看证据 [${n}]`}
      aria-pressed={active}
    >
      [{n}]
    </button>
  );
}

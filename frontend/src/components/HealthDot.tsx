import * as HoverCard from "@radix-ui/react-hover-card";
import { useEffect, useState } from "react";
import { getHealth } from "@/lib/api";
import type { HealthStatus } from "@/lib/types";
import { cn } from "@/lib/utils";

/**
 * 健康徽标（frontend-design §3.2）。
 * GET /health → 绿点脉冲；悬浮卡显示 app/version/uptime_s（Mono）。断连转灰红。
 */
export function HealthDot() {
  const [health, setHealth] = useState<HealthStatus | null>(null);
  const [ok, setOk] = useState<boolean | null>(null); // null=未探活

  useEffect(() => {
    let cancelled = false;
    const poll = () => {
      getHealth()
        .then((h) => {
          if (cancelled) return;
          setHealth(h);
          setOk(true);
        })
        .catch(() => {
          if (cancelled) return;
          setOk(false);
        });
    };
    poll();
    const t = setInterval(poll, 15000);
    return () => {
      cancelled = true;
      clearInterval(t);
    };
  }, []);

  const color = ok ? "bg-verify" : ok === false ? "bg-seal" : "bg-ink-muted";

  return (
    <HoverCard.Root>
      <HoverCard.Trigger asChild>
        <button
          className="flex items-center gap-1.5 rounded-md px-2 py-1 hover:bg-surface-sunken"
          aria-label={ok ? "服务正常" : ok === false ? "服务不可达" : "探活中"}
        >
          <span className={cn("h-2 w-2 rounded-full", color, ok && "animate-pulse")} />
          <span className="font-mono text-xs text-ink-muted">
            {ok ? "在线" : ok === false ? "离线" : "…"}
          </span>
        </button>
      </HoverCard.Trigger>
      <HoverCard.Portal>
        <HoverCard.Content
          sideOffset={6}
          className="z-50 w-64 rounded-card border border-hairline bg-surface p-3 shadow-card"
        >
          {ok && health ? (
            <dl className="space-y-1 font-mono text-xs">
              <div className="flex justify-between">
                <dt className="text-ink-muted">app</dt>
                <dd className="text-ink">{health.app}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">version</dt>
                <dd className="text-ink">{health.version}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">env</dt>
                <dd className="text-ink">{health.env}</dd>
              </div>
              <div className="flex justify-between">
                <dt className="text-ink-muted">uptime</dt>
                <dd className="text-ink">{Math.round(health.uptime_s)}s</dd>
              </div>
            </dl>
          ) : ok === false ? (
            <p className="text-xs text-seal">
              检索服务不可达。请先起服务：
              <code className="ml-1 font-mono text-ink">uvicorn retrieval.main:app --port 8000</code>
            </p>
          ) : (
            <p className="text-xs text-ink-muted">探活中…</p>
          )}
        </HoverCard.Content>
      </HoverCard.Portal>
    </HoverCard.Root>
  );
}

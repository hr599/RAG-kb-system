import { Archive } from "lucide-react";
import { useCallback, useState } from "react";
import { ChatComposer } from "@/components/ChatComposer";
import { DossierAnswer } from "@/components/DossierAnswer";
import { EvidenceDrawer } from "@/components/EvidenceDrawer";
import { HealthDot } from "@/components/HealthDot";
import { RetrievalInspector } from "@/components/RetrievalInspector";
import { RoleSwitcher } from "@/components/RoleSwitcher";
import { VerdictStamp } from "@/components/VerdictStamp";
import { useChat } from "@/hooks/useChat";
import { useRetrieve } from "@/hooks/useRetrieve";
import { useUser } from "@/hooks/useUser";

// hero 规模数（本轮硬编码，下一轮动态化接 /health 或统计端点）
const TOTAL_CHUNKS = 260_972;
const CORPORA: { name: string; count: string }[] = [
  { name: "cninfo 巨潮", count: "136" },
  { name: "arxiv", count: "60" },
  { name: "github", count: "60" },
  { name: "office", count: "24" },
];
const SUGGESTIONS = ["晶科能源2024组件出货", "BERT", "切到研发查财务（看隔离）"];

type Mode = "chat" | "retrieve";

export function Workbench() {
  const { role, switchRole } = useUser();
  const { state, activeRef, ask, selectRef, isStreaming } = useChat();
  const retrieve = useRetrieve();
  const [mode, setMode] = useState<Mode>("chat");

  // activeRef 带 turnId，按所属轮取 chunks/answer（避免多轮错位——审视 important#1）
  const activeTurn =
    activeRef != null ? state.turns.find((t) => t.id === activeRef.turnId) ?? null : null;
  const activeChunk =
    activeRef != null && activeTurn ? activeTurn.chunks[activeRef.n - 1] ?? null : null;
  const drawerOpen = activeRef != null;

  const retry = useCallback(() => {
    if (activeTurn) void ask(activeTurn.query, role.user_id);
  }, [activeTurn, ask, role.user_id]);

  const onSend = useCallback(
    (q: string) => {
      if (mode === "chat") void ask(q, role.user_id);
      else void retrieve.run(q, role.user_id);
    },
    [mode, ask, retrieve, role.user_id],
  );

  const busy = isStreaming || retrieve.isRunning;

  return (
    <div className="flex h-full flex-col">
      <TopBar role={role} onRoleChange={switchRole} />
      <div className="grid flex-1 grid-cols-[200px_1fr] overflow-hidden">
        {/* 左窄栏：模式切换 + 历史 */}
        <aside className="border-r border-hairline bg-surface px-3 py-4">
          <ModeSwitcher mode={mode} onChange={setMode} />
          <div className="my-3 border-t border-hairline" />
          <p className="mb-2 font-mono text-xs uppercase tracking-wide text-ink-muted">
            {mode === "chat" ? "历史" : "检索台"}
          </p>
          {mode === "chat" ? (
            state.turns.length === 0 ? (
              <p className="text-xs text-ink-muted">还没有对话。试试上面的示例。</p>
            ) : (
              <ul className="space-y-1">
                {state.turns.map((t) => (
                  <li
                    key={t.id}
                    className="truncate rounded-md px-2 py-1 text-sm text-ink hover:bg-surface-sunken"
                  >
                    {t.query}
                  </li>
                ))}
              </ul>
            )
          ) : (
            <p className="text-xs text-ink-muted">
              只检索不生成。切研发身份查财务，看「越权剔除」清零候选。
            </p>
          )}
        </aside>

        {/* 中栏：按模式分支 */}
        <main className="flex flex-col overflow-hidden">
          <div className="flex-1 overflow-y-auto px-6 py-6">
            {mode === "chat" ? (
              state.turns.length === 0 ? (
                <Hero onPick={(q) => void ask(q, role.user_id)} onSwitchInspect={() => setMode("retrieve")} />
              ) : (
                <div className="mx-auto max-w-3xl space-y-6">
                  {state.turns.map((t) => (
                    <div key={t.id} className="space-y-3">
                      <QueryLine query={t.query} />
                      <TurnBody
                        turn={t}
                        activeN={activeRef && activeRef.turnId === t.id ? activeRef.n : null}
                        onRefClick={(n) => selectRef(t.id, n)}
                        onRetry={retry}
                        userId={role.user_id}
                      />
                    </div>
                  ))}
                </div>
              )
            ) : (
              <RetrievalInspector state={retrieve.state} />
            )}
          </div>
          <div className="border-t border-hairline bg-surface px-6 py-3">
            <div className="mx-auto max-w-3xl">
              <ChatComposer
                onSend={onSend}
                disabled={busy}
                placeholder={mode === "chat" ? "向卷宗提问……" : "检索（不生成）……"}
              />
              {busy && (
                <p className="mt-1 font-mono text-xs text-ink-muted">
                  {mode === "chat" ? "检索 · 生成中…" : "检索中…"}
                </p>
              )}
            </div>
          </div>
        </main>
      </div>

      {/* 右证据抽屉（点 [n] 滑出，仅 chat 模式有意义） */}
      {mode === "chat" && (
        <EvidenceDrawer
          refNum={activeRef?.n ?? null}
          chunk={activeChunk}
          citations={activeTurn?.citations ?? []}
          open={drawerOpen}
          onOpenChange={(o) => {
            if (!o && activeRef) selectRef(activeRef.turnId, null);
          }}
        />
      )}
    </div>
  );
}

/** 模式切换器（frontend-design §2.2 左栏）：问答 / 检索台。 */
function ModeSwitcher({ mode, onChange }: { mode: Mode; onChange: (m: Mode) => void }) {
  const options: { key: Mode; label: string; hint: string }[] = [
    { key: "chat", label: "问答", hint: "检索 → 生成 → 编号引用溯源" },
    { key: "retrieve", label: "检索台", hint: "只检索，看越权剔除指标" },
  ];
  return (
    <div role="radiogroup" aria-label="模式" className="space-y-1">
      {options.map((opt) => {
        const active = mode === opt.key;
        return (
          <button
            key={opt.key}
            role="radio"
            aria-checked={active}
            onClick={() => onChange(opt.key)}
            className={
              "flex w-full items-center gap-2 rounded-md px-2 py-1.5 text-left text-sm " +
              (active ? "bg-surface-sunken text-ink" : "text-ink-muted hover:bg-surface-sunken")
            }
          >
            <span className={"h-2 w-2 rounded-full " + (active ? "bg-focus" : "bg-hairline")} />
            <span className="flex flex-col leading-tight">
              <span>{opt.label}</span>
              <span className="font-mono text-xs text-ink-muted">{opt.hint}</span>
            </span>
          </button>
        );
      })}
    </div>
  );
}

function TopBar({
  role,
  onRoleChange,
}: {
  role: ReturnType<typeof useUser>["role"];
  onRoleChange: ReturnType<typeof useUser>["switchRole"];
}) {
  return (
    <header className="flex items-center justify-between border-b border-hairline bg-surface px-6 py-3">
      <div className="flex items-center gap-2">
        <Archive className="h-5 w-5 text-ink" />
        <div className="leading-tight">
          <p className="font-display text-lg text-ink">知识卷宗 · KB</p>
          <p className="text-xs text-ink-muted">企业文档可信问答工作台</p>
        </div>
      </div>
      <div className="flex items-center gap-3">
        <span className="font-mono text-xs text-ink-muted">
          {TOTAL_CHUNKS.toLocaleString()} 索引单元
        </span>
        <HealthDot />
        <RoleSwitcher role={role} onChange={onRoleChange} />
      </div>
    </header>
  );
}

function QueryLine({ query }: { query: string }) {
  return (
    <p className="text-sm text-ink-muted">
      <span className="font-medium text-ink">你 ▸</span> {query}
    </p>
  );
}

function TurnBody({
  turn,
  activeN,
  onRefClick,
  onRetry,
  userId,
}: {
  turn: ReturnType<typeof useChat>["state"]["turns"][number];
  activeN: number | null;
  onRefClick: (n: number) => void;
  onRetry: () => void;
  userId: string;
}) {
  if (turn.status === "streaming") {
    return (
      <article className="rounded-card border border-hairline bg-surface p-5 shadow-card">
        <p className="whitespace-pre-wrap text-base leading-relaxed text-ink">
          {turn.answer}
          <span className="ml-0.5 inline-block w-2 animate-blink text-ink-muted">▍</span>
        </p>
        <p className="mt-2 font-mono text-xs text-ink-muted">生成中…</p>
      </article>
    );
  }
  if (turn.status === "answered") {
    return (
      <DossierAnswer
        answer={turn.answer}
        citations={turn.citations}
        chunks={turn.chunks}
        n_degraded={turn.n_degraded}
        activeRef={activeN}
        onRefClick={onRefClick}
        requestId={turn.requestId}
        userId={userId}
      />
    );
  }
  // denied / error。output_blocked 时 answer 已清空（useChat），只留 VerdictStamp。
  return (
    <article className="rounded-card border border-hairline bg-surface p-5 shadow-card">
      {turn.answer && (
        <p className="mb-2 whitespace-pre-wrap text-sm text-ink-muted">{turn.answer}</p>
      )}
      <VerdictStamp
        reason={turn.denied_reason ?? "refused"}
        {...(turn.truncated_by_acl ? { truncatedByAcl: true } : {})}
        onRetry={onRetry}
      />
    </article>
  );
}

/** 首屏 hero —— 档案室索引卡（frontend-design §2.1）。邀请提问，非空白。 */
function Hero({
  onPick,
  onSwitchInspect,
}: {
  onPick: (q: string) => void;
  onSwitchInspect: () => void;
}) {
  return (
    <div className="mx-auto max-w-3xl pt-8">
      <h1 className="font-display text-3xl text-ink">企业文档可信问答工作台</h1>
      <p className="mt-2 text-ink-muted">四类语料 · 双索引 · 三层权限 · 全程审计</p>

      <div className="mt-6 grid grid-cols-4 gap-3">
        {CORPORA.map((c) => (
          <div key={c.name} className="rounded-card border border-hairline bg-surface p-3">
            <p className="font-mono text-xs text-ink-muted">{c.name}</p>
            <p className="font-mono text-lg text-ink">{c.count}</p>
          </div>
        ))}
      </div>

      <div className="mt-8 flex flex-wrap items-center gap-2">
        <span className="font-mono text-xs text-ink-muted">试试：</span>
        {SUGGESTIONS.map((s) => (
          <button
            key={s}
            onClick={() => onPick(s)}
            className="rounded-md border border-hairline bg-surface px-3 py-1 text-sm text-ink hover:bg-surface-sunken"
          >
            {s}
          </button>
        ))}
      </div>

      <button
        onClick={onSwitchInspect}
        className="mt-4 rounded-md border border-amber/40 bg-amber/5 px-3 py-1.5 text-sm text-amber hover:bg-amber/10"
      >
        切到检索台 → 用研发身份查财务，看「越权剔除」如何清零候选
      </button>
    </div>
  );
}

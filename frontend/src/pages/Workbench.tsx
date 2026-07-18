import { Archive } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { AdminPanel } from "@/components/AdminPanel";
import { ChatComposer } from "@/components/ChatComposer";
import { DocumentList } from "@/components/DocumentList";
import { DossierAnswer } from "@/components/DossierAnswer";
import { EvidenceDrawer } from "@/components/EvidenceDrawer";
import { HealthDot } from "@/components/HealthDot";
import { RetrievalInspector } from "@/components/RetrievalInspector";
import { UploadPanel } from "@/components/UploadPanel";
import { UserMenu } from "@/components/RoleSwitcher";
import { VerdictStamp } from "@/components/VerdictStamp";
import { useAuth } from "@/hooks/useAuth";
import { useChat } from "@/hooks/useChat";
import { clearHistory, loadHistory, saveHistory } from "@/hooks/useChatHistory";
import { useDocuments } from "@/hooks/useDocuments";
import { useRetrieve } from "@/hooks/useRetrieve";

// hero 规模数（本轮硬编码示意值；/health 尚未返回 chunk 数（main.py:108 TODO M3/M4），
// 动态化需后端补统计端点。此处标注"示意"避免被误读为实时统计。）
const TOTAL_CHUNKS = 260_972;
const CORPORA: { name: string; count: string }[] = [
  { name: "cninfo 巨潮", count: "136" },
  { name: "arxiv", count: "60" },
  { name: "github", count: "60" },
  { name: "office", count: "24" },
];
const SUGGESTIONS = ["晶科能源2024组件出货", "BERT", "切到研发查财务（看隔离）"];

type Mode = "chat" | "retrieve" | "documents" | "admin";

export function Workbench() {
  const { user } = useAuth();
  const userId = user?.user_id ?? "";

  return (
    <div className="flex h-full flex-col overflow-hidden">
      <TopBar />
      {/* key={userId}：切账号时整体重挂，useChat/useRetrieve 重置 + 重载该用户持久化历史（§7）。
          避免用 effect 重置 state（易竞态）；React unmount 天然清干净 activeRef/abort。 */}
      <WorkbenchBody
        key={userId}
        userId={userId}
        isAdmin={user?.is_admin ?? false}
        canUpload={user?.can_upload ?? false}
        userGroups={user?.groups ?? []}
      />
    </div>
  );
}

/** 切账号会整体重挂的内部体：承载 chat/retrieve/documents hooks + 三栏布局 + 证据抽屉。 */
function WorkbenchBody({
  userId,
  isAdmin,
  canUpload,
  userGroups,
}: {
  userId: string;
  isAdmin: boolean;
  canUpload: boolean;
  userGroups: string[];
}) {
  // 惰性初始化历史：只在挂载时读一次 localStorage，避免流式逐 token 重渲时反复 getItem+JSON.parse（审视 important#2）。
  const [persisted] = useState(() => (userId ? loadHistory(userId) : []));
  const { state, activeRef, ask, selectRef, reset, isStreaming } = useChat({
    initialTurns: persisted,
    onPersist: (turns) => saveHistory(userId, turns),
  });
  const retrieve = useRetrieve();
  const [mode, setMode] = useState<Mode>("chat");
  // 审视前端 review I1：useDocuments 按需激活（仅文档模式），避免 chat/retrieve/admin
  // 模式下也调 listDocuments + 轮询。
  const documents = useDocuments(mode === "documents");
  const [highlightId, setHighlightId] = useState<string | null>(null);

  // 智能跟滚：发起新问答滚到底 + 流式边出边滚；用户主动上滚（看历史/引用）时暂停拉回，滚回底部后恢复。
  const scrollRef = useRef<HTMLDivElement>(null);
  const stickToBottomRef = useRef(true);
  const scrollToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, []);
  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    // 距底部 > 80px 视为用户主动上滚 → 暂停；贴近底部（<80px）→ 恢复跟滚
    stickToBottomRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 80;
  }, []);
  // 新问答（turns 长度变）/ 首屏载入历史：强制滚到底，看到新问题
  const turnsLen = state.turns.length;
  useEffect(() => {
    scrollToBottom();
  }, [turnsLen, scrollToBottom]);
  // 流式生成（最后一轮 answer 增长）：stick 模式下持续滚到底（边出边滚）
  const lastAnswer = state.turns[state.turns.length - 1]?.answer ?? "";
  useEffect(() => {
    if (stickToBottomRef.current) scrollToBottom();
  }, [lastAnswer, scrollToBottom]);

  // activeRef 带 turnId，按所属轮取 chunks/answer（避免多轮错位——审视 important#1）
  const activeTurn =
    activeRef != null ? state.turns.find((t) => t.id === activeRef.turnId) ?? null : null;
  const activeChunk =
    activeRef != null && activeTurn ? activeTurn.chunks[activeRef.n - 1] ?? null : null;
  const drawerOpen = activeRef != null;

  const retry = useCallback(() => {
    if (activeTurn) void ask(activeTurn.query, userId);
  }, [activeTurn, ask, userId]);

  const onSend = useCallback(
    (q: string) => {
      if (mode === "chat") void ask(q, userId);
      else void retrieve.run(q, userId);
    },
    [mode, ask, retrieve, userId],
  );

  // 点历史项：滚动到该 turn + 短暂高亮（§6 可回看，demo 档 KISS，不恢复/编辑）
  const jumpToTurn = useCallback((id: string) => {
    const el = document.getElementById(`turn-${id}`);
    if (el) el.scrollIntoView({ behavior: "smooth", block: "start" });
    setHighlightId(id);
    window.setTimeout(() => setHighlightId((cur) => (cur === id ? null : cur)), 1600);
  }, []);

  const clearAll = useCallback(() => {
    if (state.turns.some((t) => t.status === "streaming")) return; // 流式中禁清空
    if (!window.confirm("确定清空本机对话历史？此操作不可撤销。")) return;
    clearHistory(userId);
    reset(); // 清内存 turns（localStorage 已清，不会再被持久化回写）
  }, [state.turns, userId, reset]);

  const busy = isStreaming || retrieve.isRunning;

  return (
    <>
      <div className="grid min-h-0 flex-1 grid-cols-[200px_1fr] overflow-hidden">
        {/* 左窄栏：模式切换 + 历史 */}
        <aside className="min-h-0 overflow-y-auto border-r border-hairline bg-surface px-3 py-4">
          <ModeSwitcher mode={mode} onChange={setMode} isAdmin={isAdmin} canUpload={canUpload} />
          <div className="my-3 border-t border-hairline" />
          <div className="mb-2 flex items-center justify-between">
            <p className="font-mono text-xs uppercase tracking-wide text-ink-muted">
              {mode === "chat"
                ? "历史"
                : mode === "retrieve"
                  ? "检索台"
                  : mode === "documents"
                    ? "文档"
                    : "管理台"}
            </p>
            {mode === "chat" && state.turns.length > 0 && (
              <button
                onClick={clearAll}
                disabled={busy}
                className="font-mono text-xs text-ink-muted underline-offset-2 hover:text-seal hover:underline disabled:opacity-40"
              >
                清空
              </button>
            )}
          </div>
          {mode === "chat" ? (
            state.turns.length === 0 ? (
              <p className="text-xs text-ink-muted">还没有对话。试试上面的示例。</p>
            ) : (
              <ul className="space-y-1">
                {state.turns.map((t) => (
                  <li key={t.id}>
                    <button
                      onClick={() => jumpToTurn(t.id)}
                      className="block w-full truncate rounded-md px-2 py-1 text-left text-sm text-ink hover:bg-surface-sunken"
                      title={t.query}
                    >
                      {t.query}
                    </button>
                  </li>
                ))}
              </ul>
            )
          ) : (
            <p className="text-xs text-ink-muted">
              {mode === "retrieve"
                ? "只检索不生成。切研发身份查财务，看「越权剔除」清零候选。"
                : mode === "documents"
                  ? "上传公开/合成 PDF。默认仅本组可检索（红线3）。入库后走同一 /chat 检索链路。"
                  : "用户/组管理（仅管理员）。"}
            </p>
          )}
        </aside>

        {/* 中栏：按模式分支 */}
        <main className="flex flex-col overflow-hidden">
          <div ref={scrollRef} onScroll={onScroll} className="flex-1 overflow-y-auto px-6 py-6">
            {mode === "chat" ? (
              state.turns.length === 0 ? (
                <Hero onPick={(q) => void ask(q, userId)} onSwitchInspect={() => setMode("retrieve")} />
              ) : (
                <div className="mx-auto max-w-3xl space-y-6">
                  {state.turns.map((t) => (
                    <div
                      key={t.id}
                      id={`turn-${t.id}`}
                      className={
                        "space-y-3 scroll-mt-4 rounded-card transition-shadow " +
                        (highlightId === t.id ? "ring-2 ring-focus ring-offset-2 ring-offset-paper" : "")
                      }
                    >
                      <QueryLine query={t.query} />
                      <TurnBody
                        turn={t}
                        activeN={activeRef && activeRef.turnId === t.id ? activeRef.n : null}
                        onRefClick={(n) => selectRef(t.id, n)}
                        onRetry={retry}
                        userId={userId}
                      />
                    </div>
                  ))}
                </div>
              )
            ) : mode === "retrieve" ? (
              <RetrievalInspector state={retrieve.state} />
            ) : mode === "documents" ? (
              <div className="mx-auto max-w-4xl space-y-6">
                <UploadPanel
                  api={documents}
                  userGroups={userGroups}
                  docs={documents.docs.map((d) => ({
                    doc_id: d.doc_id,
                    filename: d.filename,
                    version: d.version,
                  }))}
                  canUpload={canUpload}
                />
                <DocumentList api={documents} isAdmin={isAdmin} currentUserId={userId} />
              </div>
            ) : (
              <AdminPanel />
            )}
          </div>
          {/* documents/admin 模式不显示对话输入框 */}
          {mode !== "admin" && mode !== "documents" && (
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
          )}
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
    </>
  );
}

/** 模式切换器（frontend-design §2.2 左栏）：问答 / 检索台 / 文档（can_upload）/ 管理台（is_admin）。 */
function ModeSwitcher({
  mode,
  onChange,
  isAdmin,
  canUpload,
}: {
  mode: Mode;
  onChange: (m: Mode) => void;
  isAdmin: boolean;
  canUpload: boolean;
}) {
  const options: { key: Mode; label: string; hint: string }[] = [
    { key: "chat", label: "问答", hint: "检索 → 生成 → 编号引用溯源" },
    { key: "retrieve", label: "检索台", hint: "只检索，看越权剔除指标" },
    ...(canUpload
      ? [{ key: "documents" as const, label: "文档", hint: "上传/入库到组（仅可上传者）" }]
      : []),
    ...(isAdmin
      ? [{ key: "admin" as const, label: "管理台", hint: "用户/组管理（仅管理员）" }]
      : []),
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

function TopBar() {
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
        <span className="font-mono text-xs text-ink-muted" title="示意规模，非实时统计">
          {TOTAL_CHUNKS.toLocaleString()} 索引单元<sup className="ml-0.5 text-[10px]">示意</sup>
        </span>
        <HealthDot />
        <UserMenu />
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
      <p className="mt-1.5 font-mono text-[11px] text-ink-muted">语料规模为示意值，非实时统计。</p>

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

/**
 * 对话历史持久化（自服务层 §7 模块 E —— Demo 档）。
 *
 * 现状基线：useChat 原本 `{turns:[]}` 纯内存，刷新即丢。本模块用 localStorage 按 user_id
 * 分键持久化"已完成"的轮次（streaming 中的不落盘，避免把半截答案固化）。
 *
 * 设计取舍（对齐草图 §7）：Demo 档 = 纯前端 localStorage，最小改动、刷新不丢；产品档
 * （conversations/messages 表 + GET /conversations）留待后端模块 E 产品档，不在本期。
 *
 * 与 audit_log 分离：audit 是合规留痕（只存 query+answer sha256，不可回放）；这里存的是
 * 用户可读的完整对话（含 citations/chunks），两回事。
 *
 * 线程/并发：localStorage 同步 API，单 tab 内 React 渲染串行调用安全；多 tab 写同 key 的
 * 最后写赢（last-write-wins）是 demo 档可接受行为，不引入 storage 事件同步（KISS）。
 *
 * 登出与隐私：本档**不在 logout 时自动清历史**（避免演示用户切账号时丢失历史）。历史按
 * user_id 分键、且内容全是该用户已授权可见的数据（后端三层 ACL 已过滤），无越权数据混入。
 * 公用设备场景如需清，用户用左栏「清空」按钮主动清；私有化阶段可改为 logout 即清。
 */

import type { Turn } from "@/hooks/useChat";

const PREFIX = "kb_chat_history:";

function key(userId: string): string {
  return `${PREFIX}${userId}`;
}

/** JSON.parse 防御：脏数据 / 旧格式 / 空值一律兜底为空数组，不抛错中断渲染。 */
function safeParse(raw: string | null): Turn[] {
  if (!raw) return [];
  try {
    const parsed = JSON.parse(raw);
    if (!Array.isArray(parsed)) return [];
    // 宽松校验：每项至少要有 id + status，过滤掉结构不符的脏项
    return parsed.filter(
      (t): t is Turn =>
        t != null &&
        typeof t === "object" &&
        typeof (t as Turn).id === "string" &&
        typeof (t as Turn).status === "string",
    );
  } catch {
    return [];
  }
}

/** 读取某用户的持久化历史。无记录 / 脏数据 / 存储不可用 → 空数组。 */
export function loadHistory(userId: string): Turn[] {
  if (!userId) return [];
  let raw: string | null = null;
  try {
    raw = localStorage.getItem(key(userId));
  } catch {
    // 隐私模式/禁用 localStorage：返回空历史（口径与 saveHistory/clearHistory 一致）
    return [];
  }
  return safeParse(raw);
}

/**
 * 持久化轮次列表。streaming 中的轮次自动剔除（不固化半截答案）。
 * userId 为空时 no-op（未登录不落盘）。
 */
export function saveHistory(userId: string, turns: Turn[]): void {
  if (!userId) return;
  // 只落盘已完成的轮次（streaming 不存，刷新后不应出现"生成中…"的僵尸态）
  const persistable = turns.filter((t) => t.status !== "streaming");
  try {
    localStorage.setItem(key(userId), JSON.stringify(persistable));
  } catch {
    // 配额超限 / 无痕模式禁用 localStorage —— demo 档静默降级（功能不丢，只是不持久化）
  }
}

/** 清空某用户历史。 */
export function clearHistory(userId: string): void {
  if (!userId) return;
  try {
    localStorage.removeItem(key(userId));
  } catch {
    // 同上，静默降级
  }
}

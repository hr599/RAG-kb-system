/**
 * 密级标签工具（design tokens §3.1）。
 *
 * 真实身份现在从 /auth/me 取（useAuth），不再硬编码 ROLES 列表。
 * 仅保留 clearanceLabel（classification 0/1/2 → Lx 展示）。
 */

/** 密级标签（classification 0/1/2 → Lx）。 */
export function clearanceLabel(level: number): string {
  return `L${level}`;
}

/**
 * 5 类演示角色（kb-system/ingest/acl_seed.py:60-66 TEST_USERS）。
 * RoleSwitcher 顶栏切换 user_id —— 演示 ACL 越权隔离的钥匙（frontend-design §3.1）。
 *
 * 注意：group_id 是归属组，clearance 是密级上限（能读 classification<=clearance 的文档）。
 * 仅 4 类语料实际入库（cninfo/arxiv/github/office_synth），故 u_legal/u_hr/u_admin 无匹配语料
 * （0 命中是 fail-closed，progress.md §5.33 已如实标注）。
 */

export interface Role {
  user_id: string;
  label: string; // 中文角色名
  group_id: string;
  clearance: number; // 密级上限 0/1/2
}

export const ROLES: readonly Role[] = [
  { user_id: "u_finance_mgr", label: "财务主管", group_id: "grp_finance", clearance: 2 },
  { user_id: "u_legal", label: "法务", group_id: "grp_legal", clearance: 1 },
  { user_id: "u_rd", label: "研发工程师", group_id: "grp_rd", clearance: 1 },
  { user_id: "u_hr", label: "人事", group_id: "grp_hr", clearance: 1 },
  { user_id: "u_admin", label: "管理员", group_id: "grp_admin", clearance: 2 },
] as const;

export const DEFAULT_ROLE = ROLES[0];

export function findRole(user_id: string): Role {
  return ROLES.find((r) => r.user_id === user_id) ?? DEFAULT_ROLE;
}

/** 密级标签（classification 0/1/2 → Lx）。 */
export function clearanceLabel(level: number): string {
  return `L${level}`;
}

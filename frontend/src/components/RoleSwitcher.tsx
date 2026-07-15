import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { Check, ChevronDown } from "lucide-react";
import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { ROLES, clearanceLabel, type Role } from "@/lib/roles";
import { cn } from "@/lib/utils";

/** 密级章配色：L0 普通 neutral / L1 重要 amber / L2 核心 seal（朱红，最醒目）。 */
function clearanceTone(level: number): BadgeVariant {
  if (level >= 2) return "seal";
  if (level === 1) return "amber";
  return "neutral";
}

/** 密级章徽标（frontend-design §3.1 印章隐喻）。 */
function ClearanceSeal({ level, className }: { level: number; className?: string }) {
  return (
    <Badge variant={clearanceTone(level)} className={cn("uppercase", className)}>
      {clearanceLabel(level)}
    </Badge>
  );
}

/**
 * 身份切换器（frontend-design §3.1）—— 演示 ACL 的钥匙。
 * 触发器 + 下拉项均带密级章（L0/L1/L2 分色），把"我是什么密级"肉眼可见。
 */
export function RoleSwitcher({
  role,
  onChange,
}: {
  role: Role;
  onChange: (r: Role) => void;
}) {
  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <button
          className="flex items-center gap-2 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-sm hover:bg-surface-sunken"
          aria-label="切换身份"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-full bg-ink text-xs font-medium text-paper">
            {role.label.slice(0, 1)}
          </span>
          <span className="flex flex-col items-start leading-tight">
            <span className="flex items-center gap-1.5 text-ink">
              {role.label}
              <ClearanceSeal level={role.clearance} />
            </span>
            <span className="font-mono text-xs text-ink-muted">
              {role.user_id} · 可见 {role.group_id}
            </span>
          </span>
          <ChevronDown className="h-4 w-4 text-ink-muted" />
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          align="end"
          sideOffset={6}
          className="z-50 w-64 rounded-card border border-hairline bg-surface p-1 shadow-card"
        >
          {ROLES.map((r) => (
            <DropdownMenu.Item
              key={r.user_id}
              onSelect={() => onChange(r)}
              className={cn(
                "flex cursor-pointer items-center justify-between rounded-md px-2 py-2 text-sm outline-none data-[highlighted]:bg-surface-sunken",
                r.user_id === role.user_id && "bg-surface-sunken",
              )}
            >
              <span className="flex flex-col">
                <span className="flex items-center gap-1.5 text-ink">
                  {r.label}
                  <ClearanceSeal level={r.clearance} />
                </span>
                <span className="font-mono text-xs text-ink-muted">
                  {r.user_id} · 可见 {r.group_id}
                </span>
              </span>
              {r.user_id === role.user_id && <Check className="h-4 w-4 text-verify" />}
            </DropdownMenu.Item>
          ))}
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

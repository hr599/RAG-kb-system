import * as DropdownMenu from "@radix-ui/react-dropdown-menu";
import { LogOut, Moon, Sun } from "lucide-react";
import { Badge, type BadgeVariant } from "@/components/ui/badge";
import { useAuth } from "@/hooks/useAuth";
import { useTheme } from "@/hooks/useTheme";
import { clearanceLabel } from "@/lib/roles";
import { cn } from "@/lib/utils";

/** 密级章配色：L0 普通 neutral / L1 重要 amber / L2 核心 seal（朱红，最醒目）。 */
function clearanceTone(level: number): BadgeVariant {
  if (level >= 2) return "seal";
  if (level === 1) return "amber";
  return "neutral";
}

/**
 * 用户菜单（替代旧 RoleSwitcher）。显示当前登录身份（自服务层 §3）：
 * 显示名 + 密级章 + 可见组。下拉含登出。
 *
 * 登录态驱动，不再是演示切换器。ACL 隔离演示改由管理台"移组"完成（红线2 可视化）。
 */
export function UserMenu() {
  const { user, logout } = useAuth();
  const { theme, toggle } = useTheme();
  if (!user) return null;

  const groupLabel = user.groups.length > 0 ? user.groups.join(", ") : "（无组）";
  const isDark = theme === "dark";

  return (
    <DropdownMenu.Root>
      <DropdownMenu.Trigger asChild>
        <button
          className="flex items-center gap-2 rounded-lg border border-hairline bg-surface px-3 py-1.5 text-sm hover:bg-surface-sunken"
          aria-label="账户"
        >
          <span className="flex h-7 w-7 items-center justify-center rounded-full bg-ink text-xs font-medium text-paper">
            {(user.display_name ?? user.user_id).slice(0, 1)}
          </span>
          <span className="flex flex-col items-start leading-tight">
            <span className="flex items-center gap-1.5 text-ink">
              {user.display_name ?? user.user_id}
              <Badge variant={clearanceTone(user.clearance)} className="uppercase">
                {clearanceLabel(user.clearance)}
              </Badge>
              {user.is_admin && (
                <Badge variant="focus" className="uppercase">
                  管理员
                </Badge>
              )}
            </span>
            <span className="font-mono text-xs text-ink-muted">可见 {groupLabel}</span>
          </span>
        </button>
      </DropdownMenu.Trigger>
      <DropdownMenu.Portal>
        <DropdownMenu.Content
          align="end"
          sideOffset={6}
          className={cn(
            "z-50 w-64 rounded-card border border-hairline bg-surface p-1 shadow-card",
          )}
        >
          <div className="px-3 py-2">
            <p className="font-mono text-xs text-ink-muted">{user.email}</p>
            <p className="font-mono text-xs text-ink-muted">
              {user.user_id} · {user.groups.join(", ") || "无组"}
            </p>
          </div>
          <DropdownMenu.Item
            onSelect={toggle}
            className="flex cursor-pointer items-center gap-2 rounded-md px-3 py-2 text-sm text-ink outline-none data-[highlighted]:bg-surface-sunken"
          >
            {isDark ? <Sun className="h-4 w-4" /> : <Moon className="h-4 w-4" />}
            {isDark ? "浅色模式" : "深色模式"}
          </DropdownMenu.Item>
          <DropdownMenu.Separator className="my-1 h-px bg-hairline" />
          <DropdownMenu.Item
            onSelect={() => logout()}
            className="flex cursor-pointer items-center gap-2 rounded-md px-3 py-2 text-sm text-seal outline-none data-[highlighted]:bg-surface-sunken"
          >
            <LogOut className="h-4 w-4" />
            登出
          </DropdownMenu.Item>
        </DropdownMenu.Content>
      </DropdownMenu.Portal>
    </DropdownMenu.Root>
  );
}

import { useCallback, useState } from "react";
import { DEFAULT_ROLE, type Role } from "@/lib/roles";

/**
 * 集中当前身份（user_id）。RoleSwitcher 切换 → 后续请求带上。
 * 私有化后把 setCurrent 替成从 X-User-Id 网关头读（frontend-design §8），组件不动。
 */
export function useUser() {
  const [role, setRole] = useState<Role>(DEFAULT_ROLE);

  const switchRole = useCallback((next: Role) => {
    setRole(next);
  }, []);

  return { role, switchRole };
}

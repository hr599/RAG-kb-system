import { createContext, useCallback, useContext, useEffect, useState, type ReactNode } from "react";
import { ApiError, clearToken, getToken, getMe, postLogin, setToken } from "@/lib/api";
import type { AppUser, LoginRequest } from "@/lib/types";

/**
 * 认证上下文（自服务层 §3）。管理登录态：
 * - 挂载时若有 token，调 /auth/me 确认有效 → 设 user；失败清 token。
 * - login(email, password) → postLogin → 存 token + 设 user。
 * - logout() → 清 token + 设 user=null。
 *
 * 替代旧的 useUser（本地 RoleSwitcher）。登录态驱动 is_admin/can_upload gate。
 */

interface AuthState {
  user: AppUser | null;
  loading: boolean; // 初始 /auth/me 探活中
  error: string | null;
  login: (req: LoginRequest) => Promise<void>;
  logout: () => void;
  /** 重试 /auth/me 探活（错误屏的"重试"按钮用）。token 在则重查，无 token 则清错。 */
  retry: () => void;
}

const AuthContext = createContext<AuthState | null>(null);

export function AuthProvider({ children }: { children: ReactNode }) {
  const [user, setUser] = useState<AppUser | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // 探活 token：抽成函数供挂载与 retry 共用。审视 important#2：只在 401/403（token 真失效）
  // 时清 token；网络瞬断/500 等保留 token + 显示错误，避免误踢有效登录。
  const probe = useCallback(() => {
    const token = getToken();
    if (!token) {
      setLoading(false);
      setUser(null);
      return;
    }
    setLoading(true);
    setError(null);
    getMe()
      .then((res) => setUser(res.user))
      .catch((err) => {
        if (err instanceof ApiError && (err.status === 401 || err.status === 403)) {
          clearToken();
          setUser(null);
        } else {
          // 网络/服务异常：保留 token，提示用户重试（不清登录态）
          setError("服务暂时不可用，请刷新重试");
        }
      })
      .finally(() => setLoading(false));
  }, []);

  useEffect(() => {
    probe();
  }, [probe]);

  const login = useCallback(async (req: LoginRequest) => {
    setError(null);
    const res = await postLogin(req);
    setToken(res.token);
    setUser(res.user);
  }, []);

  const logout = useCallback(() => {
    clearToken();
    setUser(null);
  }, []);

  const retry = useCallback(() => {
    probe();
  }, [probe]);

  return (
    <AuthContext.Provider value={{ user, loading, error, login, logout, retry }}>
      {children}
    </AuthContext.Provider>
  );
}

export function useAuth(): AuthState {
  const ctx = useContext(AuthContext);
  if (!ctx) throw new Error("useAuth 必须在 AuthProvider 内使用");
  return ctx;
}

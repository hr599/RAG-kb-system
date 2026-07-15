import { Archive } from "lucide-react";
import { useState } from "react";
import { useNavigate } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { ApiError } from "@/lib/api";
import { useAuth } from "@/hooks/useAuth";

/**
 * 登录页（自服务层 §3.1）。dev 轻量自建认证：email + password。
 *
 * 演示账号（后端迁移 0007 backfill，统一密码 demo1234）：
 *   u_admin@demo.local（管理员 L2）
 *   u_finance_mgr@demo.local（财务主管 L2，可上传）
 *   u_rd@demo.local（研发 L1）
 */
const DEMO_ACCOUNTS = [
  { email: "u_admin@demo.local", label: "管理员" },
  { email: "u_finance_mgr@demo.local", label: "财务主管" },
  { email: "u_rd@demo.local", label: "研发" },
];

export function LoginPage() {
  const { login } = useAuth();
  const navigate = useNavigate();
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const submit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (busy) return;
    setError(null);
    setBusy(true);
    try {
      await login({ email: email.trim(), password });
      navigate("/");
    } catch (err) {
      setError(
        err instanceof ApiError && err.status === 401
          ? "邮箱或密码错误"
          : "登录失败，请检查后端服务是否在线",
      );
    } finally {
      setBusy(false);
    }
  };

  const quickFill = (demoEmail: string) => {
    setEmail(demoEmail);
    setPassword("demo1234");
  };

  return (
    <div className="flex min-h-full items-center justify-center bg-paper px-4 py-12">
      <div className="w-full max-w-sm space-y-6">
        <div className="flex flex-col items-center gap-2 text-center">
          <Archive className="h-8 w-8 text-ink" />
          <h1 className="font-display text-2xl text-ink">知识卷宗 · KB</h1>
          <p className="text-sm text-ink-muted">企业文档可信问答工作台</p>
        </div>

        <form onSubmit={submit} className="space-y-4 rounded-card border border-hairline bg-surface p-6 shadow-card">
          <div className="space-y-1.5">
            <label htmlFor="email" className="text-sm text-ink">
              邮箱
            </label>
            <Input
              id="email"
              type="email"
              autoComplete="username"
              value={email}
              onChange={(e) => setEmail(e.target.value)}
              placeholder="you@demo.local"
              required
              disabled={busy}
            />
          </div>
          <div className="space-y-1.5">
            <label htmlFor="password" className="text-sm text-ink">
              密码
            </label>
            <Input
              id="password"
              type="password"
              autoComplete="current-password"
              value={password}
              onChange={(e) => setPassword(e.target.value)}
              placeholder="••••••••"
              required
              disabled={busy}
            />
          </div>
          {error && <p className="text-sm text-seal">{error}</p>}
          <Button type="submit" disabled={busy} className="w-full">
            {busy ? "登录中…" : "登录"}
          </Button>
        </form>

        <div className="space-y-2">
          <p className="text-center font-mono text-xs text-ink-muted">
            演示账号（密码 demo1234）
          </p>
          <div className="flex flex-wrap justify-center gap-2">
            {DEMO_ACCOUNTS.map((a) => (
              <button
                key={a.email}
                type="button"
                onClick={() => quickFill(a.email)}
                className="rounded-md border border-hairline bg-surface px-2.5 py-1 text-xs text-ink hover:bg-surface-sunken"
              >
                {a.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  );
}

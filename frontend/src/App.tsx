import { Navigate, Route, Routes, useLocation } from "react-router-dom";
import { Button } from "@/components/ui/button";
import { useAuth } from "@/hooks/useAuth";
import { LoginPage } from "@/pages/LoginPage";
import { Workbench } from "@/pages/Workbench";

/** 需登录的路由守卫：未登录跳 /login，loading 时显示占位。 */
function RequireAuth({ children }: { children: React.ReactNode }) {
  const { user, loading, error, retry } = useAuth();
  const location = useLocation();
  if (loading) {
    return (
      <div className="flex h-full items-center justify-center text-sm text-ink-muted">
        加载中…
      </div>
    );
  }
  // 有 token 却探活失败（网络/服务异常，非 401）：显示可重试错误屏，不误踢去登录页。
  // 401/403（token 真失效）已在 useAuth 清 token + user=null 且 error=null → 走下面 !user 分支。
  if (!user && error) {
    return (
      <div className="flex h-full flex-col items-center justify-center gap-3 px-6 text-center">
        <p className="text-sm text-ink">{error}</p>
        <Button variant="outline" onClick={retry}>
          重试
        </Button>
      </div>
    );
  }
  if (!user) {
    return <Navigate to="/login" state={{ from: location.pathname }} replace />;
  }
  return <>{children}</>;
}

export default function App() {
  return (
    <Routes>
      <Route path="/login" element={<LoginPage />} />
      <Route
        path="/*"
        element={
          <RequireAuth>
            <Workbench />
          </RequireAuth>
        }
      />
    </Routes>
  );
}

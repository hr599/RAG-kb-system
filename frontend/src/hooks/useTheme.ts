/**
 * 深浅色主题（frontend-design §5）。令牌已在 index.css 就位（[data-theme=dark]），
 * 本 hook 只负责：①初始决定 data-theme（localStorage > prefers-color-scheme）②切换时改属性。
 *
 * 防 FOUC：index.html 默认 data-theme="light"，main.tsx 在 React 挂载前同步调
 * initTheme() 设好属性（用户已存偏好不会先闪白再变暗）。
 *
 * darkMode 配置：tailwind.config.ts darkMode: ["class", '[data-theme="dark"]']。
 */

import { useCallback, useEffect, useState } from "react";

export type Theme = "light" | "dark";

const STORAGE_KEY = "kb_theme";

function readInitial(): Theme {
  try {
    const stored = localStorage.getItem(STORAGE_KEY);
    if (stored === "light" || stored === "dark") return stored;
  } catch {
    // 无痕模式禁用 localStorage：静默退回系统偏好
  }
  if (typeof window !== "undefined" && window.matchMedia) {
    return window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light";
  }
  return "light";
}

/** 应用主题到 <html>（设 data-theme 属性）。幂等。 */
function applyTheme(theme: Theme): void {
  document.documentElement.setAttribute("data-theme", theme);
}

/**
 * React 挂载前同步初始化主题（防 FOUC）。在 main.tsx 最早处调用一次。
 * 若用户无 localStorage 偏好，沿用 index.html 的 light 默认（matchMedia 取系统）。
 */
export function initTheme(): void {
  applyTheme(readInitial());
}

/** 主题 hook：返回当前主题 + toggle。切换时写 localStorage 并改 <html data-theme>。 */
export function useTheme(): { theme: Theme; toggle: () => void } {
  const [theme, setTheme] = useState<Theme>(readInitial);

  // theme 变更时同步：写 <html data-theme>（驱动 CSS 令牌）+ 持久化偏好。
  // 副作用集中在 effect，updater 保持纯函数（避免 StrictMode 双调用的副作用语义歧义）。
  useEffect(() => {
    applyTheme(theme);
    try {
      localStorage.setItem(STORAGE_KEY, theme);
    } catch {
      // 存储不可用：仅本次会话内存生效
    }
  }, [theme]);

  const toggle = useCallback(() => {
    setTheme((cur) => (cur === "dark" ? "light" : "dark"));
  }, []);

  return { theme, toggle };
}

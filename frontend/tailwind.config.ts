import type { Config } from "tailwindcss";

// 设计令牌（frontend-design.md §1 "Slate & Seal"）→ Tailwind 工具类。
// 色彩用 CSS 变量驱动（见 index.css :root / [data-theme=dark]），light/dark 自动切换。
// 语义色互斥：seal=密级/注入(朱红) · verify=有据✓(teal) · amber=权限/降级 · focus=键盘焦点。
const semantic = {
  paper: "rgb(var(--paper) / <alpha-value>)",
  surface: "rgb(var(--surface) / <alpha-value>)",
  "surface-sunken": "rgb(var(--surface-sunken) / <alpha-value>)",
  ink: "rgb(var(--ink) / <alpha-value>)",
  "ink-muted": "rgb(var(--ink-muted) / <alpha-value>)",
  hairline: "rgb(var(--hairline) / <alpha-value>)",
  seal: "rgb(var(--seal) / <alpha-value>)",
  verify: "rgb(var(--verify) / <alpha-value>)",
  amber: "rgb(var(--amber) / <alpha-value>)",
  focus: "rgb(var(--focus) / <alpha-value>)",
};

export default {
  // shadcn/ui 惯例：只扫 src/
  content: ["./index.html", "./src/**/*.{ts,tsx}"],
  darkMode: ["class", '[data-theme="dark"]'],
  theme: {
    extend: {
      colors: semantic,
      fontFamily: {
        display: ['"Space Grotesk"', '"MiSans"', '"思源黑体"', "sans-serif"],
        body: ['"Inter"', '"思源黑体"', "sans-serif"],
        mono: ['"IBM Plex Mono"', '"JetBrains Mono"', "ui-monospace", "monospace"],
      },
      // 1.25 minor-third（frontend-design §1.2）
      fontSize: {
        xs: ["12px", { lineHeight: "1.6" }],
        sm: ["13px", { lineHeight: "1.6" }],
        base: ["15px", { lineHeight: "1.6" }],
        lg: ["17px", { lineHeight: "1.5" }],
        xl: ["22px", { lineHeight: "1.15" }],
        "2xl": ["30px", { lineHeight: "1.15" }],
        "3xl": ["40px", { lineHeight: "1.15" }],
      },
      borderRadius: {
        card: "10px",
        seal: "4px", // 印章元素：方框感，非圆润
      },
      boxShadow: {
        card: "0 1px 2px rgba(20,35,59,.06)",
        drawer: "0 8px 24px rgba(20,35,59,.12)",
      },
      // 仅三处动效（frontend-design §1.3）
      keyframes: {
        "drawer-in": {
          from: { transform: "translateX(16px)", opacity: "0" },
          to: { transform: "translateX(0)", opacity: "1" },
        },
        blink: {
          "0%, 100%": { opacity: "1" },
          "50%": { opacity: "0" },
        },
      },
      animation: {
        "drawer-in": "drawer-in 240ms cubic-bezier(.2,.8,.2,1)",
        blink: "blink 1s step-end infinite",
      },
    },
  },
  plugins: [],
} satisfies Config;

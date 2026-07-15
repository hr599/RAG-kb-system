import react from "@vitejs/plugin-react";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";

const __dirname = path.dirname(fileURLToPath(import.meta.url));

// 后端 FastAPI 跑在 :8000（retrieval.main:app）。dev 用 proxy 让 api client 走相对 /api，
// 与同源一致、无 CORS 烦恼；prod 反代到同一 origin 即可。CORS 后端默认 * 也直连可用。
export default defineConfig({
  plugins: [react()],
  resolve: {
    alias: {
      // 对齐 tsconfig.app.json 的 paths "@/*" → "./src/*"
      "@": path.resolve(__dirname, "./src"),
    },
  },
  server: {
    port: 5173,
    proxy: {
      "/api": {
        target: "http://localhost:8000",
        changeOrigin: true,
        rewrite: (path) => path.replace(/^\/api/, ""),
      },
    },
  },
});

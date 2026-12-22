import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The dev server (port 5174) proxies `/api` — HTTP requests and the
// `/api/jobs/*/stream` / `/api/logs/*/stream` WebSockets — to the FastAPI
// control plane on 127.0.0.1:8013, so the browser only ever talks to its own
// origin (no CORS, no mixed content). Override the target with
// VITE_API_PROXY_TARGET when the API runs elsewhere.
const apiTarget = process.env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8013'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    strictPort: true,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: true,
        ws: true,
      },
    },
  },
  build: {
    // FastAPI serves this directory directly in production (api/webui.py).
    outDir: 'dist',
    emptyOutDir: true,
  },
})

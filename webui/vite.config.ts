import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

// The dev server (port 5174) proxies `/api` — HTTP requests and the
// `/api/jobs/*/stream` WebSockets — to the FastAPI control plane on
// 127.0.0.1:8013, so the browser only ever talks to its own origin (no CORS,
// no mixed content). Override the target with VITE_API_PROXY_TARGET.
//
// `changeOrigin: false` is deliberate: the API's CSRF guard for
// cookie-authenticated mutations requires `Origin` and `Host` to match. With
// `changeOrigin: true` the proxy rewrites Host to 127.0.0.1:8013 while the
// browser sends Origin http://localhost:5174, and every session-authenticated
// POST/PUT/PATCH from the dev UI is refused with 403 (measured).
const apiTarget = process.env.VITE_API_PROXY_TARGET || 'http://127.0.0.1:8013'

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5174,
    strictPort: true,
    proxy: {
      '/api': {
        target: apiTarget,
        changeOrigin: false,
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

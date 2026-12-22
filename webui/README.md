# webui

React + TypeScript + Vite single-page control-plane frontend. It occupies the **Clients**
layer: every call goes to the FastAPI control plane over REST/WebSocket (`/api`), never to
model files, datasets or keys on disk.

## Layout

- `src/api/` — the typed API/WebSocket client: `client.ts` (fetch wrapper), `config.ts`
  (base URL / API key storage), `errors.ts` (standard envelope → `ApiError`),
  `notifications.ts` (toast/banner store), `websocket.ts` (job progress stream), and one
  module per API domain (`auth`, `jobs`, `datasets`, `experiments`, `compilation`,
  `bundles`, `evaluation`, `explain`, `reports`, `gates`, `registry`, `keys`, `inference`,
  `projects`, `design`, `legacy`) re-exported from `index.ts`. Unit tests sit beside them.
- `src/layout/` — the auth gate (`auth.tsx`, `Login.tsx`), the shell (`Shell.tsx`),
  sidebar/navigation (`Sidebar.tsx`, `navigation.ts`), top bar (`Topbar.tsx`, `hooks.ts` —
  polling with `silent`), shared task state (`tasks.tsx`, localStorage `hesurrogate_task`)
  and the notification region.
- `src/components/ui.tsx` — small shared primitives (Badge, Loading, ErrorNote, EmptyState).
- `src/pages/` — lazy-loaded routes for every plan phase (P1–P8); page component tests live
  beside the pages they cover.
- `e2e/` — Playwright browser walkthrough (`npm run test:e2e`) and its client-side Python
  helper (`helpers/client_artifacts.py`).
- `legacy/index.html` — the Phase-6 single-file dashboard, kept only as a fallback served
  by `api/webui.py` when no Vite build exists.
- `dist/` — `npm run build` output (git-ignored). FastAPI serves it directly when present.

## Development

```bash
cd webui
npm install
npm run dev          # http://localhost:5174, proxies /api (HTTP + WS) to 127.0.0.1:8013
npm run build        # tsc -b && vite build -> dist/
npm run test         # vitest (jsdom) — API client + page component tests
npm run lint         # oxlint
npm run test:e2e     # Playwright (Chromium) — full journey against a live API + Vite proxy
```

`npm run test:e2e` starts its own servers (uvicorn on :8013 with a throwaway
`webui/.e2e-api-home`, Vite on :5174), needs the repository Python venv (`.venv/bin/python`)
and a one-time `npx playwright install chromium`, and takes ~20 s because it keygens and runs
a 4-bit DecisionTree circuit. Artifacts land in `webui/e2e/.artifacts/` (git-ignored).

Run the API on port 8013 so the proxy target matches:

```bash
cd ..
env -u PYTHONPATH ./.venv/bin/python -m uvicorn api.main:create_app --factory --port 8013
```

Overrides: `VITE_API_PROXY_TARGET` changes the dev proxy target; `VITE_API_BASE_URL` sets
an absolute API base for the client (see plan P0.2).

## Precedence of the legacy dashboard

`api/webui.py` resolves what to serve at `/` in this order: explicit `webui_dir` index file
→ `webui/dist/index.html` (SPA with client-side route fallback) → `webui/legacy/index.html`.
Unknown `/api` paths remain JSON 404s in the standard error envelope.

## Docker packaging

From the repository root (`docker/docker-compose.yml`):

```bash
docker compose -f docker/docker-compose.yml --profile prod up -d   # API + compiled SPA on :8013
docker compose -f docker/docker-compose.yml --profile dev up       # Vite dev server :5174 -> API :8013
docker compose -f docker/docker-compose.yml --profile tools run --rm hesurrogate-dev pytest
```

See `docker/README.md` for the multi-stage build and the measured checks.

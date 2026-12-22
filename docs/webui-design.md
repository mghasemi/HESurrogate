# Web UI design

The Web UI is a React + TypeScript + Vite single-page application (`webui/`) that occupies
the **Clients** layer of HESurrogate. It talks to the FastAPI control plane (`api/`) over
REST/WebSocket only, and never reads datasets, models or keys from disk. It is tracked in
Vikunja as **HESurrogate Web UI — React/Vite Control-Plane Frontend (P0–P8)**, project 44,
mirroring `hesurrogate_web_ui_implementation_plan.md` (local-only, `~/Downloads/`).

## P0.1 — Vite + React workspace

### Why

The Phase-6 dashboard was a single hand-written `webui/index.html` served at `/`. The Web
UI plan replaces it with a typed SPA that can grow to the full page set (data, model,
release, operate, system) with route-level code splitting, a shared API/WebSocket client
(P0.2) and an auth shell (P0.3).

### Decisions

- **React 19 + Vite 8 + TypeScript 6, Recharts for charts.** Same stack as the sibling
  SKSurrogate UI, so components and conventions port with minimal friction; Recharts covers
  the Pareto scatter, heatmaps and diagnostic curves the plan calls for.
- **Dev port 5174, API port 8013.** `vite.config.ts` proxies `/api` (HTTP and WebSocket,
  `ws: true`, which covers `/api/jobs/*/stream` and `/api/logs/*/stream`) to
  `http://127.0.0.1:8013`; override with `VITE_API_PROXY_TARGET`. The control plane's
  documented/Docker port was moved from 8000 to 8013 in the same commit so the default dev
  and production stories agree (SKSurrogate uses 8013 too). `hesurrogate.serve_fhe` keeps
  its own standalone default.
- **The legacy dashboard is kept, not deleted.** `git mv webui/index.html
  webui/legacy/index.html`; `api/webui.py` serves the built SPA when `webui/dist/index.html`
  exists, else falls back to the legacy file. A missing build never produces a broken UI.
- **FastAPI serves the production build.** `api/webui.py::register_webui` adds the SPA
  catch-all *after* every `/api` route; unknown `/api` paths remain JSON 404s in the
  standard error envelope. `webui_dist` and `webui_dir` were added to `create_app` so tests
  pin each serving mode without a real build.
- **Route-level code splitting is verified, not assumed.** `src/App.tsx` lazy-imports both
  placeholder pages; the production build emits one chunk per page.
- **`npm` lockfile is committed.** `webui/package-lock.json` is tracked for reproducible
  UI builds; `node_modules/` and `dist/` are git-ignored.

### Measured (2026-12-21, Node v22.23.1 / npm 10.9.8)

| Check | Result |
| :--- | :--- |
| `npm install` | 71 packages, 0 vulnerabilities |
| `npm run build` (`tsc -b && vite build`) | 26 modules; `index.html` 0.47 kB, shared JS 258.93 kB (82.27 kB gzip), CSS 0.34 kB |
| Lazy chunks | `Dashboard-*.js` 0.38 kB, `NotFound-*.js` 0.27 kB — one chunk per route |
| Dev proxy | `GET http://localhost:5174/api/health` → API JSON (`status: ok`); `/` and `/datasets` → Vite index (200) |
| Vite listen address | binds `localhost` (`[::1]:5174`) by default; `--host` needed for container exposure |
| Built SPA served by FastAPI on 8013 | `/` → 200 `dist/index.html`; `/datasets` → 200 index fallback; `/api/nope` → 404 envelope |
| Tests | `tests/api/test_webui_serving.py` (4) + `test_app_skeleton.py` (7) pass |

### Deliberate non-goals for P0.1

- No auth gate, top bar, task picker or sidebar (P0.3).
- No typed API/WebSocket client (P0.2).
- No real pages — only two placeholders to prove the router and splitting.
- No multi-stage Docker UI build yet (P8.3); the image still only exposes port 8013.

### Honest gaps

- The Vite dev server binds `localhost` only; P8.3's `--profile dev` container will need
  `--host 0.0.0.0` or a config change.
- `webui/dist` is not copied into the runtime image, so inside the current image `/` still
  serves the legacy dashboard until P8.3 adds the web build stage.

## P0.2 — Typed API & WebSocket client

### Why

Every page needs one place that knows where the API lives, how credentials travel, and how
the control plane's standard error envelope maps to something a user can read. Without it
each page grows its own fetch call and its own error handling.

### Decisions

- **One module per API domain** under `webui/src/api/` (`auth`, `jobs`, `datasets`,
  `experiments`, `compilation`, `bundles`, `evaluation`, `explain`, `reports`, `gates`,
  `registry`, `keys`, `inference`, `projects`, `design`, plus a `legacy` bridge for the
  Phase-6 dashboard routes), re-exported from `index.ts`. Types mirror the routers and
  request schemas; free-form dict responses stay `Record<string, unknown>`.
- **Base and key storage.** `localStorage` keys `hesurrogate_api_base` / `hesurrogate_api_key`,
  falling back to `VITE_API_BASE_URL` then same-origin (`""`). `credentials: "include"`
  rides the HttpOnly session cookie; the key goes as `X-API-Key` on HTTP and as the
  `api_key` query parameter on WebSocket handshakes (browsers cannot set WS headers).
- **Error envelope → typed `ApiError`.** `buildApiError` parses
  `{detail, status, error, request_id}` into `status`, `code`, `message`, `detail`,
  `requestId` and the `X-Reason` refusal code. The seven statuses the plan names
  (400/401/403/404/409/413/422) get their exact server codes; FastAPI 422 `detail` lists
  render as `field: message; …`; non-JSON bodies and network failures (status 0,
  `network_error`) fall back cleanly.
- **Toast/banner store.** `notifications.ts` is a small subscribable array
  (`notify`, `notifyError`, `subscribeNotifications`, `dismiss`, `clear`); the fetch wrapper
  emits an error notification on every failure unless the caller passes `silent: true`.
  Rendering the banner belongs to the app shell (P0.3).
- **Helpers split by body type.** `request` (JSON), `requestForm`/`requestFormBlob`
  (multipart; `Content-Type` deliberately unset so the browser sets the boundary),
  `requestBlob`/`requestText` (downloads and Markdown reports). `predictFhe` only accepts
  opaque bytes (`Blob`s), never plaintext feature rows.
- **WebSocket helper** (`openJobStream` / `subscribeToJob`) parses JobRecord frames,
  surfaces `{error: "..."}` frames, closes on unsubscribe, and ignores malformed frames.
  No auto-reconnect: callers keep a light poll as fallback (same pattern as SKSurrogate).
- **Vitest + jsdom** were added now because the item's acceptance asks for unit-tested
  envelope mapping; `npm run test` runs `src/**/*.test.{ts,tsx}` (P8.1 reuses the config).

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| `npm run test` | 4 files, **39 tests pass** in ~0.3 s (errors 12, config 7, client 14, jobs 6) |
| `npm run build` (`tsc -b && vite build`) | passes; production bundle unchanged (API layer not imported by a page yet) |
| `npm run lint` (oxlint) | clean |
| Added dev dependencies | `vitest ^5.1.2`, `jsdom ^31.3.0` (lockfile updated, 0 vulnerabilities) |

### Deliberate non-goals for P0.2

- No auth gate, top bar, task picker or toast component (P0.3).
- No TanStack Query hooks — pages own their queries.
- No upload progress events (fetch has no standard upload progress).

### Honest gaps

- WebSocket reconnection is left to callers (poll fallback), not built into the helper.
- `predictFhe` returns the raw binary response and exposes the execution headers
  (`X-FHE-Execution-Ms`, `X-Request-ID`, `X-HESurrogate-Rows`) rather than parsing the
  framed ciphertexts — decryption stays client-side, as the boundary requires.

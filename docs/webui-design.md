# Web UI design

The Web UI is a React + TypeScript + Vite single-page application (`webui/`) that occupies
the **Clients** layer of HESurrogate. It talks to the FastAPI control plane (`api/`) over
REST/WebSocket only, and never reads datasets, models or keys from disk. It is tracked in
Vikunja as **HESurrogate Web UI — React/Vite Control-Plane Frontend (P0–P8)**, project 44,
mirroring `hesurrogate_web_ui_implementation_plan.md` (local-only, `~/Downloads/`); the
**Federation** page (`/federation`, §F6.4 below) extends it for the federation plan (project 45).

## Page map

The SPA has 21 routes in six sidebar groups (`webui/src/layout/navigation.ts`), served by
lazy-loaded page chunks under `webui/src/pages/`:

| Group | Route | Page | Documented in |
| :--- | :--- | :--- | :--- |
| Overview | `/` | Dashboard | P1 |
| Overview | `/projects` | Projects | P7 |
| 1. Data | `/datasets` | Datasets | P1 |
| 1. Data | `/compare` | Dataset Compare | P9 |
| 1. Data | `/linkage` | Dataset Linkage | P9 |
| 1. Data | `/cohort-report` | Cohort Report | P9 |
| 1. Data | `/preprocessing` | Data Preprocessing | P1 |
| 1. Data | `/features` | Feature Analysis | P1 |
| 1. Data | `/design` | Experiment Design | P1 |
| 2. Model | `/experiments` | Experiments | P2 |
| 2. Model | `/evaluation` | Evaluation | P4 |
| 2. Model | `/explain` | Explain | P4 |
| 2. Model | `/bundles` | Model Bundles | P3 |
| 2. Model | `/federation` | Federation | F6.4 |
| 3. Release | `/quality-gates` | Quality Gates | P5 |
| 3. Release | `/registry` | Registry & Deployment | P5 |
| 4. Operate | `/keys` | Evaluation Keys | P6 |
| 4. Operate | `/inference` | Encrypted Inference | P6 |
| System | `/jobs` | Jobs | P7 |
| System | `/logs` | Logs | P7 |
| System | `/settings` | Settings / Audit | P7 |

The shell itself (auth gate, sidebar, top bar, notification region) is P0.3; the typed
API/WebSocket client in `webui/src/api/` is P0.2.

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

## P0.3 — Auth gate & app shell

### Why

Every route has to be gated by the same identity check, and the header has to show the
same live facts (which task, which model is serving, whether the API is reachable, which
hardware the circuits target). Centralising that in one shell keeps pages from re-inventing
auth and polling.

### Decisions

- **Auth gate above every route.** `webui/src/layout/auth.tsx` probes
  `/api/auth/status` then `/api/auth/me` (honours the HttpOnly session cookie *and* a
  localStorage API key). Open mode (`auth_enforced: false`) renders the shell directly;
  enforced + anonymous renders `Login.tsx` instead of any route. The sign-in screen offers
  username/password (session cookie), an API-key form, and — when `bootstrap_required` —
  the server-side env instructions (`HESURROGATE_ADMIN_USERNAME/PASSWORD`) instead of a
  form that cannot succeed.
- **Sidebar** mirrors the plan's groups exactly: Overview (Dashboard, Projects),
  1. Data (Datasets, Data Preprocessing, Feature Analysis, Experiment Design), 2. Model
  (Experiments, Evaluation, Explain, Model Bundles), 3. Release (Quality Gates, Registry &
  Deployment), 4. Operate (Evaluation Keys, Encrypted Inference), System (Jobs, Logs,
  Settings / Audit). Off-canvas below 920 px with a scrim; closing happens on navigation.
- **Top bar** (`Topbar.tsx`): shared task picker (`localStorage` key `hesurrogate_task`,
  `<select>` + `+ Add new task…` inline input), `N jobs active` pill polling
  `GET /api/jobs/active` every 4 s (hidden at 0), `Serving <version> · <task>` pill from the
  registry's `production` lifecycle alias (refreshed every 15 s for the selected task), API
  online/offline indicator (`/api/health`, 10 s), hardware badge (`arch · DEVICE` from
  `/api/ready`, e.g. `x86_64 · CPU`), and the identity menu (username · admin, source,
  Settings link, Sign out).
- **Every polling query is `silent`** so an outage shows in the indicator instead of
  pushing a toast every 4 s.
- **Notification region** renders the P0.2 store (`useSyncExternalStore` on a stable
  snapshot) with level colours, status/code, request id, dismiss and clear-all.
- **API additions the shell needed (measured gaps in the previous API):**
  - `GET /api/tasks` (new `api/routers/tasks.py`) aggregates task names from the per-task
    storage layout (`datasets/`, `bundles/`, `registry/`, `reports/`, `checkpoints/`) and
    `task_name` fields in job/project records, filtered through the task ACL
    (`acl.visible_ids`).
  - `GET /api/registry/{task}` now includes `aliases` (lifecycle pointers such as
    `latest`/`production`) from `registry.summary()`, so the serving pill needs one
    request instead of inferring from version states.
- **Pages are lazy placeholder chunks** (17 routes + NotFound), each naming the plan item
  that will replace it; no page fakes data.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| `npm run test` | 5 files, **48 tests pass** (~1.1 s); 9 new layout tests cover gate, API-key login, bootstrap note, sidebar groups, pills, task picker persistence, identity menu, notification region |
| `npm run build` | 18 lazy page chunks + `Login` chunk (3.17 kB); shared JS 317.68 kB (101.04 kB gzip), CSS 6.58 kB |
| `npm run lint` | exit 0 (3 fast-refresh warnings on context+hook exports) |
| Live, open mode (API :8013 + Vite :5174) | 6 sidebar groups / 17 links; top bar shows `API online`, `x86_64 · CPU`, `no auth` |
| Live, auth enforced | `/` renders Sign in with no sidebar; login as bootstrapped admin shows `admin · admin`; a partition POST via the UI proxy went 403 → 201 after the proxy fix below |
| Live task picker | task created through the API appeared in `/api/tasks` and the picker after refresh; selecting it persisted `hesurrogate_task` |
| Python fast suite | 356 tests pass (354 + 2 new `tests/api/test_tasks_listing.py`) |

**Measured trap fixed in the same item:** the Vite dev proxy used `changeOrigin: true`,
which rewrites `Host` to `127.0.0.1:8013` while the browser sends
`Origin: http://localhost:5174`. The API's CSRF guard requires them to match for
cookie-authenticated mutations, so every session-authenticated POST from the dev UI was a
403. `changeOrigin: false` preserves the browser's `Host` and the same request succeeds
(201).

### Deliberate non-goals for P0.3

- No real page content (P1+); placeholders name their plan item.
- No dedicated serving-pin API: the pill reads the registry `production` alias (the record
  a serving host serves by default) until P6.2's pin card defines its storage.
- Toast auto-dismiss timers (manual dismiss + clear-all only).

### Honest gaps

- `/api/tasks` refreshes every 15 s; a page that registers a new task should
  `invalidateQueries(["tasks"])` for immediate visibility (planned in P1.2).
- The sign-in bootstrap text has no `python -m api.auth` CLI to point at — `api/auth.py`
  has no `__main__` — so it documents the environment-variable bootstrap only.
- Identity menu is a native `<details>` element; no focus-trap/escape handling beyond
  browser defaults.

## P1 — Dashboard & 1. Data stage

### Why

Phase 0 shipped the shell and typed client without real page content. P1 ports SKSurrogate's
plaintext data-registration, EDA and transformation workflow, plus the two analysis pages
(feature analysis and experiment design), and adds the FHE-readiness advisories the plan
requires (calibration split, outlier clipping, encoding width). Every route in this phase is
**client-side / plaintext**: no circuit is compiled and no plaintext row is sent to a serving
runtime.

### Decisions

- **Label encoding is an immutable transform, not an upload-time rewrite.** The upload
  endpoint keeps its existing contract; `POST /api/datasets/{task}/encode-target` writes a new
  partition whose target column is integer-encoded (`binary` requires exactly two labels;
  `ordinal` maps sorted labels to `0..k-1`) and records the mapping in the new partition's
  lineage. The source partition and its text labels stay untouched. This matches the
  immutable-partition rule the other transforms follow and gives the Hummingbird path an
  integer target.
- **PII scan reuses the library helper.** `GET /api/datasets/{task}/{partition}/sensitive-scan`
  wraps `SKSurrogate.monitoring.sensitive_feature_report`: column-name hints plus bounded
  value-pattern counts (email / SSN / phone) over the first `max_scan_rows` rows. Counts and
  column names only — never cell values — so the response is safe to render.
- **Existing preprocessing helpers are exposed, not reimplemented.**
  `GET .../encoding-preview` fits the real `FoldLocalDataPreprocessor` on a bounded sample and
  flags columns whose one-hot width widens the circuit input; `GET .../duplicates` wraps
  `duplicate_analysis` and writes nothing. The Transform tab highlights both for FHE.
- **EDA tiers follow the Open tabs.** Overview / Distributions / Relationships request tier 1;
  Quality & missingness tier 2; Stability & drift tier 3. The payload's own `tiers_run` is
  displayed so a reader sees which blocks actually ran.
- **Sensitivity is a job over numeric partition columns.** New `api/routers/sensitivity.py`
  wraps `SKSurrogate.SensAprx` (sobol / morris / delta-mmnt, `num_smpl` capped) as a
  background job; `correlation-threshold` and `correlation-matrix` wrap `CorrelationThreshold`
  and Pearson correlation synchronously. Non-numeric features are excluded and named; a
  non-numeric target is a 422 that points at `encode-target`. Features are capped at 50.
- **Dashboard pins are registry production aliases.** The top-bar pill already reads
  `aliases.production`; the Dashboard lists those across `/api/tasks` and states that the
  dedicated pin store arrives with P6.2. Compiled-bundle count comes from `GET /api/registry`
  (`RuntimePool.models()`); job counts come from `GET /api/jobs`.
- **Shared page primitives** (`Card`, `Stat`, `Table`, `Tabs`, `KeyValues`, `StatusBadge`,
  `fmtNum`, `fmtSci`, `downloadBlob`) were added to `components/ui.tsx` with matching CSS.
- **Experiment Design stays external and manual.** Variables → Latin-hypercube plan (CSV
  download) → GP-LCB next point from pasted observations (≥ 2 rows, scalar minimised). Observed
  numeric ranges from the train partition are an editable prefill, not extrapolation limits.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| `npm run build` | passes; new chunks: `Dashboard` 11.20 kB (4.35 gzip), `Datasets` 13.68 kB (4.76), `Preprocessing` 26.53 kB (7.60), `FeatureAnalysis` 9.28 kB (3.22), `Design` 9.46 kB (3.48); CSS 10.24 kB (2.77 gzip) |
| `npm run test` | 5 files, 48 tests pass (page interaction tests are P8.1) |
| `npm run lint` | exit 0 (warnings only: fast-refresh context exports, set-state-in-effect on task/partition default selection) |
| Python fast tier | **367 tests** pass; +11 new (`test_dataset_inspection.py` 7, `test_feature_analysis.py` 4) from the 356 baseline |
| `ruff check .` | clean |
| Live pages (Vite :5174 → API :8013, task `demo-p1` with 80 rows) | Dashboard, Datasets, all six Preprocessing tabs, Feature Analysis, Design render with **0 error notes** |
| Live Datasets | preview 80 rows / 6 columns; PII scan reports `email` name+email pattern count (`email×80`); calibration indicator reports "no dedicated calibration partition" |
| Live Preprocessing | encoding preview reports 4 input features → 7 model features (city one-hot) and the FHE width advisory; duplicate analysis renders; clip materialise created `train-clipped` (201) |
| Live Feature Analysis | correlation matrix 3×3 (city/email excluded); pruning drops `x2`; Sobol job completed with weights for `x1/x2/x3` (3 features, 2 excluded) |
| Live Design | 10-point Latin-hypercube plan + GP-LCB candidate from 3 pasted observations (Matern ν=2.5, minimise) |

### Deliberate non-goals for P1

- No page-level component tests or E2E browser tests (P8.1/P8.2).
- No charts in the EDA tabs — tables carry the measured values (Recharts is used by the Pareto
  and diagnostic pages in later phases).
- No categorical factors, constraints or multi-objective Experiment Design.
- No persistent gate-event log: gate evaluation is synchronous on the Quality Gates page, so
  the Dashboard's "Recent compilation & gate events" card shows search/compilation jobs and
  says gate events are not persisted.
- No dedicated serving-pin storage (P6.2).

### Honest gaps

- Sensitivity over a partition requires a numeric target; a text label must be encoded via
  `POST /api/datasets/{task}/encode-target` first (the UI shows the 422 reason).
- The Distributions tab reads the tier-1 missingness summaries rather than a separate
  distribution block; richer per-column shape statistics stay in the EDA payload/report.
- PII scanning is pattern-based and advisory, not identity verification, and scans only the
  first `max_scan_rows` rows.
- Fingerprints shown are the partition `sha256` digest; the old `fingerprint` key is read as a
  fallback for older records.

## P2 — FHE-aware Experiments

### Why

The Experiments page is where a user turns data into a ranked candidate. P2 exposes the
FHE-specific decisions (estimator allow-list, search strategy, `n_bits`/error/rounding/tree
bounds, circuit budgets) and renders the ranking with the numbers the plan requires: clear
vs simulated score, delta, bit-width and overflow counts. Every score in this phase is a
**simulated** circuit score (`fhe="simulate"`) or an explicitly labelled plaintext screen;
no encrypted execution is claimed.

### Decisions

- **API schema extended with real strategy fields.** `ExperimentRequest` gained
  `strategy ∈ {surrogate, eoa, single}`, `max_generations` and `surrogate_itrs`.
  - `surrogate` (default): `FHESurrogateSearch` over the FHE parameter space (existing path),
    with `surrogate_itrs` overriding `max_iter`.
  - `single`: collapses `n_bits`, `max_depth`, `n_estimators` to their upper bounds and runs
    one CV-scored, refitted candidate, so the result shape is identical.
  - `eoa`: `FHEAML` evolutionary structure search (plaintext CV screen, as `FHEAML` documents)
    followed by a `to_split_pipeline` conversion, compile and `fhe="simulate"` rescore of the
    winner. `num_parents` is bounded by the admissible population (one transformer + terminal).
    EOA rows carry `stage="structure_screen"` vs `"fhe_rescore"` and the leaderboard note says
    the screen was plaintext.
  - `p_error` + `global_p_error` together are refused (Concrete refuses the pair); unknown
    strategies fail with 422.
- **Per-candidate telemetry without guessing.** `FHESurrogateSearch.fit` attaches an internal
  callback for the duration of the fit; `SurrogateRandomCV` notifies it right after a
  candidate's folds are scored, so the observer drains the new `FHEObjective.trial_log`
  entries and aggregates them per candidate (`fhe_trials_`). `cv_score` is only reported when
  every fold was admissible; rejected folds are reported as overflow / compile-failure /
  violation counts. The audit block exposes `candidate_trials` and the leaderboard route
  returns `candidates` (one row per trial, `is_best` on the refit winner).
- **Fixed a measured `max_depth` / `n_estimators` wiring bug.** The old `run_search` sent a bare
  `"max_depth"` key to the search, which `FHESurrogateSearch` rejects (`Unknown search
  parameter 'max_depth' for FHEScoringPipeline`; measured). The search now discovers the
  terminal's full `pipeline__…__max_depth` / `__n_estimators` parameter names via
  `get_params(deep=True)` and searches those; `DecisionTreeClassifier` now really samples the
  `fhe_search_space.max_depth` bounds.
- **Pareto and ranking in the UI.** Recharts scatter plots simulated CV score against max
  integer bit-width or the simulated latency proxy (switchable); Pareto-optimal points are
  computed client-side (maximise score, minimise cost). The table shows the
  `Client preprocessor | FHE estimator` summary, CV simulated score, clear/simulated/Δ on the
  refitted best row, max bit-width, overflow/rejected-fold counts and violations.
- **Tune / Promote to Bundle are real actions.** Tune prefills the form with the candidate's
  sampled bit-width, error rate, depth/trees and switches to the single-pipeline strategy.
  Promote to Bundle submits `POST /api/bundles/{task}/{version}/compile` with the candidate's
  fixed FHE parameters (auto `ui-<job>-t<trial>-…` version) and shows the compile job id.
- **P2.1 advisory banner** renders `messages` and `fhe` from `GET /api/datasets/{task}/preflight`
  above the form with the `blocking: false` badge; submission is never disabled by it.
- **Hidden-tab polling fix (measured).** Job polling stalls when the browser tab is hidden
  unless `refetchIntervalInBackground: true` is set — the UI showed `running` for a job that
  had completed in 2 s. Set on the Experiments and Feature Analysis job polls.
- **CV `evaluation_mode` is locked to `simulate`** in the form (shown as a badge); the schema
  still accepts `clear` for API callers measuring a plaintext baseline.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **372 tests** pass (+5: `test_experiments.py` 4 new, `test_search.py` 1 new) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `Experiments` chunk 443.32 kB (125.47 kB gzip) — Recharts is bundled in the page chunk; shared JS 323.43 kB |
| `npm run lint` | exit 0 (existing warnings only) |
| Live preflight (task `demo-p2`, outlier `f0=500`) | banner shows `small_effective_sample`, `skewed_features`, `extreme_outliers_vs_quantisation` and `no_calibration_partition`, badge `advisory · blocking: false`; 0 error notes |
| Live single-pipeline run via UI | job completed in 2.0 s; candidate `n_bits=4`, CV simulated 0.8333, refit clear 0.7167 / simulated 0.7167, Δ 0, max bit-width 8, 0 overflow; chart rendered (3 Recharts SVG surfaces) |
| Live Promote to Bundle | compile job submitted (`POST /api/bundles/.../compile`, version `ui-e35fc0-t0-b4-…`); no error note |
| Live Tune | form switched to Optimize Single Pipeline and `n_bits` min=max=4 |
| Live EOA run via UI | completed; leaderboard `strategy=eoa`; table shows 2 plaintext structure-screen rows plus the FHE-rescored winner (max bit-width 8); 0 error notes |

### Deliberate non-goals for P2

- No calibration/compile modal, bundle inspector or serving-pin UI (P3/P6); Promote to Bundle
  uses an auto version and a flat submission.
- No weighted multi-objective scalarisation beyond the existing bit-width/latency budgets.
- No encrypted execution scores: those belong to the Release gates (P5).

### Honest gaps

- EOA screens structures in plaintext (by design of `FHEAML`); only the winner is FHE-scored,
  so its Pareto chart has no point (the winner has refit scores, not a CV `cv_score`). The chart
  says so rather than mixing the two claims.
- Clear score, simulated refit score and Δ exist only on the refitted best candidate; other
  candidates show their simulated CV score because the search discards fitted non-winners.
- EOA ignores `rounding_threshold_bits` in the rescore and searches `n_bits`/depth/trees at
  structure level; EOA is slower than the surrogate search by construction.
- `max_depth`/`n_estimators` bounds apply only to terminals that declare those parameters
  (trees, ensembles); other estimators ignore them.
- `surrogate_itrs` and `search.max_iter` both exist; the UI sends the same value for both so
  they cannot disagree, but API callers can send both.

## P3 — Model Bundles, Calibration & Compilation

### Why

An experiment candidate is not deployable until it is a split bundle: client preprocessor,
compiled server circuit, schema-v2 manifest with per-artifact digests, and a bundle that can be
inspected and verified. P3 makes that lifecycle visible: one table for registered bundles and
in-flight/failed compile jobs, one drawer for the calibration → compile → verify stage, and one
inspector that shows the split boundary, the artifacts and their checksums, and the lineage.

### Decisions

- **Bundles table is one request.** `GET /api/bundles/{task}` now enriches each row with the
  manifest's decision fields (`metrics`, FHE subset, artifacts, known gaps, creator timestamp)
  and returns the registry's `aliases` and `named_aliases`. A broken bundle is a row with
  `integrity_error`, never a 500. Registered rows show alias badges (`latest`, lifecycle states,
  named aliases), state, target architecture with a host-mismatch warning, max bit-width and the
  simulated score with `metrics_mode`.
- **Compile jobs fill the status column.** `fhe_compile` jobs from `GET /api/jobs` are merged
  in by version when that version is not yet registered: `queued`/`running` → `compiling`,
  other non-completed states or `passed: false` → `failed`; job rows link to the job tracker and
  show the failure message. This is how `uncompiled | compiling | compiled | failed` is honestly
  represented even though the registry only stores compiled bundles.
- **Train Baseline is a real endpoint.** `POST /api/bundles/{task}/baseline` fits one fixed
  `SplitFHEPipeline` (strategy `single`, fixed `n_bits`, no search), compiles it with the same
  calibration → compile → verify stage and registers it as a candidate. Version defaults to
  `baseline-<estimator>-b<n_bits>-<stamp>-<hex4>`, or an explicit version is accepted (409/422
  refusals for taken version, invalid spec, unusable dataset happen before a job starts). The
  drawer exposes estimator, client step, partitions, `n_bits`, error mode/rate,
  `rounding_threshold_bits` (adapter only), `n_verify_samples`, `verify_execute`, optional version.
- **Calibrate & Compile drawer prefills from the bundle manifest.** Opening it from a row reads
  `GET .../manifest` and prefills estimator, client step, partitions, `n_bits` (max bound),
  error mode/rate, rounding bits, `random_state` and `model_params`. Fields not in the plan stay
  explicit: `ciphertext_format` offers `concrete` and `tfhe-rs` (with the measured note that
  `tfhe-rs` is refused with `X-Reason: unsupported-ciphertext-format` before a job); `via_mlir`
  is shown checked/disabled because concrete-ml already saves via MLIR and the API only records
  it; `rust_export` and `verify_execute` are real toggles. A required new version name prevents
  overwriting an existing bundle. The submission is tracked live via
  `GET /api/bundles/{task}/compile/{job_id}` with background polling, and the job card reports
  passed/failed, target, verified flag and simulated accuracy.
- **Inspector is evidence-first.** It shows the two-box split diagram (`Client Side (Plaintext)`
  steps → `Encrypt ▸` → `Server Side (FHE Circuit): Quantized <estimator>` with `n_bits`; note
  that features and the private key stay on the client), a per-artifact table with role, size,
  full SHA-256 and a download button for the three direct files (`client.zip`,
  `preprocessor.joblib`, `server.zip`; other records are downloadable through the full bundle),
  a fail-closed **Verify Integrity** button (`POST .../verify`), lineage from `run-config` and
  downloadable `run-config.json` / `report.md` plus an inline report preview. The client-package
  download still deliberately excludes `server.zip`.
- **Direct artifact downloads added.** `GET .../download/{artifact}` now also accepts the exact
  names `client.zip`, `preprocessor.joblib`, `server.zip` (in addition to `client`/`server`/
  `preprocessor`/`all`) so each manifest row's checksum can be checked against the exact file it
  names. A test pins the hash equality.
- **Encrypted claims stay out of P3.** The table and inspector show simulated scores and the
  manifest's `metrics_mode`; `verify_execute` is opt-in per compilation and its encrypted result
  is reported by the job/report, not silently turned into a headline score.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **375 tests** pass (+3: bundle list decision fields, baseline compile + refusals, direct artifact digest) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `Bundles` chunk 33.62 kB (9.22 kB gzip); shared JS 323.47 kB |
| `npm run lint` | exit 0 |
| Live baseline (task `demo-p3`, DecisionTreeClassifier, b=4, auto version) | job `040dfff9…` completed in **2.5 s**; bundle `baseline-decisiontreeclassifier-b4-20261222170302-bd50`; `passed: true`, `verified: true`, simulated accuracy 1, max bit-width 6; table row shows `candidate`, `latest`, `compiled`, `linux/x86_64 · cpu` |
| Live inspector | split diagram renders (2 boxes), artifact table shows 4 records (`preprocessor.joblib` 946 B, `quantized_model.joblib` 11.0 kB, `client.zip` 4.8 kB, `server.zip` 3.3 kB), Verify Integrity returned a manifest digest; `report.md` preview rendered; 0 error notes |
| Live Calibrate & Compile | prefill from manifest was exact (estimator, partitions, bits 4, calibration); `tfhe-rs` was refused inline with the API's 422 message before any job; compiling `v2-ui` completed in **2.5 s** with `verified: true` and the table gained the second row with the `latest` alias moving to it |
| Display trap caught live | the manifest's `fhe.n_bits` is a dict (`{op_inputs: 4, op_leaves: 4}`), not a number; the diagram now formats it as `op_inputs=4, op_leaves=4` instead of `[object Object]` |

### Deliberate non-goals for P3

- No promotion, rollback, lifecycle visualizer or architecture-blocked promotion (P5; the
  table only warns about a host mismatch).
- No evaluation scores beyond the manifest's simulated metric and no explainability (P4).
- No hybrid-bundle UI: this page is the single-terminal `.hebundle` registry view.

### Honest gaps

- A failed compile job appears as a row only while its version is unregistered; there is no
  persisted failed-bundle record (a failed compile writes no bundle directory).
- `via_mlir` is recorded, not toggled: concrete-ml 1.9 already saves via MLIR.
- The inspector's `report.md` preview is a plain monospace block, not a rendered Markdown view.
- Download buttons use the browser's download mechanism; the live check verified the endpoint
  digests in tests and the UI rendered without error, not a saved file dialog.

## P4 — Simulation-Backed Evaluation & Explainability

### Why

FHE diagnostics must be attached to the circuit a client would actually call, not to a
float model that is never deployed. Every number in P4 comes from `fhe="simulate"` (the
compiled circuit replayed in the Virtual Library), and every response states that the
circuit was recompiled for the request (`circuit_provenance.recompiled: true`) because a
compiled `concrete.fhe.Circuit` cannot be pickled across the subprocess hop.

### Decisions

- **Evaluation page (`webui/src/pages/Evaluation.tsx`).** A prominent banner states the
  simulation boundary verbatim; all four cards inherit it.
  - *Metric comparison across versions*: tabs over manifest metrics (simulated score, clear
    score, clear→simulated Δ, max bit-width, PBS count) with a Recharts bar chart and a table
    labelled "manifest metrics recorded at compile time, not a fresh evaluation".
  - *Clear-vs-FHE Fidelity*: form (version, partition, `n_bins`) posts
    `POST /api/evaluation/{task}/{version}/fidelity`; renders agreement / MAE·RMSE·max |Δ|,
    ECE drift, circuit counters (bit-width, PBS, key switches, complexity), the calibration
    inputset, the reference representation (`float (unquantised, quantised input features)`),
    plus the report's own limitations and "not applicable by design" lists. The recompiled
    provenance warning is shown above the numbers.
  - *Paired comparison*: version A/B and partition post `POST /api/evaluation/{task}/compare`;
    table shows both metrics and circuit complexity on the same rows, decision agreement and
    simulated accuracy Δ, with a collapsible provenance dump.
  - *Nested CV*: estimator, partition, `outer_splits`, `inner_splits`, `n_bits` bounds,
    `calibration_fraction`, `random_state`, `scoring` post the synchronous
    `POST /api/evaluation/{task}/nested-cv`; renders mean/std, an across-fold 95% CI
    (±1.96·SEM, labelled as a normal approximation because this pin has no repeated-CV
    endpoint), fold-score line chart, and a per-fold table (best params, per-candidate inner
    scores, outer score, train/test rows, failed trials). The response's own
    nondeterminism warning is displayed.
- **Explain page (`webui/src/pages/Explain.tsx`).** A shared working-set card chooses the
  bundle version and partition for all cards.
  - *Global explanations*: form (`n_repeats`, `max_rows`, `grid_resolution`, `bins`, optional
    PDP/ALE feature lists) posts `POST /api/explain/{task}/{version}/global`; renders a
    horizontal permutation-importance bar chart + table (mean, std, per-repeat samples),
    PDP line charts per feature, and ALE line charts per feature with populated-bin counts.
  - *Sensitivity*: method (`sobol`/`morris`/`delta`), `samples`, `max_rows`, optional features
    post `.../sensitivity`; renders a bar chart of the first index column, a generic
    feature×index-column table (whatever keys the method returns: S1/ST/S1_conf/ST_conf …),
    evaluation count and the estimator notes (including the local δ/`np.trapezoid` note).
  - *Report generator*: form for title, importance toggle, sensitivity, PDP/ALE features and
    budgets, `local_rows`, `max_rows`, `pdf` posts `POST /api/reports/{task}/explain` (202),
    polls `GET /api/reports/{task}/{jobId}` with background polling, and on completion offers
    `report.md`, `results.json`, `report.tex`, `report.zip` (and `report.pdf` when requested)
    plus the limitations list and an inline `report.md` preview fetched through the download
    route. The preview carries the FHE configuration section (n_bits, p_error) and the
    simulation scope.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **375 tests** pass (P4 added no backend routes; existing evaluation/explain/report tests remain green) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `Evaluation` 20.79 kB (6.31 kB gzip), `Explain` 20.36 kB (5.68 kB gzip); Recharts code-split into `BarChart` 45.82 kB and `CartesianChart` 398.50 kB (112.62 kB gzip), shared index 323.64 kB (103.12 kB gzip) |
| `npm run lint` | exit 0 |
| Live Evaluation (task `demo-p3`, 2 DecisionTree bundles) | metric chart + table: simulated 1/1, clear 1/1, bit-width 6/6, PBS **113 vs 120**; fidelity on `train`: `recompiled=true`, reference `float (unquantised, quantised input features)`, agreement **100% (0/60)**, ECE drift 0, bit-width 6 / PBS **113**, key switches 113, complexity 5120813054, calibration inputset 60 rows, limitations rendered; paired compare: 60 rows, agreement 100%, Δ 0, PBS 113 vs 120, n_bits `{op_inputs:4, op_leaves:4}`; nested CV DecisionTree 3×3, n_bits 4: mean **0.75**, std 0.05, 95% CI **[0.6934, 0.8066]**, **12 compilations** in **10.0 s**, fold table shows inner scores and rows 40/20 |
| Live Explain (task `demo-p3`, baseline bundle, `train`) | global: baseline score 1, 60 rows, 4 features, importance x1 0.3433±0.0224, x2 0.2900, x3 0.2033, x0 0; 2 PDP + 2 ALE charts (5 Recharts surfaces total), ALE bins min 3 / max 3; Sobol 64 samples → **384 simulated evaluations**, columns S1/ST/S1_conf/ST_conf (x2 ST 0.7507, x1 ST 0.4692); report job `d5c58e3a…` completed, four download buttons rendered, preview 6305 chars contains `n_bits`, `p_error` and `simulate`; 0 error notes |
| Display bug caught live | nested `inner_scores` is a **dict** (`candidate label → list of inner-fold scores`), not a list; the fold table now renders per-candidate scores and `n_train`/`n_test` |

### Deliberate non-goals for P4

- No local row-level explanations: the serving runtime excludes them by design (Phase 6
  policy), and the development endpoints here are global only.
- No encrypted (`fhe="execute"`) scores; that is the release gate's job (P5).
- No new backend routes or schema changes: the API already carried the evaluation, explain
  and report contracts; P4 wires them honestly and exposes the provenance warnings.

### Honest gaps

- Nested CV here is not repeated CV: the interval is computed across outer folds with a
  normal approximation, and the UI says so. A single run with a fixed `n_bits` range records
  `n_candidates` from the grid size; this UI exposes `n_bits_min/max` but not a custom
  `param_grid` editor.
- Explain diagnostics are synchronous HTTP requests that recompile the bundle per request;
  the UI shows a pending label/counter but has no cancel button. Expense is dominated by the
  number of simulated calls, not the model size.
- The report preview shows the Markdown as plain monospace text, not rendered HTML.
- PDF download depends on LuaLaTeX in the image; when absent the API returns 404 and the UI
  surfaces the download error rather than faking a file.

## P5 — Release Stage: Quality Gates & Architecture-Aware Registry

### Why

A compiled FHE `server.zip` is machine code for one `os`/`arch`/`device` triple, and a
simulated accuracy number is not a release claim by itself. P5 turns the release stage into
named verdicts (standard ML gates plus mandatory FHE gates) and makes lifecycle promotion
refuse a circuit that cannot execute on the serving host, offering the only honest remedy —
recompilation on that host from the saved quantised model.

### Decisions

- **Quality Gates (`webui/src/pages/QualityGates.tsx`).**
  - Bundle selector options are labelled `alias - version`, collecting lifecycle aliases
    (production, staging, …) and named aliases; a version with no alias falls back to its
    state so every option still names something.
  - Policy form: partition, optional `min_accuracy` (blank = no minimum),
    `max_accuracy_drop`, `min_label_agreement`, `max_bit_width`, opt-in
    `require_encrypted_sanity` with `encrypted_rows` and `encrypted_tolerance`.
  - Verdict card shows overall PASS/FAIL, mode (`simulate` vs `simulate+execute`), failed
    gate names, passed/skipped counts and the response note. The gate table has one row per
    gate with scope badge (FHE release / Standard ML), verdict badge (PASS / FAIL / SKIPPED),
    observed/policy/required/digest, and detail. `encrypted_sanity` skipped is rendered as
    SKIPPED, never PASS.
  - The circuit-provenance JSON is collapsible below the table; failed gates are named as `failed: bit_width`.
- **Registry & Deployment (`webui/src/pages/Registry.tsx`).**
  - Working version card compares the bundle's recorded target (`os`/`arch`/`device`) with
    the serving host; `MATCH`/`MISMATCH` with differing fields listed.
  - Lifecycle visualizer shows the five stages as clickable cards (count, alias pointer,
    which versions are in the stage) and a registered-versions table (state, aliases,
    target, estimator, created). Clicking a stage preselects it in the promote form.
  - Promote form records free-text approver names, enforces `required_approvals` unique
    approvers, and disables promotion to `production` on an architecture mismatch (with an
    explanation naming the Recompile remedy). `allow_cross_architecture` is an explicit
    record-only checkbox, disabled for production on a mismatch.
  - Architecture mismatch surfaces a **Recompile for Server Architecture** card:
    partition and optional `new_version` are posted to
    `POST /api/registry/{task}/{version}/recompile`; the result is a newly registered
    candidate version compiled on this host.
  - Named Aliases card: set/replace an alias and a table (alias, model version, state,
    created at/by) with delete; Rollback card: lifecycle state, optional explicit target
    (blank = previous promoted version) and current pointer; Audit History table (newest
    first) with columns Timestamp, Event, Alias, Version, From, To, Approver, Actor, Details.
- **Backend additions (`api/routers/registry.py`).**
  - `GET /api/registry/{task}` now also returns `audit`.
  - `PromoteRequest` accepts `approvers: list[str]` and `required_approvals: int = 0`;
    unique names are recorded with `record_approval` after a successful promotion; fewer
    than required refuses with 422 `reason="insufficient-approvals"`. Default 0 keeps the
    existing single-operator promotion path used by the API tests.
  - New endpoints: `POST /api/registry/{task}/rollback`, `POST /api/registry/{task}/aliases`,
    `DELETE /api/registry/{task}/aliases/{name}`.
  - Fixed `POST .../recompile`: the child-process body was a local function, which the spawn
    start method could not pickle (`AttributeError: Can't pickle local object
    'recompile.<locals>._job'`, HTTP 500). It is now top-level `_recompile_job`; also
    `HEModelBundle.recompile()` returns a fresh bundle, so the requested `new_version` is
    assigned to that result before `register()` (previously the source bundle's version was
    set and ignored, producing a random UUID version).
- **Types/client (`webui/src/api/types.ts`, `webui/src/api/registry.ts`).** Added
  `GateVerdict`/extended `GateEvaluation`, `RollbackRequest/Response`,
  `NamedAliasRequest`, `PromoteRequest.approvers/required_approvals`, `audit` on
  `RegistryTaskResponse`, and `rollbackVersion`/`setNamedAlias`/`deleteNamedAlias` clients.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **378 tests** pass (3 new: unique approvers + minimum refusal, rollback/alias audit events, recompile registers a host-targeted version) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `QualityGates` 9.52 kB (3.40 kB gzip), `Registry` 16.95 kB (5.17 kB gzip) |
| `npm run lint` | exit 0 |
| Live Quality Gates — default policy on `demo-p3` baseline, partition `train` | RELEASE **PASS**, mode `simulate`, **4 / 5** gates passed, 1 skipped; integrity digest `ee54ee57a83f4a51…`; bit-width observed 6 vs policy 32; label agreement 1 vs required 0.95; predictive drop 0.0000 vs allowed 0.0500; `encrypted_sanity` rendered **SKIPPED** with "skipped: encryption is a separate claim…" |
| Live Quality Gates — opt-in encrypted sanity (`encrypted_rows=1`) | RELEASE **PASS**, mode **`simulate+execute`**, **5 / 5** gates passed, 0 skipped; returned within a few poll intervals |
| Live Quality Gates — impossible policy (`max_bit_width=4`, `min_accuracy=0.999`) | RELEASE **FAIL**, `failed: bit_width`, gates passed 3 / 5, 1 skipped; two FAIL badges rendered (overall + named gate) |
| Live Registry — initial `demo-p3` | host `os=linux · arch=x86_64 · device=cpu` == bundle target — **MATCH**; 2 versions (`candidate`), 2 register rows in audit; no error notes |
| Live Registry — multi-approver promote | `alice, bob`, `required_approvals=2` → promoted v1 to `staging`, response `approvals recorded: 2 (alice, bob)`; `approval` audit events visible |
| Live Registry — named alias + rollback | alias `baseline → v2-ui` created (created by `anonymous`), table row shown and deleted; rollback `staging → v2-ui` moved the alias pointer, audit gained `rollback` event; version's own state stayed `candidate` |
| Live Registry — architecture guard | temporary target `arch=arm64` on `v2-ui`: UI showed **MISMATCH** (`differs on arch`), promote-to-production button disabled, Recompile card shown; after fixing `_recompile_job`, recompile produced `p5-recompiled` with target `arch=x86_64` and UI returned to **MATCH**; index target restored afterwards |
| Live bug caught | Recompile first returned HTTP 500 (`Can't pickle local object 'recompile.<locals>._job'`) and later ignored `new_version`; both fixed and covered by `test_recompile_registers_a_host_targeted_version` |

### Deliberate non-goals for P5

- No encrypted gate by default: `require_encrypted_sanity` is opt-in, and a skipped gate is
  displayed as SKIPPED, never as a passed gate.
- No automatic recompile-on-promote: the API's `promote` path still supports
  `allow_cross_architecture` as a record-only escape hatch, but the UI explicitly disables
  direct production promotion on a mismatch and requires the separate Recompile action.
- No deletion of registered versions or bundles from this page; alias deletion is offered
  because it only removes a pointer.

### Honest gaps

- Approver names are free-text identities, not verified principals; once authentication is
  enforced upstream they should be taken from the authenticated user rather than typed.
  `required_approvals` defaults to 0 in the API for backward compatibility; the form defaults
  to 1.
- The architecture guard compares the target recorded in the registry index against this
  host; if a bundle somehow lacks a target, the UI treats it as matching (`MATCH`) while the
  sub-label says "no target recorded".
- Rollback changes a lifecycle alias only; it does not rewrite the version's own `state`
  field. The response note says so.
- Recompile always needs a calibration partition present in the task's datasets and compiles
  in a child process; the UI does not show the newly created version's full metrics beyond
  simulated accuracy in the success line.

## P6 — Operate Stage: Evaluation Keys & Encrypted Inference

### Why

The serving plane is zero-trust: the client holds the private key and the plaintext, the
server receives only public evaluation keys and serialized ciphertexts, evaluates the circuit
and returns serialized ciphertext outputs. P6 makes that split operable from the UI — manage
public evaluation key bindings, declare the served model, obtain the client-only specs and a
runnable quickstart, and exercise `/predict-fhe` with real ciphertexts while surfacing the
execution headers and the limits of what the server can see.

### Decisions

- **Evaluation Keys (`webui/src/pages/EvaluationKeys.tsx`).**
  - Exact security notice: *"Private FHE keys are generated locally on your device and must
    never be uploaded. Only public Evaluation Keys are managed here."*
  - Upload card: selects the current task's model reference (lifecycle aliases such as
    `production`/`staging`/`latest`, named aliases, or an exact version), accepts a `.ek` /
    serialized key file, posts multipart via `uploadEvaluationKey`, and shows the returned
    `key_uid`, resolved `model_version`, architecture, format, size and timestamp.
  - Active keys table: `key_uid` (short id + copy), task, model version + alias resolution,
    format (`ciphertext_format` recorded at upload), size, created/expires timestamps, and a
    **Revoke / Delete** action with an empty-state after removal. Counts, bound-to-this-task
    count, formats and total bytes are summarised above the table.
- **Encrypted Inference (`webui/src/pages/Inference.tsx`).**
  - **Serving Pin & reference**: a page-level reference selector (`production` alias or exact
    `model_version`, plus named aliases) feeds every card. Selecting an exact version enables
    **Pin `<version>` → production**, which writes through the registry
    (`POST /api/registry/{task}/{version}/promote {state: production}`) and invalidates both
    the registry query and the top-bar `Serving` pill query (`registry-task`). The card shows
    the production pin, resolved version, top-bar pill preview and a **pin history** table
    filtered from the registry audit to events touching the production alias.
  - **Client Specs & SDK Quickstart**: one-click `GET /api/models/{task}/{ref}/client-specs`
    archive download (plus direct `client.zip` / `preprocessor.joblib` buttons), and a copyable
    Python snippet built from the live API base, task and ref. The snippet uses the real SDK
    class `HEModelClient`: specs download → `generate_keys()` → upload public
    `evaluation_keys()` → row-by-row `client.predict(rows, send)` → optional
    `prepare_request`/`decrypt` for raw scores.
  - **Ciphertext Test Console**: multi-file `.bin` payload picker (one ciphertext per row), a
    registered `key_uid` selector with a binding/mismatch badge against the resolved version,
    and `POST /api/inference/{task}/{ref}/predict-fhe`. On success shows
    `X-FHE-Execution-Ms`, `X-Request-ID`, `X-Model-Version`, `X-HESurrogate-Rows`, encrypted
    result size, response headers, and a **Download encrypted result (.bin)** button; the UI
    states that it cannot decrypt and points to `HEModelClient.decrypt`.
  - **Client-side monitoring note**: explains why server-side live drift monitoring and
    automated encrypted retraining are omitted under FHE (`runtime/server/policy`) and shows
    the local `on_request` / `on_response` SDK hooks, including `hook_failures`.
- **Backend changes.**
  - `api/routers/keys.py::resolve_version` now resolves **lifecycle aliases** (`production`,
    `staging`, `latest`, …) after exact ids and named aliases. Previously `resolve_version`
    was the registry's exact/named-alias resolver only, so `GET /api/models/{task}/production/client-specs`
    returned 404 even after promoting to production (measured live). Exact ids still win.
  - `api/keystore.py::KeyRecord` gained an optional `ciphertext_format` field (default `None`
    for pre-existing metadata), populated at upload from the bundle manifest's
    `configuration.fhe.ciphertext_format`; upload and listing responses include it.
  - `webui/src/pages/Registry.tsx` now also invalidates `registry-task` after promotion so
    lifecycle changes update the top-bar pill without waiting for the 15 s poll.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **380 tests** pass (2 new: key upload records `ciphertext_format="concrete"`; lifecycle alias `production` resolves for client-specs + key upload) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `EvaluationKeys` 7.90 kB (3.04 kB gzip), `Inference` 16.73 kB (5.91 kB gzip) |
| `npm run lint` | exit 0 |
| Client preparation (real SDK, local) | `HEModelClient` keygen on 4-bit DecisionTree bundle: **1.57 s**, public evaluation key **50,385,816 bytes (48.05 MiB)**, one `prepare_request` payload **360 B** for a 4-feature row, client-specs archive **5.6 KiB** |
| Live Evaluation Keys | notice rendered; ref options included `staging → v2-ui`, `latest → p5-recompiled` and exact versions; upload of the generated `.ek` returned `key_uid 3d1c1e7148084c7ab18f999ed853c184` bound to `v2-ui`, format **concrete**, arch `x86_64`, 48.05 MiB; Active Keys table showed 1 row and totals; **Revoke / Delete** removed it and the empty state appeared; 0 error notes |
| Live Serving Pin | before pin: production unset, top-bar pill hidden; pinning `v2-ui` succeeded (`the recorded circuit matches this host's os/arch/device`), pin history showed 1 `promote` row `candidate → production`, and the top-bar pill read **`Serving v2-ui · demo-p3`**; 0 error notes |
| Live Client Specs | first click after pin hit the lifecycle-alias bug (404 for `production`); after fixing `resolve_version` the second click downloaded **`demo-p3-v2-ui-client-specs.zip` (5.6 KiB)**; snippet contained `HEModelClient`; 0 error notes |
| Live Ciphertext Console | selected real 360 B ciphertext and key bound to `demo-p3/v2-ui` (UI badge `matches reference`); `POST /api/inference/demo-p3/production/predict-fhe` returned **200**: `X-FHE-Execution-Ms = 2895.413 ms`, `X-Request-ID = 9dc4278a69e24514ada531459045bc2d`, `X-Model-Version = v2-ui`, `X-HESurrogate-Rows = 1`, encrypted result **32.3 KiB**; download button rendered; 0 error notes |

### Deliberate non-goals for P6

- The browser console never decrypts: decryption requires the private key and belongs to the
  client SDK. It uploads ciphertexts only and downloads ciphertexts only.
- No inline public-key upload in the console: the console selects a stored `key_uid`; the
  multipart `evaluation_keys` alternative remains available to API/SDK clients.
- No server-side live drift monitoring or automated encrypted retraining; the page explains
  the exclusion and points to local client hooks.

### Honest gaps

- Implementing P6 exposed a real gap: lifecycle aliases were not resolvable as serving refs.
  The API fix resolves them on every request; keys uploaded via an alias are still bound to
  the resolved version id, so repinning the alias does not silently rebind an existing key
  (the API returns 409 when the key's version differs from the resolved ref).
- The quickstart snippet is derived from the executed `docs/api-design.md` flow and updated
  with the live task/ref/API base, but it is not executed by the UI; the snippet uses
  `HEModelClient` (the actual SDK class name) rather than a nonexistent `HESurrogateClient`.
- Live encryption was exercised through the UI with a real key/payload (2.9 s circuit); the
  decrypted label was not checked in the browser console — that round-trip belongs to the
  `fhe_execute` tier-test (`test_round_trip_is_bit_exact_for_this_circuit`) and the client SDK.
- Serving pin writes the registry's `production` lifecycle alias (and the version's state)
  rather than a separate pin record; pin history is the filtered registry audit, so it shows
  promotions/approvals/rollbacks rather than a dedicated immutable pin log.

## P7 — System Stage (Jobs, Logs, Settings / Audit) & Research Projects

### Why

The control plane's observability and governance surfaces were still placeholders. P7 turns
them into working views over the real APIs: a live job tracker with cooperative controls and
trial telemetry, a cross-job log explorer with severity counts and detail drawers, the
browser/account/sharing/admin/audit settings surface, and research projects with an
append-only evidence trail and a cited draft synthesis.

### Decisions

- **Jobs (`webui/src/pages/Jobs.tsx`).**
  - Kind filter groups the runtime's actual kinds (`fhe_experiment`/`fhe_baseline` under
    "experiment / baseline", `fhe_compile` under compile, plus `nested_cv`,
    `explain_report`, `sensitivity`); status filter lists all job statuses.
  - Tracking opens the WebSocket `openJobStream` (status stream state badge) **and** a 2 s
    `getJob` poll for heartbeat/trial telemetry. Heartbeat stall warning: a running job whose
    `heartbeat_at` age exceeds 30 s shows a `stalled Ns` row badge and a page warning.
  - Controls: **Pause** (`stopJob(jobId,"pause")`, cooperative, keeps checkpoint), **Stop /
    Cancel** (`stopJob(jobId,"cancel")`), **Resume** (`resumeExperiment(task, jobId)` for
    experiment/baseline jobs in paused/failed/interrupted/timed-out states; the success line
    names the old job id from the mutation variables and the newly submitted job id).
  - Trial telemetry: from the job result's `audit.fhe` (`candidate_trials`, `per_trial`,
    `per_fold_telemetry.overflow_rejections`, max integer bit-width range) plus recent
    structured log lines carrying `trial`/`phase`/`score`; overflow rejections are surfaced
    as a stat and per-candidate badges.
- **Logs (`webui/src/pages/Logs.tsx`, backend `api/routers/logs.py`).**
  - New `GET /api/logs` global view over `api.logs.JobLogStore.query`: filters `job_id`,
    `task_name`, `kind`, `project_id`, `level`/`levels`, `query` (text), `limit`,
    `since_seq`. It derives visible task names through the task ACL and returns
    `counts_all` (counts across every severity under the non-severity filters) alongside the
    selected page's `counts`.
  - `project_id` resolves the project's evidence `refs.job_id` set first; a project without
    job references returns no log lines rather than falling back to all task jobs.
  - UI: severity chips with live counts from `counts_all`, "All levels" / "Warnings & above"
    shortcuts, job/task/project/text filters, limit, refresh-now, live-tail checkbox (2 s
    poll), newest-first table, and an **Entry detail** drawer showing metadata JSON plus any
    `detail`/traceback string.
- **Settings / Audit (`webui/src/pages/Settings.tsx`, backend sharing routes in
  `api/routers/tasks.py`).**
  - Browser API Base URL / API Key card (localStorage, effective base, auth posture,
    principal/session summary).
  - Password change card (current/new/confirm; explains shared-key/open-mode refusal).
  - User API keys: create with name (secret shown once + copy), list prefixes/last used,
    revoke.
  - Task sharing & ownership: new owner/admin endpoints `GET /api/tasks/{task}/shares`,
    `POST /api/tasks/{task}/shares` (`{username, role}`), `DELETE
    /api/tasks/{task}/shares/{user_id}`. UI table with role badges (viewer/editor/owner),
    grant/update form, remove, open-mode warning, and the last-owner guard (409). Grants are
    audited as `task.share` / `task.unshare`.
  - Admin user management: list users, create user (admin flag), toggle active/admin, reset
    password, revoke sessions (403 handled as an error note for non-admins).
  - Audit log table from `GET /api/auth/audit` with an **Alias** column, key-management
    events (`evaluation_key.upload/revoke`, `api_key.create/revoke`) and sharing/user events;
    details JSON excludes fields already shown. `evaluation_key.upload` audit records now
    include `alias` when the upload reference differed from the resolved version.
- **Projects (`webui/src/pages/Projects.tsx`).**
  - Create project (title, question, hypothesis, task link, decision criterion), project
    index, detail card with status visualizer, allowed next-status buttons (backend validates
    the transition), editable decision/notes and append-only evidence table with citation
    badges `[E#]`.
  - Related-artifacts card for the project task: dataset partitions, registered
    HEModelBundle versions (clear/simulated accuracy, agreement, bit-width, PBS), recent
    jobs; one-click **Attach** actions append evidence with exact refs (manifest digest,
    version, metrics, job_id, partition).
  - Optional **Draft Synthesis**: deterministic local Markdown built only from project
    fields, evidence entries and the computed artifacts on screen; cites `[E#]`/`[B#]`/
    `[D#]`/`[J#]`; copy/download `.md`. It explicitly states no LLM call was made.
- **Client API/types**: new `logs.ts` (`queryLogs`, `GlobalLogsResponse`/`GlobalLogQuery`),
  task-share clients in `tasks.ts` (`TaskSharesResponse`, `TaskShare`, `ShareGrantRequest`),
  silent options on `listJobs`/`getJob` for polling.

### Measured (2026-12-21)

| Check | Result |
| :--- | :--- |
| Python fast tier | **382 tests** pass (2 new: task sharing grant/role-change/last-owner 409/revoke; global log filter severity/text with `counts_all` and 422 unknown level) |
| `ruff check .` | clean |
| `npm run test` | 5 files, 48 tests pass |
| `npm run build` | passes; `Jobs` 14.41 kB (4.87 kB gzip), `Logs` 8.55 kB (3.06 kB gzip), `Settings` 16.87 kB (4.81 kB gzip), `Projects` 19.18 kB (5.66 kB gzip) |
| `npm run lint` | exit 0, no warnings in the four P7 pages |
| Live Jobs — list/filter | `demo-p3` showed 3 jobs (explain_report, 2 fhe_compile completed); kind filter `explain_report` → 1 row; 6 jobs after launching two experiments; 0 error notes |
| Live Jobs — tracker/telemetry | tracked explain_report via WebSocket (`stream: closed` once terminal); running experiment `b6b49fd8…` showed `stream: open`; completed experiment `641f0871…`: **4 candidate trials**, 4 evaluation-history rows, **max integer bit-width 6–6**, **8 folds scored**, **0 overflow rejections**, 0 compile failures |
| Live Jobs — pause/resume | paused `b6b49fd8…` (API + UI showed `paused`, heartbeat 22 s ago); **Resume** created new job `5443f18e…`; caught a display bug where the success line repeated the new id, fixed to use the mutation's old job id |
| Live Logs | 24 entries initially; chips `All levels (24)`, `Warnings & above (0)`, `DEBUG (0)`, `INFO (24)`, `WARNING (0)`, `ERROR (0)`, `CRITICAL (0)`; text filter `paused` → **1 row**; `Warnings & above` → 0 rows with empty message; detail drawer showed INFO, timestamp, `job b6b49fd8… · seq 5`, logger `hesurrogate.api`, task `demo-p3`, kind `fhe_experiment` and the paused message; live-tail badge `live tail · 2 s` toggled; 0 error notes |
| Live Settings — user/share/audit | created user `p7browser`; granted `editor` on `demo-p3`; audit table grew from 2 key events to **4**, newest rows `task.share` (`target_user: p7browser, role: editor, target_user_id: 1`) and `user.create`, with the Alias column present; existing key upload/revoke rows (50,385,816 B) rendered; 0 error notes |
| Live Projects | created project `0de217286380` on `demo-p3`; stats `2 partition(s) · 3 bundle(s) · 6 job(s)`; attached bundle evidence **E1** (manifest digest, metrics, bit-width 6, PBS 113) and job reference **E2**; status `proposed → under_investigation` with allowed next `supported / contradicted / inconclusive`; **Draft Synthesis** generated with citations `[E1]`, `[E2]` and labelled "no LLM call was made"; 0 error notes |

### Deliberate non-goals for P7

- No server-side log storage rewrite: `GET /api/logs` is a read-only query over the existing
  per-job JSONL/ring store; it never mutates entries.
- No client-side fake pause/resume: controls map directly to `POST /api/jobs/{id}/stop` and
  `POST /api/experiments/{task}/{id}/resume`; unavailable actions are disabled with a
  reason, and the backend refuses completed/ non-live jobs.
- No LLM synthesis endpoint: the plan's Draft Synthesis is optional; this implementation
  ships a deterministic, cited local draft instead of inventing facts or calling a model.

### Honest gaps

- Pause/Resume are domain-limited: only experiment/baseline kinds have saved requests and a
  resumable flag; resume re-submits a fresh job rather than continuing a dead process's
  checkpoint (the UI and API response say so).
- The live tracker combines WebSocket status frames with a 2 s record poll; WebSocket frames
  are sent on status change, so heartbeat/trial updates arrive through the poll while a job
  stays in the same status.
- The Logs project filter only sees jobs referenced by the project's evidence (`refs.job_id`);
  jobs on a project's task that were never attached show under the task filter, not the
  project filter.
- Settings' password change and API-key management are disabled for open-mode anonymous or
  shared-key principals (the API has no account to attach them to); admin toggles and
  session revocation were not live-exercised beyond user creation and sharing in the open
  scratch deployment.
- Audit "Alias" is populated when the event carries `alias` (new `evaluation_key.upload`
  records when the request used an alias); older events predate that field and render "—".
- Project task linkage is chosen at creation; there is no project-sharing UI (task sharing
  endpoints are implemented and tested; project ACL exists in the backend module but has no
  dedicated share routes in this pass).

## P8 — Testing, Accessibility & Docker Packaging

### Why

P0–P7 built the UI pages; P8 turns them into a gated product: component/integration tests in
the fast CI tier, one real browser walkthrough against a live control plane (including client
keygen and encrypted inference), and container packaging where `--profile dev` serves the
Vite dev server and `--profile prod` serves the compiled SPA from the runtime image.

### Decisions

- **Vitest + Testing Library (P8.1).** Three new page suites over mocked `../api` modules
  (same pattern as `src/layout/layout.test.tsx`):
  - `src/pages/Preprocessing.test.tsx` — URL-synced tabs: `?tab=quality` boots on the
    Quality tab and requests EDA tier 2; clicking Transform writes `?tab=transform`, mounts
    the transform panel only and fires no extra EDA call; an unknown tab falls back to
    Overview.
  - `src/pages/Experiments.test.tsx` — client-side FHE validation (`n_bits` ordering,
    `max_depth` bounds, rounding field disabled until a rounding-capable terminal, EOA
    exposing `max_generations`, `p_error`/`global_p_error` mutually exclusive), the submit
    payload (`evaluation_mode: "simulate"`), and the Pareto scatter split into
    `Pareto-optimal` and `Dominated` series across the bit-width/latency cost axis.
    Recharts' `ResponsiveContainer` is given a fixed frame in jsdom (otherwise it measures
    0×0) so the real `ScatterChart`/axes/legend render. Regression test pins the tree
    `n_bits` dict fix (see Measured).
  - `src/pages/Registry.test.tsx` — architecture-mismatch guard: MISMATCH tile and differing
    field, recompile card, production promotion disabled with the mismatch note, staging
    still promotable with unique approvers serialized (`alice, bob alice` → two names),
    recompile request payload, and the matching-target path with production enabled.
  - `.github/workflows/ci.yml` gains a `webui` job (`npm ci`, `npm run test`,
    `npm run build` = `tsc -b && vite build`, `npm run lint`).
- **Playwright (P8.2).** `webui/playwright.config.ts` starts both servers itself: uvicorn on
  :8013 with a fresh `webui/.e2e-api-home` (wiped at start) and the Vite dev server on :5174
  proxying `/api` to it. `e2e/fhe_workflow.spec.ts` drives the whole journey through the UI:
  upload `train` (120 rows) + `calibration` (40 rows) CSV → 2-generation EOA `DecisionTree`
  search at 4 bits → Promote to Bundle and wait for the compile job → Quality Gates with
  encrypted sanity (5/5, `simulate+execute`) → promote to production with 2 unique
  approvers (top-bar serving pill updates) → upload a client-generated evaluation key →
  run `/predict-fhe` from the ciphertext console with 2 payloads → download the encrypted
  result and decrypt it locally.
  - `e2e/helpers/client_artifacts.py` is the client side (run with the venv Python and
    `PYTHONPATH` stripped): downloads `client-specs`, keygens with `HEModelClient`,
    serializes the **public** evaluation key, encrypts two calibration rows and decrypts the
    console's response. The decrypt subcommand calls `generate_keys()` with `force=False`
    because concrete loads key material from the key cache lazily on keygen; a fresh process
    otherwise raises `AssertionError` in `Client.decrypt` ("keys not generated").
  - `package.json` adds `@playwright/test` and `test:e2e`; `tsconfig.node.json` type-checks
    the config and `e2e/**/*.ts`; browser-test outputs (`test-results/`,
    `playwright-report/`, `.e2e-api-home/`, `e2e/.artifacts/`) are git-ignored.
- **Docker (P8.3).** `docker/Dockerfile` adds a `webui` stage
  (`node:22-bookworm-slim`, `npm ci`, `npm run build`) and the runtime target copies
  `/webui/dist` to `/app/webui/dist`; `api/webui.py` already resolves that path under
  `WORKDIR /app`. `docker/docker-compose.yml` gains profiles: `tools` (the `hesurrogate`
  smoke and `hesurrogate-dev` test images, hidden so `up` never launches pytest),
  `dev` (`hesurrogate-api` + `webui-dev`: node container bind-mounting `../webui` with a
  named `node_modules` volume, `VITE_API_PROXY_TARGET=http://hesurrogate-api:8013`, Vite
  `--host 0.0.0.0` on :5174), and `prod` (`hesurrogate-api` alone, serving the compiled
  SPA on :8013). `hesurrogate-api` stays unprofiled so both profiles include it.
  `.dockerignore` excludes the UI build/test outputs.
- **Accessibility contract.** Component and E2E tests drive controls through semantic roles
  and labels (`getByRole`, `getByLabelText`, `tab`/`aria-selected`, labelled form fields,
  named buttons) rather than CSS selectors; no separate axe-core pass is wired (see gaps).
- **Bug found and fixed during P8.2 (commit `c617f69`).** For tree terminals concrete-ml
  reports candidate `n_bits` as `{"op_inputs": 4, "op_leaves": 4}`. The Experiments page
  passed that object as `fhe_search_space.n_bits_min/max`, so Promote to Bundle failed with
  HTTP 422 "Input should be a valid integer" for every tree estimator. `candidateNBits()`
  now collapses int / dict / array shapes to the widest integer width for Tune, Promote to
  Bundle and row state; the Bundles compile-drawer prefill uses the same collapse for
  `manifest.fhe.n_bits`; types reflect the union. This is why the P8.2 walkthrough uses a
  `DecisionTree` winner rather than only a linear model.

### Measured (2026-12-22)

| Check | Result |
| :--- | :--- |
| `npm run test` (Vitest) | **59 tests / 8 files** pass (was 48 / 5 before P8.1); 11 new component tests, 1 tree-`n_bits` regression included |
| `npm run build` / `npm run lint` | clean (`tsc -b && vite build`; oxlint exit 0, no warnings in new files) |
| `ruff check .` | clean (incl. `webui/e2e/helpers/client_artifacts.py`) |
| `npm run test:e2e` | **1 passed in 21.8 s** (test body **20.3 s**), real API on :8013 + Vite proxy on :5174 |
| E2E experiment | 2-generation EOA DecisionTree (4 bits) completed in **4.5 s**; 2 structure rows + 1 FHE-rescore winner (6-bit circuit, 15 PBS) |
| E2E compile / gates | compile job **2.5 s**, `passed: true`, 4-bit tree bundle; gates with encrypted sanity **3.4 s**, **5/5 PASS**, mode `simulate+execute` |
| E2E client/console | keygen **1.63 s**, public evaluation key **33,520,536 B**, payloads **360 B × 2**, encrypted result **66,137 B**, decrypted labels **`[0, 1]`** equal to the calibration reference |
| `docker compose --profile prod up` | `/api/ready` 200; `/` 200 (562 B, `<title>HESurrogate Control Plane</title>`); `/datasets` returns the same SPA index; JS asset 200; container uid **10001**, healthcheck **healthy**; image **3.72 GB** |
| `docker compose --profile dev up` | Vite **8.4.5** ready in **113 ms** (`npm ci`: 142 packages in 8 s); `/` 200 with `/@vite/client`; `/src/main.tsx` transformed 200; `/api/health` via the Vite proxy 200; HMR log `page reload src/main.tsx` after a source edit |
| Runtime image smoke | `docker run --rm hesurrogate:api` → `hesurrogate 0.1.0.dev0 ready`; `hesurrogate:dev-tools` target still builds |

### Deliberate non-goals for P8

- No mocked-API replacement for the browser test: the Playwright run uses the real control
  plane, real uvicorn subprocesses for compile/gates, and a real 4-bit DecisionTree circuit
  (keygen + encrypted inference), because the whole point is the HTTP/ciphertext boundary.
- No Playwright run in the fast CI tier: it keygens and executes a circuit, so it belongs to
  the Tier-2/nightly class even though the document is ~20 s; `ci.yml` adds only the Vitest
  job and `docker.yml` keeps building the runtime image (now including the Node stage).
- No runtime dependency on Node: the production image contains only `dist/`; Node exists
  solely in the build stage and in the `dev` compose profile.
- No new backend endpoints: P8 exercised the P0–P7 surface unchanged.

### Honest gaps

- **Automated accessibility audit not wired.** Semantic roles/labels are asserted in tests,
  but no axe-core/WCAG scan runs (contrast, landmark and ARIA-combination checks are
  unmeasured); this is the obvious follow-up if accessibility is a release criterion.
- **Playwright is not part of CI.** The E2E suite needs the 2.2 GB Python venv plus a
  Chromium download; it is documented and verified locally, not scheduled in GitHub Actions
  (adding it would make PRs download concrete-python/Chromium before the E2E gate).
- **Dev compose downloads `node:22-bookworm-slim` and runs `npm ci` at every start**; the
  node_modules named volume caches downloads but `npm ci` wipes/recreates it to keep
  lockfile fidelity, costing ~8 s per start.
- **No file-watching test in Docker beyond the measured Vite HMR log**; the healthcheck is
  the API's own `/api/ready`, and the dev container has no healthcheck of its own.
- **Prod image remains `linux/amd64` only** (upstream concrete-python aarch64 wheel gap
  documented in `docker/README.md`); the new Node build stage does not change that.
- **Plan title mentions accessibility**; what shipped is semantic-role testing plus the
  policy labels/aria attributes already in the pages, not a dedicated WCAG audit.

## P9 — Multi-dataset cohort EDA pages

Three lazy-loaded pages under the "1. Data" sidebar group expose the plaintext cohort-EDA
endpoints (`POST /api/datasets/{task}/compare`, `POST .../linkage`,
`GET .../cohort-report`):

- **Dataset Compare** (`/compare`, `webui/src/pages/Compare.tsx`): partition multi-select
  (default `train` + preferred `validation`/`val`/`calibration`/`test`, else the next
  partition), reference baseline, target override, correction/alpha/seed/row/column caps,
  joint/support toggles and permutation count. Renders overview (with flagged-pair
  major/medium count), schema (type mismatches, missingness, target composition and total
  variation, numeric FHE brackets with outside-reference share), marginal block (omnibus
  table, K×K flagged/significant matrix with tone shading, consolidated feature table,
  flagged pairs), joint block (correlation, energy/RBF-MMD, PERMANOVA, PCA), support table,
  provenance and claims/limitations. Table bodies are capped at 25 rows with a note.
- **Dataset Linkage** (`/linkage`, `webui/src/pages/Linkage.tsx`): left/right partition,
  `discover`/`exact` mode, optional candidate-column checkboxes, comma-separated composite
  keys, target override, numeric tolerance and bounded-example/bootstrap caps. Discover
  renders primary-key statistics per side, composite keys, inclusion dependencies and
  renamed-column proposals; exact additionally renders matched/unmatched stat tiles,
  cardinality/fan-out, conflict matrix with per-column examples, matched-vs-unmatched
  selection-bias cards (flagged features) and leakage flags. Fuzzy/probabilistic linkage is
  stated as unavailable.
- **Cohort Report** (`/cohort-report`, `webui/src/pages/CohortReport.tsx`): same dataset and
  analysis controls plus an optional linkage block (partition pair and optional keys,
  validating that keys are given as a pair). Generates the JSON payload (`fmt=json`), renders
  the Markdown in a scrollable `<pre>` with payload summary, downloads `.md` client-side
  from the generated Markdown, and downloads `.zip`/`.pdf` as blobs; LuaLaTeX 503 errors are
  surfaced inline and the PDF button shows a pending state.

Supporting modules: `webui/src/api/cohort.ts` (typed calls and report query serialization)
plus cohort interfaces in `api/types.ts`; `pages/cohortHelpers.ts` (partition loading,
defaults, formatting, key parsing, download/cell helpers); `pages/cohortShared.tsx`
(`PlaintextBanner`, `PartitionMultiSelect`, `FlagBadges`). Routes and sidebar entries added
in `App.tsx` and `layout/navigation.ts` (`GitCompare`, `ArrowLeftRight`, `FileText` icons).
All three pages use the task from the top-bar picker, show an `EmptyState` without a task,
and display a plaintext/no-FHE-claim banner.

### Tests

| File | Coverage |
| :--- | :--- |
| `src/api/cohort.test.ts` | Endpoint paths, task-name encoding, body pass-through, report query serialization for `json`/`md`/`zip`/`pdf` |
| `src/pages/Compare.test.tsx` | Empty state, default request body, joint/support toggles and rendered sections, reference/correction/seed propagation, <2-selection guard, API error |
| `src/pages/Linkage.test.tsx` | Discover rendering (keys, dependencies, renamed proposals), exact-mode key validation and composite-key parsing, column filter, join diagnostics (conflicts, examples, selection bias, leakage), API error |
| `src/pages/CohortReport.test.tsx` | Preview request and Markdown render, client-side `.md` download, paired-linkage-key validation with joint/support toggles, ZIP download, LuaLaTeX 503 inline error |

### Measured (2026-12-22)

| Check | Result |
| :--- | :--- |
| `npm run test` (Vitest) | **76 tests / 12 files** pass (was 59 / 8); 17 new tests across 4 files |
| `npm run build` / `npm run lint` | clean (`tsc -b && vite build`; oxlint exit 0, zero warnings) |
| Live API + built SPA smoke | uvicorn on `:8023` with a throwaway `HESURROGATE_API_HOME`, task `cohort-smoke` with 5 partitions (120×5 train/drifted/test + parent/child) and `api/webui.py` serving `webui/dist` |
| Compare live | Default selection switched to `train`+`drifted` with joint+support; marginal family 4, omnibus for `cat`/`x1` significant, matrix `2 / 2` on the drifted/train pair, joint+support sections rendered |
| Linkage live | `parent`→`child` exact join on `id`: 60 joined rows, 60/120 left matched, 1:1 fan-out, `status` 15/60 conflicts with 5 examples, left selection-bias feature `x` flagged (`psi_major`, `cliffs_delta_medium`), leakage flags rendered |
| Report live | Markdown preview rendered from JSON payload (`# Cohort EDA report — cohort-smoke`); `Download source .zip` produced `Downloaded cohort-cohort-smoke.zip`; no error note; zero window error/unhandledrejection events |
| Sidebar | "1. Data" group lists Dataset Compare, Dataset Linkage, Cohort Report directly after Datasets |

### Honest gaps (P9)

- **Markdown preview is raw text** in a `<pre>`; no Markdown renderer dependency was added.
- **No Playwright/E2E spec for the cohort pages**; the browser walkthrough above was a local
  smoke run, not a CI scenario. Component tests mock the API; the live smoke covered real
  requests, not automated assertions.
- **Downloads use current form parameters**, not the parameters of the last preview: if the
  user edits fields after previewing, `.zip`/`.pdf` reflect the edited values (the `.md`
  button downloads the previewed text).
- **Joint pairwise p-values are uncorrected** in the UI (the backend documents
  multiplicity families; the page shows the correction/family size and the caveats list).
- **Same-task cohorts only, exact linkage only**: cross-task dataset selection and
  fuzzy/probabilistic linkage are not offered.
- **No URL-synced state** for the cohort controls (unlike the Preprocessing tabs); refresh
  resets selections/options.
- **PDF remains a synchronous request**: a real cohort takes tens of seconds to compile with
  LuaLaTeX; the button shows a pending state but there is no job/progress stream.

## F6.4 — Federation page

A lazy-loaded page under the "2. Model" sidebar group (`/federation`,
`webui/src/pages/Federation.tsx`) over the federation API (`webui/src/api/federation.ts`, types
in `api/types.ts`):

- **Party imports**: `.modelcard` upload (multipart `file`), validation errors surfaced inline
  (422 detail from the restricted-archive validator), imports table with party id, family,
  schema SHA-256 (backend now returns `schema_sha256`), bytes, uploader and uploaded time, plus
  per-row include checkboxes for aggregation.
- **Aggregation form**: strategy selector (`mean` / `sample_weighted` / `forest_union`),
  per-party weight inputs for `sample_weighted`, DP toggle revealing ε/δ/clip norm inputs and
  an inline scope warning (one-shot Gaussian on released parameters only; not local DP/DP-SGD/
  DP trees/secure aggregation; refused with `forest_union`); client-side validation disables
  submit on fewer than two selected imports, non-positive weights, δ ≥ 0.1 or the blocked
  combination.
- **Aggregation drafts**: table with draft id, strategy, parties, bit width, DP badge
  (`DP: ε=…, δ=…` or `DP: none`), timestamp and Inspect. Inspect loads the draft's
  `federation.json` preview, key provenance (schema/preprocessor digests, policy, σ and
  achieved ε when DP is present, files) and the **Compile draft** card: version name defaults
  to `fed-<draft id>`, training/calibration partitions prefill from the draft, submit posts
  `federation_aggregation=<id>` to `POST /api/bundles/{task}/{version}/compile`, polls
  `/api/bundles/{task}/compile/{job_id}` until terminal, and links to Model Bundles and Jobs.
  No encryption runs in the browser.

### Tests and measured checks (2026-12-23)

| File | Coverage |
| :--- | :--- |
| `src/api/federation.test.ts` | multipart upload path/part, list/detail/delete, aggregate body pass-through |
| `src/pages/Federation.test.tsx` | empty state; imports table + validation error; DP body + inline warning; sample-weighted weights and `forest_union`+DP block; provenance inspection + DP badge; compile hand-off, polled status and links |

| Check | Result |
| :--- | :--- |
| `npm run test` (Vitest) | **86 tests / 14 files** pass (was 76 / 12); 10 new tests in 2 files |
| `npm run build` / `npm run lint` | clean (`tsc -b && vite build`; oxlint exit 0, zero warnings) |
| Backend pin | `tests/api/test_federation_imports.py` asserts `schema_sha256` from the import record |

### Honest gaps (F6.4)

- **No Playwright/E2E spec for `/federation`**; coverage is Vitest component tests with mocked
  API and the backend route tests. The preprocessor policy selector (`identity`/`fit`/
  `supplied`) is not exposed in the UI — the form submits `identity`, matching the default
  coordinator policy; operators needing `fit`/`supplied` use the API directly.
- **One compile job per inspected draft** is tracked at a time in page state; a page reload
  loses the job id (the Jobs page still shows it).

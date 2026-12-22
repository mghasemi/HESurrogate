import path from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig, devices } from "@playwright/test";

// P8.2 — end-to-end browser walkthrough against a live local API.
//
// Two servers are started for the run by Playwright itself:
//   1. the control plane on :8013 with a fresh, throwaway HESURROGATE_API_HOME
//      (webui/.e2e-api-home, wiped at start so task/registry state is deterministic),
//   2. the Vite dev server on :5174 proxying /api to :8013 (same setup the UI uses
//      during development, including changeOrigin:false for the CSRF guard).
//
// Run with `npm run test:e2e` from webui/. The journey keygens and executes a
// 4-bit DecisionTree circuit (Tier 2 behaviour), so it takes roughly 20-30 s.
const here = path.dirname(fileURLToPath(import.meta.url));
const repoRoot = path.resolve(here, "..");
const apiHome = path.join(here, ".e2e-api-home");
const python = path.join(repoRoot, ".venv", "bin", "python");
const apiPort = Number(process.env.HESURROGATE_E2E_API_PORT ?? 8013);
const webPort = Number(process.env.HESURROGATE_E2E_WEB_PORT ?? 5174);

export default defineConfig({
  testDir: "./e2e",
  testMatch: /.*\.spec\.ts/,
  timeout: 10 * 60_000,
  expect: { timeout: 30_000 },
  fullyParallel: false,
  workers: 1,
  retries: 0,
  reporter: [["list"]],
  outputDir: "test-results",
  use: {
    baseURL: `http://localhost:${webPort}`,
    trace: "retain-on-failure",
    screenshot: "only-on-failure",
  },
  projects: [{ name: "chromium", use: { ...devices["Desktop Chrome"] } }],
  webServer: [
    {
      command:
        `rm -rf ${JSON.stringify(apiHome)} && mkdir -p ${JSON.stringify(apiHome)} && ` +
        `env -u PYTHONPATH HESURROGATE_API_HOME=${JSON.stringify(apiHome)} ` +
        `${JSON.stringify(python)} -m uvicorn api.main:create_app --factory ` +
        `--host 127.0.0.1 --port ${apiPort}`,
      cwd: repoRoot,
      url: `http://127.0.0.1:${apiPort}/api/ready`,
      timeout: 120_000,
      reuseExistingServer: false,
    },
    {
      command: `npm run dev -- --port ${webPort}`,
      cwd: here,
      url: `http://localhost:${webPort}`,
      timeout: 120_000,
      reuseExistingServer: false,
      env: { VITE_API_PROXY_TARGET: `http://127.0.0.1:${apiPort}` },
    },
  ],
});

/**
 * P8.2 — full UI walkthrough against a live local API.
 *
 * Upload CSV (train + calibration) → run a 2-generation EOA FHE experiment →
 * promote/compile an HEModelBundle → evaluate Quality Gates (including the
 * encrypted sanity gate) → promote to production → upload a client-generated
 * evaluation key → drive the ciphertext console against /predict-fhe and decrypt
 * the returned ciphertext locally with the client SDK.
 *
 * The API is real (Playwright webServer starts uvicorn on :8013 with a fresh
 * state directory); only the client-side keygen/encryption/decryption runs
 * through e2e/helpers/client_artifacts.py using the repository venv.
 */

import { execFileSync } from "node:child_process";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

import { expect, test } from "@playwright/test";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const WEBUI_ROOT = path.resolve(HERE, "..");
const REPO_ROOT = path.resolve(WEBUI_ROOT, "..");
const PYTHON = path.join(REPO_ROOT, ".venv", "bin", "python");
const HELPER = path.join(HERE, "helpers", "client_artifacts.py");
const ARTIFACTS = path.join(HERE, ".artifacts");
const API = `http://127.0.0.1:${process.env.HESURROGATE_E2E_API_PORT ?? 8013}`;
const TASK = "e2e-fhe";
const FEATURES = ["f0", "f1", "f2", "f3"];

function seededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let t = state;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng: () => number): number {
  const u = Math.max(rng(), 1e-9);
  const v = rng();
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v);
}

function writeFixtures(): { train: string; calibration: string } {
  fs.rmSync(ARTIFACTS, { recursive: true, force: true });
  fs.mkdirSync(ARTIFACTS, { recursive: true });
  const rng = seededRandom(20261222);
  const rows: string[] = ["f0,f1,f2,f3,y"];
  for (let index = 0; index < 160; index += 1) {
    const label = index % 2;
    const sign = label === 0 ? -1 : 1;
    const f0 = sign * 2.0 + normal(rng) * 0.8;
    const f1 = -sign * 1.0 + normal(rng) * 0.9;
    const f2 = normal(rng) * 1.0;
    const f3 = sign * 0.6 + normal(rng) * 1.2;
    rows.push(
      [f0.toFixed(4), f1.toFixed(4), f2.toFixed(4), f3.toFixed(4), String(label)].join(","),
    );
  }
  const train = path.join(ARTIFACTS, "train.csv");
  const calibration = path.join(ARTIFACTS, "calibration.csv");
  fs.writeFileSync(train, `${rows.slice(0, 121).join("\n")}\n`, "utf8");
  fs.writeFileSync(
    calibration,
    `${[rows[0], ...rows.slice(121)].join("\n")}\n`,
    "utf8",
  );
  return { train, calibration };
}

function cleanEnv(): NodeJS.ProcessEnv {
  const env = { ...process.env };
  // The interactive shell leaks a Python 3.14 PYTHONPATH that shadows the venv.
  delete env.PYTHONPATH;
  return env;
}

function runClientHelper(args: string[], resultJson?: string): Record<string, unknown> {
  const command = [HELPER, ...args];
  if (resultJson) command.push("--result-json", resultJson);
  execFileSync(PYTHON, command, {
    cwd: REPO_ROOT,
    env: cleanEnv(),
    timeout: 180_000,
    stdio: "pipe",
  });
  if (!resultJson) return {};
  return JSON.parse(fs.readFileSync(resultJson, "utf8")) as Record<string, unknown>;
}

test("upload -> EOA search -> compile -> gates -> promote -> key upload -> /predict-fhe", async ({
  page,
  request,
}) => {
  const fixtures = writeFixtures();

  await page.addInitScript({
    content: `window.localStorage.setItem("hesurrogate_task", ${JSON.stringify(TASK)});`,
  });
  await page.goto("/");
  await expect(page.getByText("API online")).toBeVisible();

  // 1. Datasets — upload the train and calibration partitions through the UI.
  await page.goto("/datasets");
  await expect(page.getByRole("heading", { name: "Datasets" })).toBeVisible();
  await page.locator("#ds-partition-name").selectOption("train");
  await page.locator('.dropzone input[type="file"]').setInputFiles(fixtures.train);
  await page.locator("#ds-target").fill("y");
  await page.getByRole("button", { name: "Upload partition" }).click();
  await expect(page.getByText("Stored train — 120 rows")).toBeVisible();

  await page.locator("#ds-partition-name").selectOption("calibration");
  await page.locator('.dropzone input[type="file"]').setInputFiles(fixtures.calibration);
  await page.locator("#ds-target").fill("y");
  await page.getByRole("button", { name: "Upload partition" }).click();
  await expect(page.getByText("Stored calibration — 40 rows")).toBeVisible();
  await expect(page.getByText("Calibration partition")).toBeVisible();

  // 2. Experiments — 2-generation EOA search over a 4-bit DecisionTree.
  await page.goto("/experiments");
  await expect(page.getByRole("heading", { name: "Experiments" })).toBeVisible();
  await expect(
    page.locator('#ex-estimator option[value="DecisionTreeClassifier"]'),
  ).toHaveCount(1);
  await page.locator("#ex-estimator").selectOption("DecisionTreeClassifier");
  await page.getByRole("radio", { name: /EOA/ }).check();
  await page.locator("#ex-generations").fill("2");
  await page.locator("#ex-iters").fill("2");
  await page.locator("#ex-cv").fill("3");
  await page.locator("#ex-bits-min").fill("4");
  await page.locator("#ex-bits-max").fill("4");
  await page.locator("#ex-depth-min").fill("1");
  await page.locator("#ex-depth-max").fill("2");
  await page.getByRole("button", { name: "Run FHE search" }).click();

  const searchOutcome = page
    .getByText("Top pipelines")
    .or(page.locator(".error-note"))
    .first();
  await expect(searchOutcome).toBeVisible({ timeout: 180_000 });
  if ((await page.locator(".error-note").count()) > 0) {
    throw new Error(`experiment failed: ${await page.locator(".error-note").first().innerText()}`);
  }
  await expect(page.getByText("Top pipelines")).toBeVisible();
  await expect(page.getByText("Pareto frontier")).toBeVisible();
  await expect(page.getByText(/EOA screened pipeline structures/)).toBeVisible();

  // 3. Promote the FHE-rescored winner to a compiled bundle.
  const promote = page.locator('button:not([disabled])', { hasText: "Promote to Bundle" }).first();
  await expect(promote).toBeVisible();
  await promote.click();
  const compileOk = page.locator(".ok-text", { hasText: "Compilation job" });
  await expect(compileOk).toBeVisible();
  const compileText = await compileOk.innerText();
  const jobMatch = compileText.match(/Compilation job\s+(\S+)/);
  expect(jobMatch, compileText).toBeTruthy();
  const version = (await compileOk.locator(".mono-cell").innerText()).trim();
  expect(version).toMatch(/^ui-[0-9a-f]{6}-t.+-b4-/);

  const compileJobId = jobMatch![1];
  let compileRecord: Record<string, unknown> = {};
  for (let attempt = 0; attempt < 120; attempt += 1) {
    const response = await request.get(`${API}/api/jobs/${compileJobId}`);
    expect(response.ok()).toBe(true);
    compileRecord = (await response.json()) as Record<string, unknown>;
    const status = String(compileRecord.status ?? "");
    if (!["queued", "running"].includes(status)) break;
    await page.waitForTimeout(1000);
  }
  expect(compileRecord.status, JSON.stringify(compileRecord)).toBe("completed");
  const compileResult = (compileRecord.result ?? {}) as Record<string, unknown>;
  expect(compileResult.passed, JSON.stringify(compileResult)).toBe(true);
  expect(compileResult.version).toBe(version);

  await page.goto("/bundles");
  await expect(page.getByText(version).first()).toBeVisible();
  const bundleRow = page.locator("tr", { hasText: version }).first();
  await expect(bundleRow.getByText("compiled", { exact: true })).toBeVisible();

  // 4. Quality Gates — simulated gates plus the encrypted sanity gate.
  await page.goto("/quality-gates");
  await expect(page.getByRole("heading", { name: "Quality Gates" })).toBeVisible();
  await expect(page.locator(`#qg-bundle option[value="${version}"]`)).toHaveCount(1);
  await page.locator("#qg-bundle").selectOption(version);
  await page.locator("#qg-partition").fill("calibration");
  await page.getByLabel(/require encrypted sanity/).check();
  await page.locator("#qg-rows").fill("1");
  await page.getByRole("button", { name: "Evaluate gates" }).click();
  await expect(page.getByText("Overall verdict")).toBeVisible({ timeout: 180_000 });
  const releaseTile = page.locator(".stat-tile", { hasText: "Release" });
  await expect(releaseTile.getByText("PASS", { exact: true })).toBeVisible();
  const modeTile = page.locator(".stat-tile", { hasText: "Mode" });
  await expect(modeTile.getByText("simulate+execute", { exact: true })).toBeVisible();
  await expect(page.locator(".stat-tile", { hasText: "Gates passed" })).toContainText("5 / 5");
  await expect(
    page.getByRole("table").getByText("encrypted_sanity", { exact: true }),
  ).toBeVisible();

  // 5. Registry — promote the version to production with two unique approvers.
  await page.goto("/registry");
  await expect(page.getByRole("heading", { name: /Registry/ })).toBeVisible();
  await expect(page.locator(`#rg-version option[value="${version}"]`)).toHaveCount(1);
  await page.locator("#rg-version").selectOption(version);
  await page.locator("#rg-promote-state").selectOption("production");
  await page.locator("#rg-approvers").fill("e2e-alice, e2e-bob");
  await page.locator("#rg-required").fill("2");
  const promoteProduction = page.getByRole("button", {
    name: new RegExp(`Promote ${version} → production`),
  });
  await expect(promoteProduction).toBeEnabled();
  await promoteProduction.click();
  const promoted = page.locator(".ok-text", { hasText: `Promoted ${version}` });
  await expect(promoted).toBeVisible();
  await expect(promoted).toContainText("approvals recorded: 2");
  await expect(page.getByText(`Serving ${version} · ${TASK}`).first()).toBeVisible();

  // 6. Client-side keygen + encryption, then upload the public evaluation key.
  const clientDir = path.join(ARTIFACTS, "client");
  const prepared = runClientHelper(
    [
      "prepare",
      "--api",
      API,
      "--task",
      TASK,
      "--ref",
      "production",
      "--csv",
      fixtures.calibration,
      "--features",
      FEATURES.join(","),
      "--target",
      "y",
      "--rows",
      "2",
      "--out",
      clientDir,
    ],
    path.join(ARTIFACTS, "prepare.json"),
  );
  expect(prepared.n_rows).toBe(2);
  expect(prepared.model_version).toBe(version);
  expect(prepared.evaluation_key_bytes as number).toBeGreaterThan(1_000_000);

  await page.goto("/keys");
  await expect(page.getByRole("heading", { name: "Evaluation Keys" })).toBeVisible();
  await expect(page.locator('#ek-ref option[value="production"]')).toHaveCount(1);
  await page.locator("#ek-ref").selectOption("production");
  await page.locator("#ek-file").setInputFiles(String(prepared.evaluation_key_path));
  await page.getByRole("button", { name: "Upload evaluation key" }).click();
  const uploadOk = page.locator(".ok-text", { hasText: "Uploaded key" });
  await expect(uploadOk).toBeVisible({ timeout: 90_000 });
  const keyUid = (await uploadOk.locator(".mono-cell").first().innerText()).trim();
  expect(keyUid).toMatch(/^[0-9a-f]{16,}$/);
  await expect(page.locator("tr", { hasText: keyUid.slice(0, 14) })).toBeVisible();

  // 7. Encrypted Inference console — ciphertext payloads, /predict-fhe, decrypt locally.
  await page.goto("/inference");
  await expect(page.getByRole("heading", { name: "Encrypted Inference" })).toBeVisible();
  await expect(page.locator('#inf-ref option[value="production"]')).toHaveCount(1);
  await page.locator("#inf-ref").selectOption("production");
  await page.locator("#inf-payloads").setInputFiles((prepared.payload_paths as string[]) ?? []);
  await expect(page.locator(`#inf-key option[value="${keyUid}"]`)).toHaveCount(1);
  await page.locator("#inf-key").selectOption(keyUid);
  await expect(page.getByText("matches reference")).toBeVisible();
  await page.getByRole("button", { name: "Run predict-fhe" }).click();

  const executionTile = page.locator(".stat-tile", { hasText: "X-FHE-Execution-Ms" });
  await expect(executionTile).toBeVisible({ timeout: 180_000 });
  await expect(executionTile.locator(".stat-value")).toContainText("ms");
  const requestTile = page.locator(".stat-tile", { hasText: "X-Request-ID" });
  expect((await requestTile.locator(".stat-value").innerText()).trim()).not.toBe("");
  const rowsTile = page.locator(".stat-tile", { hasText: "X-HESurrogate-Rows" });
  await expect(rowsTile.locator(".stat-value")).toHaveText("2");

  const downloadPromise = page.waitForEvent("download");
  await page.getByRole("button", { name: /Download encrypted result/ }).click();
  const download = await downloadPromise;
  const resultPath = path.join(ARTIFACTS, "result.bin");
  await download.saveAs(resultPath);
  expect(fs.statSync(resultPath).size).toBeGreaterThan(0);

  const decrypted = runClientHelper(
    [
      "decrypt",
      "--specs-dir",
      String(prepared.specs_dir),
      "--keys-dir",
      String(prepared.keys_dir),
      "--result",
      resultPath,
      "--n-rows",
      "2",
    ],
    path.join(ARTIFACTS, "decrypt.json"),
  );
  expect(decrypted.n_rows).toBe(2);
  expect(decrypted.labels).toEqual(prepared.reference_labels);
});

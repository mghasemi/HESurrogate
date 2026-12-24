/**
 * Federation page (F6.4): imports table + validation error surfacing, aggregation form
 * (strategy, weights, DP toggle with ε/δ/clip and inline warning), aggregation drafts
 * with provenance + DP badge, and the compile hand-off link.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";

import * as api from "../api";
import type {
  FederationAggregationDetail,
  FederationAggregationSummary,
  FederationImportRecord,
} from "../api";
import { TaskProvider } from "../layout/tasks";
import Federation from "./Federation";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    aggregateFederation: vi.fn(),
    compileStatus: vi.fn(),
    compileVersion: vi.fn(),
    getFederationAggregation: vi.fn(),
    listFederationAggregations: vi.fn(),
    listFederationImports: vi.fn(),
    uploadModelCard: vi.fn(),
  };
});

const mocked = {
  aggregateFederation: vi.mocked(api.aggregateFederation),
  compileStatus: vi.mocked(api.compileStatus),
  compileVersion: vi.mocked(api.compileVersion),
  getFederationAggregation: vi.mocked(api.getFederationAggregation),
  listFederationAggregations: vi.mocked(api.listFederationAggregations),
  listFederationImports: vi.mocked(api.listFederationImports),
  uploadModelCard: vi.mocked(api.uploadModelCard),
};

const imports: FederationImportRecord[] = [
  {
    import_id: "imp-a",
    party_id: "party-a",
    family: "linear",
    schema_sha256: "abcdef1234567890abcdef",
    bytes: 2048,
    uploader: "alice",
    uploaded_at: "2026-12-23T01:00:00Z",
    preprocessor_sha256: "pp-a",
    n_features: 4,
  },
  {
    import_id: "imp-b",
    party_id: "party-b",
    family: "linear",
    schema_sha256: "abcdef1234567890abcdef",
    bytes: 4096,
    uploader: "bob",
    uploaded_at: "2026-12-23T02:00:00Z",
    preprocessor_sha256: "pp-a",
    n_features: 4,
  },
];

const aggregation: FederationAggregationSummary = {
  aggregation_id: "agg123456789",
  task_name: "toy",
  strategy: "mean",
  party_ids: ["party-a", "party-b"],
  n_parties: 2,
  schema_sha256: "schema-hash",
  preprocessor_sha256: "pp-a",
  preprocessor_policy: { kind: "identity" },
  dp: {
    epsilon: 1,
    delta: 1e-5,
    clip_norm: 1,
    sigma: 3.7306,
    check: { achieved_epsilon: 1, delta: 9e-6, delta_le_requested: true },
  },
  n_bits: 4,
  created_at: "2026-12-23T03:00:00Z",
  status: "draft",
};

const detail: FederationAggregationDetail = {
  ...aggregation,
  files: ["federation.json", "aggregated.modelcard", "preprocessor.joblib"],
  parties: [
    { party_id: "party-a", import_id: "imp-a", weight: 0.5 },
    { party_id: "party-b", import_id: "imp-b", weight: 0.5 },
  ],
  partition: { name: "train", rows: 60 },
  federation: { ...aggregation, strategy: "mean" },
};

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <MemoryRouter initialEntries={["/federation"]}>
          <Federation />
        </MemoryRouter>
      </TaskProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();
  vi.clearAllMocks();
  mocked.listFederationImports.mockResolvedValue({
    task_name: "toy",
    imports,
    count: imports.length,
    limit: 32,
  });
  mocked.listFederationAggregations.mockResolvedValue({
    task_name: "toy",
    aggregations: [aggregation],
    count: 1,
  });
  mocked.getFederationAggregation.mockResolvedValue(detail);
  mocked.uploadModelCard.mockResolvedValue(imports[0]);
  mocked.aggregateFederation.mockResolvedValue({
    ...detail,
    aggregation_id: "aggnew000001",
    dp: "none",
  });
  mocked.compileVersion.mockResolvedValue({
    job_id: "job-1",
    status: "running",
    kind: "compile",
    version: "fed-agg123456789",
  });
  mocked.compileStatus.mockResolvedValue({
    job_id: "job-1",
    status: "completed",
    version: "fed-agg123456789",
    result: { passed: true, version: "fed-agg123456789" },
    error: null,
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Federation page", () => {
  it("shows an empty state without a task", () => {
    localStorage.removeItem("hesurrogate_task");
    renderPage();
    expect(screen.getByText("No task selected")).toBeTruthy();
  });

  it("lists imports with schema hash and surfaces modelcard validation errors", async () => {
    mocked.uploadModelCard.mockRejectedValueOnce(
      new Error("modelcard archive is missing required member manifest.json"),
    );
    const user = userEvent.setup();
    renderPage();

    expect(await screen.findByText("party-a")).toBeTruthy();
    expect(screen.getByText("party-b")).toBeTruthy();
    expect(screen.getByText("2.0 KiB (2048 B)")).toBeTruthy();
    expect(screen.getAllByText("abcdef123456…").length).toBe(2);

    const fileInput = screen.getByLabelText("Model card (.modelcard)");
    await user.upload(
      fileInput,
      new File(["zip"], "bad.modelcard", { type: "application/octet-stream" }),
    );
    await user.click(screen.getByRole("button", { name: "Import model card" }));

    expect(
      await screen.findByText("modelcard archive is missing required member manifest.json"),
    ).toBeTruthy();
    expect(mocked.uploadModelCard).toHaveBeenCalledWith(
      "toy",
      expect.objectContaining({ name: "bad.modelcard" }),
    );
  });

  it("submits a mean aggregation with the DP block and inline warning", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("party-a");

    await user.click(
      screen.getByLabelText(/Enable differential privacy/i),
    );
    expect(screen.getByText(/one-shot analytic Gaussian noise/i)).toBeTruthy();
    expect(screen.getByText(/not per-row local DP/i)).toBeTruthy();
    const epsilon = screen.getByLabelText("Epsilon (ε)");
    await user.clear(epsilon);
    await user.type(epsilon, "2");

    await user.click(screen.getByRole("button", { name: "Create aggregation draft" }));

    await waitFor(() =>
      expect(mocked.aggregateFederation).toHaveBeenCalledWith("toy", {
        strategy: "mean",
        import_ids: ["imp-a", "imp-b"],
        preprocessor: { kind: "identity" },
        dp: { enabled: true, epsilon: 2, delta: 1e-5, clip_norm: 1 },
        n_bits: 4,
      }),
    );
    await waitFor(() =>
      expect(screen.getByRole("status").textContent).toContain("aggnew000001"),
    );
  });

  it("passes party weights for sample_weighted and blocks DP with forest_union", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("party-a");

    await user.selectOptions(screen.getByLabelText("Aggregation strategy"), "sample_weighted");
    const weightB = screen.getByLabelText("Weight for party-b");
    await user.clear(weightB);
    await user.type(weightB, "3");
    await user.click(screen.getByRole("button", { name: "Create aggregation draft" }));
    await waitFor(() =>
      expect(mocked.aggregateFederation).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          strategy: "sample_weighted",
          weights: { "party-a": 1, "party-b": 3 },
          dp: { enabled: false },
        }),
      ),
    );

    mocked.aggregateFederation.mockClear();
    await user.selectOptions(screen.getByLabelText("Aggregation strategy"), "forest_union");
    await user.click(screen.getByLabelText(/Enable differential privacy/i));
    expect(
      screen.getByText(/DP is not supported with forest_union in v1/i),
    ).toBeTruthy();
    const submit = screen.getByRole("button", {
      name: "Create aggregation draft",
    }) as HTMLButtonElement;
    expect(submit.disabled).toBe(true);
  });

  it("inspects provenance with the DP badge and compiles the draft via the bundle route", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByText("agg123456789");
    expect(screen.getAllByText("DP: ε=1, δ=0.00001").length).toBeGreaterThanOrEqual(1);

    await user.click(screen.getByRole("button", { name: "Inspect" }));
    expect(await screen.findByText("Draft agg123456789")).toBeTruthy();
    expect(screen.getByText("schema-hash")).toBeTruthy();
    expect(screen.getByText("pp-a")).toBeTruthy();
    expect(screen.getByText("federation.json, aggregated.modelcard, preprocessor.joblib")).toBeTruthy();
    expect(screen.getByText(/Provenance JSON preview/i)).toBeTruthy();

    const versionInput = screen.getByLabelText("New bundle version") as HTMLInputElement;
    expect(versionInput.value).toBe("fed-agg123456789");
    expect((screen.getByLabelText("Training partition") as HTMLInputElement).value).toBe("train");

    await user.click(screen.getByRole("button", { name: "Compile draft" }));
    await waitFor(() =>
      expect(mocked.compileVersion).toHaveBeenCalledWith(
        "toy",
        "fed-agg123456789",
        expect.objectContaining({
          federation_aggregation: "agg123456789",
          partition: "train",
          calibration_partition: "calibration",
          n_verify_samples: 3,
        }),
      ),
    );
    expect(await screen.findByText(/compiled/i)).toBeTruthy();
    const bundlesLink = screen.getByRole("link", { name: "Open Model Bundles" });
    expect(bundlesLink.getAttribute("href")).toBe("/bundles");
    expect(screen.getByRole("link", { name: "Open Jobs" }).getAttribute("href")).toBe("/jobs");
  });
});

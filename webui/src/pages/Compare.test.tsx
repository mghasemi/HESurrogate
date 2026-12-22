/**
 * Dataset Compare page: default selection, request body, result sections
 * (schema, marginal, joint, support), validation and error handling.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import * as api from "../api";
import type { CohortCompareResponse } from "../api";
import { TaskProvider } from "../layout/tasks";
import Compare from "./Compare";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    describeTask: vi.fn(),
    compareCohort: vi.fn(),
  };
});

const mocked = {
  describeTask: vi.mocked(api.describeTask),
  compareCohort: vi.mocked(api.compareCohort),
};

const compareResponse = {
  mode: "plaintext",
  task_name: "toy",
  datasets: ["train", "val"],
  reference: "train",
  target: "y",
  generated_at: "2026-12-22T00:00:00Z",
  schema: {
    columns: { common: ["x1", "x2"], union: ["x1", "x2"], only: { train: [], val: [] } },
    type_mismatches: [],
    missingness: [{ column: "x1", role: "feature", datasets: { train: 0, val: 0.1 } }],
    target: {
      column: "y",
      present: { train: true, val: true },
      composition: {
        train: { n: 100, n_unique: 2, counts: { 0: 50, 1: 50 }, shares: { 0: 0.5, 1: 0.5 } },
        val: { n: 100, n_unique: 2, counts: { 0: 60, 1: 40 }, shares: { 0: 0.6, 1: 0.4 } },
      },
      total_variation: { train: 0, val: 0.1 },
    },
    numeric_ranges: [
      {
        column: "x1",
        datasets: {
          train: { count: 100, min: 0, max: 1 },
          val: { count: 90, min: 0, max: 1 },
        },
        outside_reference_share: { train: 0, val: 0.05 },
      },
    ],
  },
  overview: [
    {
      dataset: "train",
      rows: 100,
      columns: 2,
      duplicate_rows: 0,
      duplicate_rate: 0,
      schema_hash: "abcdef1234567890",
    },
    {
      dataset: "val",
      rows: 100,
      columns: 2,
      duplicate_rows: 1,
      duplicate_rate: 0.01,
      schema_hash: "abcdef1234567890",
    },
  ],
  marginal: {
    correction: "bh",
    alpha: 0.05,
    family_size: 2,
    omnibus_family_size: 2,
    omnibus: [
      {
        column: "x1",
        kind: "numeric",
        test: "kruskal_wallis",
        statistic: 10.2,
        df: 1,
        raw_p: 1e-6,
        q_value: 2e-6,
        effect: 0.2,
        effect_measure: "epsilon_squared",
        significant: true,
        reason: null,
      },
    ],
    pairwise: {
      family_size: 2,
      pairs: [],
      matrix: [
        {
          dataset: "train",
          cells: [
            { dataset: "train", flagged_features: 0, significant_features: 0, tested_features: 2, self: true },
            { dataset: "val", flagged_features: 1, significant_features: 1, tested_features: 2 },
          ],
        },
        {
          dataset: "val",
          cells: [
            { dataset: "train", flagged_features: 1, significant_features: 1, tested_features: 2 },
            { dataset: "val", flagged_features: 0, significant_features: 0, tested_features: 2, self: true },
          ],
        },
      ],
    },
    features: [
      {
        column: "x1",
        kind: "numeric",
        flagged_pairs: 1,
        max_effect: 0.42,
        max_effect_measure: "cliffs_delta",
        omnibus_q_value: 2e-6,
        flags: ["major_shift"],
        reason: null,
      },
    ],
    flags: [{ column: "x1", reference: "train", current: "val", flags: ["major_shift"] }],
    caveats: ["Non-significant is not equality."],
  },
  provenance: { marginal: { seed: 0, max_rows: 5000, max_columns: 50, bootstrap: 200, mc_reps: 999 } },
  joint: {
    correlations: [
      {
        reference: "train",
        current: "val",
        features: ["x1", "x2"],
        n_reference: 100,
        n_current: 100,
        frobenius: 0.3,
        max_abs_difference: 0.2,
        raw_p: 0.04,
        reason: null,
      },
    ],
    distance: [
      {
        reference: "train",
        current: "val",
        features: ["x1", "x2"],
        energy: { statistic: 0.12, raw_p: 0.03 },
        mmd: { statistic: 0.05, bandwidth: 1.0, raw_p: 0.02 },
        reason: null,
      },
    ],
    permanova: {
      distance: "euclidean",
      features: ["x1", "x2"],
      statistic: 2.5,
      raw_p: 0.05,
      df_between: 1,
      df_within: 198,
      n_total: 200,
      n_datasets: 2,
      n_permutations: 100,
      reason: null,
    },
    pca: {
      features: ["x1", "x2"],
      n_components: 2,
      explained_variance_ratio: [0.8, 0.2],
      n_per_dataset: { train: 100, val: 100 },
      reason: null,
    },
    provenance: { n_permutations: 100, kernel_max_rows: 300 },
  },
  support: {
    k: 5,
    support: [
      {
        source: "train",
        target: "val",
        features: ["x1", "x2"],
        n_source: 100,
        n_target: 100,
        k: 5,
        outside_rate: 0.22,
        source_nn_p95: 0.8,
        target_to_source_quantiles: { median: 0.6, p90: 0.9, p95: 1.0, max: 1.2 },
        target_knn_mean_quantiles: { median: 0.5, p90: 0.8, p95: 0.9, max: 1.1 },
        reason: null,
      },
    ],
    provenance: { seed: 0, k: 5, max_support_rows: 500, row_cap: 500 },
  },
} as unknown as CohortCompareResponse;

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <Compare />
      </TaskProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();
  mocked.describeTask.mockResolvedValue({
    config: { target: "y", ignored_columns: [] },
    partitions: [
      { name: "train", rows: 100, columns: ["x1", "x2", "y"] },
      { name: "val", rows: 100, columns: ["x1", "x2", "y"] },
      { name: "test", rows: 80, columns: ["x1", "x2", "y"] },
    ],
  });
  mocked.compareCohort.mockResolvedValue(compareResponse);
});

afterEach(() => {
  cleanup();
});

describe("Compare page", () => {
  it("shows an empty state without a task", () => {
    localStorage.removeItem("hesurrogate_task");
    renderPage();
    expect(screen.getByText("No task selected")).toBeTruthy();
  });

  it("posts the default selection and renders schema, marginal, joint and support results", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });
    await user.click(screen.getByRole("checkbox", { name: /include joint structure/i }));
    await user.click(screen.getByRole("checkbox", { name: /include support and novelty/i }));
    await user.click(screen.getByRole("button", { name: "Compare datasets" }));

    await waitFor(() =>
      expect(mocked.compareCohort).toHaveBeenCalledWith("toy", {
        datasets: ["train", "val"],
        reference: "train",
        target: null,
        correction: "bh",
        alpha: 0.05,
        seed: 0,
        max_rows: 5000,
        max_columns: 50,
        include_joint: true,
        include_support: true,
        n_permutations: 200,
      }),
    );

    expect(await screen.findByText("Overview")).toBeTruthy();
    expect(screen.getByText("Schema")).toBeTruthy();
    expect(screen.getByText("Marginal comparison")).toBeTruthy();
    expect(screen.getAllByText("major_shift").length).toBeGreaterThan(0);
    expect(screen.getAllByText("1 / 1").length).toBeGreaterThan(0);
    expect(screen.getByText("Joint structure")).toBeTruthy();
    expect(screen.getByText("Energy distance and RBF-MMD")).toBeTruthy();
    expect(screen.getByText("PERMANOVA")).toBeTruthy();
    expect(screen.getByText("Support and novelty")).toBeTruthy();
    expect(screen.getByText("22.0%")).toBeTruthy();
  });

  it("propagates reference, correction, toggles and extra partitions", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });
    await user.click(screen.getByRole("checkbox", { name: /test/i }));
    await user.selectOptions(screen.getByLabelText("Reference baseline"), "test");
    await user.selectOptions(screen.getByLabelText("Correction"), "holm");
    await user.click(screen.getByLabelText("Seed"));
    await user.clear(screen.getByLabelText("Seed"));
    await user.type(screen.getByLabelText("Seed"), "42");
    await user.click(screen.getByRole("button", { name: "Compare datasets" }));

    await waitFor(() =>
      expect(mocked.compareCohort).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          datasets: ["train", "val", "test"],
          reference: "test",
          correction: "holm",
          seed: 42,
          include_joint: false,
          include_support: false,
        }),
      ),
    );
  });

  it("disables Run when fewer than two datasets are selected", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });
    await user.click(screen.getByRole("checkbox", { name: /val/i }));
    const button = screen.getByRole("button", { name: "Compare datasets" }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText("Select at least two partitions.")).toBeTruthy();
    expect(mocked.compareCohort).not.toHaveBeenCalled();
  });

  it("renders API errors and stays on the setup card", async () => {
    const user = userEvent.setup();
    mocked.compareCohort.mockRejectedValueOnce(new Error("compare boom"));
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });
    await user.click(screen.getByRole("button", { name: "Compare datasets" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("compare boom");
    expect(screen.queryByText("Marginal comparison")).toBeNull();
  });
});

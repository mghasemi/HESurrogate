/**
 * Dataset Linkage page: discover results, exact-mode validation and composite
 * key parsing, join diagnostics (conflicts, selection bias, leakage) and errors.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import * as api from "../api";
import type { CohortLinkageResponse } from "../api";
import { TaskProvider } from "../layout/tasks";
import Linkage from "./Linkage";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    describeTask: vi.fn(),
    linkageAnalysis: vi.fn(),
  };
});

const mocked = {
  describeTask: vi.mocked(api.describeTask),
  linkageAnalysis: vi.mocked(api.linkageAnalysis),
};

const discoverResponse = {
  mode: "plaintext",
  task_name: "toy",
  left: "parent",
  right: "child",
  analysis: "discover",
  target: "y",
  keys: {
    left_rows: 20,
    right_rows: 10,
    columns: {
      left: ["id", "status", "x", "y"],
      right: ["id", "status", "weight"],
      common: ["id", "status"],
      only_left: ["x", "y"],
      only_right: ["weight"],
    },
    primary_keys: {
      left: [
        {
          column: "id",
          rows: 20,
          null_count: 0,
          null_rate: 0,
          n_unique: 20,
          uniqueness_rate: 1,
          duplicate_rows: 0,
          max_rows_per_key: 1,
          exact_key: true,
          candidate: true,
        },
      ],
      right: [
        {
          column: "id",
          rows: 10,
          null_count: 0,
          null_rate: 0,
          n_unique: 10,
          uniqueness_rate: 1,
          duplicate_rows: 0,
          max_rows_per_key: 1,
          exact_key: true,
          candidate: true,
        },
      ],
    },
    composite_keys: { left: [], right: [] },
    inclusion_dependencies: [
      {
        child_side: "right",
        child_column: "id",
        parent_side: "left",
        parent_column: "id",
        matched_rows: 10,
        child_non_null_rows: 10,
        child_null_count: 0,
        coverage: 1,
        orphan_rows: 0,
        orphan_rate: 0,
        n_distinct_child: 10,
        n_distinct_parent: 20,
        overlap_distinct: 10,
        jaccard: 0.5,
        cardinality: "one_to_one",
        child_exact_key: true,
        parent_exact_key: true,
        child_max_rows_per_key: 1,
        parent_max_rows_per_key: 1,
      },
    ],
    renamed_columns: [
      {
        left_column: "customer_ref",
        right_column: "customer_id",
        name_similarity: 0.7,
        value_overlap: 0.9,
        jaccard: 0.9,
        shared_distinct: 9,
        reason: "name and value overlap",
      },
    ],
  },
  join: null,
} as unknown as CohortLinkageResponse;

const exactResponse = {
  ...discoverResponse,
  analysis: "exact",
  join: {
    left_rows: 20,
    right_rows: 10,
    left_key: ["id"],
    right_key: ["id"],
    joined_rows: 10,
    cardinality: "one_to_one",
    left: {
      rows: 20,
      matched_rows: 10,
      unmatched_rows: 10,
      orphan_rows: 0,
      matched_rate: 0.5,
      null_key_rows: 0,
      duplicate_key_rows: 0,
    },
    right: {
      rows: 10,
      matched_rows: 10,
      unmatched_rows: 0,
      orphan_rows: 0,
      matched_rate: 1,
      null_key_rows: 0,
      duplicate_key_rows: 0,
    },
    fan_out: {
      max_right_rows_per_left_row: 1,
      mean_right_rows_per_left_row: 1,
      max_left_rows_per_right_row: 1,
      mean_left_rows_per_right_row: 1,
      one_to_one: true,
    },
    shared_columns: ["status"],
    conflict_matrix: [
      {
        column: "status",
        comparable_rows: 10,
        agree_rows: 8,
        conflict_rows: 2,
        agree_rate: 0.8,
        null_mismatch_rows: 0,
        both_null_rows: 0,
        examples: [
          { left_key: { id: 9 }, right_key: { id: 9 }, left_value: "ok", right_value: "bad" },
        ],
      },
    ],
    selection_bias: {
      left: {
        matched_rows: 10,
        unmatched_rows: 10,
        features: [
          {
            column: "x",
            kind: "numeric",
            significant: true,
            q_value: 0.01,
            flags: ["moderate_shift"],
            reason: null,
          },
        ],
        family_size: 1,
        flagged_features: ["x"],
        reason: null,
      },
      right: {
        matched_rows: 10,
        unmatched_rows: 0,
        features: [],
        family_size: 0,
        flagged_features: [],
        reason: "no unmatched rows",
      },
    },
    leakage: {
      target: "y",
      flagged: true,
      join_keys: [{ side: "left", column: "id", reason: "key is also a feature candidate" }],
      flagged_columns: [{ side: "right", column: "y", reason: "target present on right" }],
    },
    provenance: { seed: 0, max_examples: 5, selection_bias_bootstrap: 50 },
  },
} as unknown as CohortLinkageResponse;

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <Linkage />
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
      { name: "parent", rows: 20, columns: ["id", "status", "x", "y"] },
      { name: "child", rows: 10, columns: ["id", "status", "weight"] },
    ],
  });
  mocked.linkageAnalysis.mockResolvedValue(discoverResponse);
});

afterEach(() => {
  cleanup();
});

describe("Linkage page", () => {
  it("shows an empty state without a task", () => {
    localStorage.removeItem("hesurrogate_task");
    renderPage();
    expect(screen.getByText("No task selected")).toBeTruthy();
  });

  it("discovers keys and renders key stats, dependencies and renamed proposals", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByLabelText("Left partition");
    await user.click(screen.getByRole("button", { name: "Discover keys" }));

    await waitFor(() =>
      expect(mocked.linkageAnalysis).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          left: "parent",
          right: "child",
          mode: "discover",
          columns: null,
          target: undefined,
          numeric_tolerance: 0,
          max_examples: 5,
          selection_bias_bootstrap: 50,
          max_bias_columns: 10,
          seed: 0,
        }),
      ),
    );
    const body = mocked.linkageAnalysis.mock.calls[0][1];
    expect(body.left_key).toBeUndefined();
    expect(body.right_key).toBeUndefined();

    expect(await screen.findByText("Key discovery")).toBeTruthy();
    expect(screen.getByText(/Left primary keys/)).toBeTruthy();
    expect(screen.getByText(/Right primary keys/)).toBeTruthy();
    expect(screen.getByText("Inclusion dependencies")).toBeTruthy();
    expect(screen.getByText("Renamed-column proposals")).toBeTruthy();
    expect(screen.getByText("customer_id")).toBeTruthy();
    expect(screen.getAllByText("100.0%").length).toBeGreaterThan(0);
    expect(screen.getByText(/Discover mode reports keys only/)).toBeTruthy();
  });

  it("validates exact mode, parses composite keys and renders join diagnostics", async () => {
    const user = userEvent.setup();
    mocked.linkageAnalysis.mockResolvedValue(exactResponse);
    renderPage();
    await screen.findByLabelText("Mode");
    await user.selectOptions(screen.getByLabelText("Mode"), "exact");

    const button = screen.getByRole("button", {
      name: "Discover keys and diagnose join",
    }) as HTMLButtonElement;
    expect(button.disabled).toBe(true);
    expect(screen.getByText(/Exact mode needs both key columns/)).toBeTruthy();
    expect(mocked.linkageAnalysis).not.toHaveBeenCalled();

    await user.click(screen.getByRole("checkbox", { name: "status" }));
    await user.type(screen.getByLabelText("Left key column(s)"), "id");
    await user.type(screen.getByLabelText("Right key column(s)"), "region,code");
    expect(button.disabled).toBe(false);
    await user.click(button);

    await waitFor(() =>
      expect(mocked.linkageAnalysis).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          mode: "exact",
          columns: ["status"],
          left_key: "id",
          right_key: ["region", "code"],
        }),
      ),
    );

    expect(await screen.findByText("Exact join diagnostics")).toBeTruthy();
    expect(screen.getByText("Conflict matrix")).toBeTruthy();
    expect(screen.getByText("Conflict examples")).toBeTruthy();
    expect(screen.getByText("Selection bias (matched vs unmatched)")).toBeTruthy();
    expect(screen.getByText("Leakage flags")).toBeTruthy();
    expect(screen.getByText("target present on right")).toBeTruthy();
    expect(screen.getByText("ok")).toBeTruthy();
    expect(screen.getByText("bad")).toBeTruthy();
    expect(screen.getByText(/Left key id → right key id/)).toBeTruthy();
  });

  it("renders API errors", async () => {
    const user = userEvent.setup();
    mocked.linkageAnalysis.mockRejectedValueOnce(new Error("linkage boom"));
    renderPage();
    await screen.findByLabelText("Left partition");
    await user.click(screen.getByRole("button", { name: "Discover keys" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("linkage boom");
    expect(screen.queryByText("Key discovery")).toBeNull();
  });
});

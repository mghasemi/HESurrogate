/**
 * P8.1 — Experiments: FHE parameter form validation and Pareto chart rendering.
 *
 * The form is validated client-side before any job is submitted (the API re-validates,
 * but a clear message should not cost a round trip), and the Pareto chart must split
 * candidates into Pareto-optimal vs dominated series against the chosen cost axis.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter } from "react-router-dom";

import * as api from "../api";
import type { LeaderboardResponse } from "../api";
import { TaskProvider } from "../layout/tasks";
import Experiments from "./Experiments";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    catalog: vi.fn(),
    describeTask: vi.fn(),
    preflight: vi.fn(),
    runExperiment: vi.fn(),
    getJob: vi.fn(),
    leaderboard: vi.fn(),
    compileVersion: vi.fn(),
  };
});

// Recharts' ResponsiveContainer measures the DOM (0x0 in jsdom); give the chart a
// fixed frame so the real ScatterChart/axes/legend render under test.
vi.mock("recharts", async (importOriginal) => {
  const actual = await importOriginal<typeof import("recharts")>();
  const React = await import("react");
  return {
    ...actual,
    ResponsiveContainer: ({ children }: { children: React.ReactNode }) =>
      React.cloneElement(
        children as React.ReactElement<{ width?: number; height?: number }>,
        { width: 800, height: 320 },
      ),
  };
});

const mocked = {
  catalog: vi.mocked(api.catalog),
  describeTask: vi.mocked(api.describeTask),
  preflight: vi.mocked(api.preflight),
  runExperiment: vi.mocked(api.runExperiment),
  getJob: vi.mocked(api.getJob),
  leaderboard: vi.mocked(api.leaderboard),
  compileVersion: vi.mocked(api.compileVersion),
};

class ResizeObserverStub {
  private readonly callback: ResizeObserverCallback;
  constructor(callback: ResizeObserverCallback) {
    this.callback = callback;
  }
  observe(target: Element) {
    this.callback(
      [
        {
          target,
          contentRect: { width: 800, height: 320 } as DOMRectReadOnly,
        } as ResizeObserverEntry,
      ],
      this as unknown as ResizeObserver,
    );
  }
  unobserve() {}
  disconnect() {}
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <MemoryRouter>
          <Experiments />
        </MemoryRouter>
      </TaskProvider>
    </QueryClientProvider>,
  );
}

const LEADERBOARD: LeaderboardResponse = {
  job_id: "job-1",
  task_name: "toy",
  status: "completed",
  leaderboard: {
    accuracy_simulated: 0.91,
    mode: "simulate",
    cv_folds: 3,
    clear_vs_simulated_delta: -0.01,
    accuracy_clear: 0.92,
    max_integer_bit_width: 6,
    programmable_bootstrap_count: 12,
    strategy: "eoa",
  },
  candidates: [
    {
      trial: 1,
      status: "complete",
      stage: "fhe_evaluation",
      n_bits: 4,
      evaluation_mode: "simulate",
      cv_score: 0.8,
      max_integer_bit_width: 4,
      latency_ms_proxy: 1.1,
      pipeline_summary: "StandardScaler | DecisionTreeClassifier",
    },
    {
      trial: 2,
      status: "complete",
      stage: "fhe_evaluation",
      n_bits: 6,
      evaluation_mode: "simulate",
      cv_score: 0.9,
      max_integer_bit_width: 6,
      latency_ms_proxy: 2.2,
      pipeline_summary: "StandardScaler | DecisionTreeClassifier",
      is_best: true,
    },
    {
      trial: 3,
      status: "complete",
      stage: "fhe_evaluation",
      n_bits: 8,
      evaluation_mode: "simulate",
      cv_score: 0.7,
      max_integer_bit_width: 8,
      latency_ms_proxy: 3.3,
      pipeline_summary: "StandardScaler | DecisionTreeClassifier",
    },
  ],
  dataset: null,
  spec: { estimator: "DecisionTreeClassifier", partition: "train", client_steps: ["StandardScaler"] },
  audit: null,
};

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();
  vi.stubGlobal("ResizeObserver", ResizeObserverStub);

  mocked.catalog.mockResolvedValue({
    estimators: [
      {
        name: "DecisionTreeClassifier",
        family: "tree",
        tasks: ["classification"],
        defaults: {},
        bit_width_params: [],
        rounding_capable: false,
        fhe_notes: "Tree ensemble quantised at n_bits.",
      },
      {
        name: "BrevitasQATClassifier",
        family: "neural",
        tasks: ["classification"],
        defaults: {},
        bit_width_params: [],
        rounding_capable: true,
        fhe_notes: "Brevitas QAT terminal accepts rounding_threshold_bits.",
      },
    ],
    limits: {},
    client_steps: ["StandardScaler", "passthrough"],
    evaluation_modes: ["simulate"],
    presets: {},
    ciphertext_formats: ["concrete"],
    note: "",
  });
  mocked.describeTask.mockResolvedValue({
    config: { target: "label", ignored_columns: [] },
    partitions: [
      { name: "train", rows: 120, columns: ["a", "b", "label"] },
      { name: "calibration", rows: 40, columns: ["a", "b", "label"] },
    ],
  });
  mocked.preflight.mockResolvedValue({
    partition: "train",
    blocking: false,
    messages: [],
    fhe: [{ severity: "info", code: "fhe_calibration_ok", message: "Calibration partition is present." }],
  });
  mocked.runExperiment.mockResolvedValue({
    job_id: "job-1",
    status: "queued",
    kind: "fhe_experiment",
  });
  mocked.getJob.mockResolvedValue({
    job_id: "job-1",
    task_name: "toy",
    kind: "fhe_experiment",
    status: "completed",
    created_at: "2026-12-21T00:00:00Z",
    updated_at: "2026-12-21T00:01:00Z",
    result: {},
    error: null,
  });
  mocked.leaderboard.mockResolvedValue(LEADERBOARD);
  mocked.compileVersion.mockResolvedValue({
    job_id: "cjob-1",
    status: "queued",
    kind: "fhe_compile",
    version: "ui-job-1-twinner-b4-xxxx",
  });
});

afterEach(() => {
  cleanup();
  vi.unstubAllGlobals();
});

async function waitForForm() {
  expect(await screen.findByText("Calibration partition is present.")).toBeTruthy();
  expect(await screen.findByRole("option", { name: /DecisionTreeClassifier/ })).toBeTruthy();
}

async function typeNumber(label: string, value: string) {
  const user = userEvent.setup();
  const input = screen.getByLabelText(label);
  await user.clear(input);
  await user.type(input, value);
}

describe("FHE parameter form validation", () => {
  it("rejects out-of-order n_bits bounds before submitting", async () => {
    renderPage();
    await waitForForm();

    await typeNumber("n_bits min", "9");
    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));

    expect(
      await screen.findByText("n_bits must satisfy 2 <= min <= max <= 8."),
    ).toBeTruthy();
    expect(mocked.runExperiment).not.toHaveBeenCalled();

    await typeNumber("n_bits min", "6");
    await typeNumber("n_bits max", "4");
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));
    expect(
      await screen.findByText("n_bits must satisfy 2 <= min <= max <= 8."),
    ).toBeTruthy();
    expect(mocked.runExperiment).not.toHaveBeenCalled();
  });

  it("validates depth bounds, strategy controls and rounding support", async () => {
    renderPage();
    await waitForForm();

    // The rounding field is disabled until a rounding-capable terminal is selected.
    expect((screen.getByLabelText(/rounding_threshold_bits/) as HTMLInputElement).disabled).toBe(
      true,
    );

    const user = userEvent.setup();
    await user.selectOptions(
      screen.getByLabelText("Estimator"),
      "BrevitasQATClassifier",
    );
    const rounding = screen.getByLabelText(/rounding_threshold_bits/) as HTMLInputElement;
    expect(rounding.disabled).toBe(false);

    // EOA exposes max_generations; surrogate does not.
    expect(screen.queryByLabelText("max_generations")).toBeNull();
    await user.click(screen.getByRole("radio", { name: /EOA \(Evolutionary\)/ }));
    expect(screen.getByLabelText("max_generations")).toBeTruthy();

    await typeNumber("max_depth min", "6");
    await typeNumber("max_depth max", "2");
    await user.type(rounding, "99");
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));

    expect(
      await screen.findByText("max_depth must satisfy 1 <= min <= max <= 32."),
    ).toBeTruthy();

    await typeNumber("max_depth min", "1");
    await typeNumber("max_depth max", "4");
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));
    expect(
      await screen.findByText(
        "rounding_threshold_bits must be integers in [2, 16] (e.g. 6 or 4,6), or blank.",
      ),
    ).toBeTruthy();
    expect(mocked.runExperiment).not.toHaveBeenCalled();
  });

  it("submits mutually exclusive error modes with simulation locked for CV", async () => {
    renderPage();
    await waitForForm();

    const user = userEvent.setup();
    await typeNumber("n_bits min", "4");
    await typeNumber("n_bits max", "4");
    await user.click(screen.getByRole("radio", { name: /EOA \(Evolutionary\)/ }));
    await typeNumber("max_generations", "2");

    // Only one of p_error / global_p_error is rendered at a time.
    expect(screen.getByLabelText("p_error (blank = sample)")).toBeTruthy();
    expect(screen.queryByLabelText("global_p_error (blank = sample)")).toBeNull();
    await user.selectOptions(screen.getByLabelText("Error mode"), "global_p_error");
    expect(screen.queryByLabelText("p_error (blank = sample)")).toBeNull();
    await user.type(screen.getByLabelText("global_p_error (blank = sample)"), "0.01");

    await user.click(screen.getByRole("button", { name: "Run FHE search" }));

    await waitFor(() => expect(mocked.runExperiment).toHaveBeenCalledTimes(1));
    const [taskName, body] = mocked.runExperiment.mock.calls[0];
    expect(taskName).toBe("toy");
    expect(body.evaluation_mode).toBe("simulate");
    expect(body.strategy).toBe("eoa");
    expect(body.max_generations).toBe(2);
    expect(body.partition).toBe("train");
    expect(body.calibration_partition).toBe("calibration");
    expect(body.fhe_search_space).toMatchObject({
      n_bits_min: 4,
      n_bits_max: 4,
      error_mode: "global_p_error",
      p_error: null,
      global_p_error: 0.01,
      max_depth: { min: 1, max: 6 },
    });
  });
});

describe("Pareto chart", () => {
  it("renders Pareto-optimal and dominated candidates and switches cost axis", async () => {
    const { container } = renderPage();
    await waitForForm();

    const user = userEvent.setup();
    await typeNumber("n_bits min", "4");
    await typeNumber("n_bits max", "4");
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));

    expect(await screen.findByText("Pareto frontier")).toBeTruthy();
    expect(await screen.findByText("Pareto-optimal")).toBeTruthy();
    expect(screen.getByText("Dominated")).toBeTruthy();
    // One legend entry per series plus the axis labels inside the SVG.
    expect(screen.getByText("Max integer bit-width")).toBeTruthy();
    expect(container.querySelectorAll(".recharts-scatter").length).toBe(2);
    expect(container.querySelectorAll(".recharts-scatter-symbol").length).toBe(3);

    // Trial 2 (score 0.9 @ 6 bits) dominates trial 3 (0.7 @ 8 bits); trial 1 is the cost floor.
    expect(screen.getByText("Simulated CV score (fhe='simulate')")).toBeTruthy();

    await user.selectOptions(screen.getByLabelText("Pareto cost axis"), "latency");
    expect(await screen.findByText("Latency proxy (ms/row)")).toBeTruthy();
    expect(screen.getByText(/Each point is one evaluated candidate/)).toBeTruthy();
  });

  it("promotes a tree candidate whose n_bits arrives as an {op_inputs, op_leaves} dict", async () => {
    mocked.leaderboard.mockResolvedValue({
      ...LEADERBOARD,
      candidates: [
        {
          trial: 0,
          status: "complete",
          stage: "structure_screen",
          n_bits: null,
          evaluation_mode: "plaintext",
          cv_score: 0.97,
          pipeline_summary: "StandardScaler -> DecisionTreeClassifier",
        },
        {
          trial: "winner",
          status: "complete",
          stage: "fhe_rescore",
          params: { fhe_n_bits: { op_inputs: 4, op_leaves: 4 } },
          n_bits: { op_inputs: 4, op_leaves: 4 },
          evaluation_mode: "simulate",
          max_integer_bit_width: 6,
          pipeline_summary: "StandardScaler | DecisionTreeClassifier (n_bits={'op_inputs': 4, 'op_leaves': 4})",
          clear_score: 1.0,
          simulated_refit_score: 1.0,
          clear_vs_simulated_delta: 0,
          is_best: true,
        },
      ],
    });

    renderPage();
    await waitForForm();

    const user = userEvent.setup();
    await typeNumber("n_bits min", "4");
    await typeNumber("n_bits max", "4");
    await user.click(screen.getByRole("button", { name: "Run FHE search" }));

    expect(await screen.findByText("Top pipelines")).toBeTruthy();
    const promoteButtons = screen.getAllByRole("button", {
      name: "Promote to Bundle",
    }) as HTMLButtonElement[];
    expect(promoteButtons).toHaveLength(2);
    expect(promoteButtons[0].disabled).toBe(false); // best/compiled tree winner sorts first
    expect(promoteButtons[1].disabled).toBe(true); // plaintext structure screen

    await user.click(promoteButtons[0]);
    await waitFor(() => expect(mocked.compileVersion).toHaveBeenCalledTimes(1));
    const [taskName, version, body] = mocked.compileVersion.mock.calls[0];
    expect(taskName).toBe("toy");
    expect(version).toMatch(/^ui-job-1-twinner-b4-/);
    expect(body.estimator).toBe("DecisionTreeClassifier");
    expect(body.fhe_search_space).toMatchObject({ n_bits_min: 4, n_bits_max: 4 });
    expect(await screen.findByText(/Compilation job cjob-1 submitted/)).toBeTruthy();

    // Tune collapses the same dict into integer form fields.
    await typeNumber("n_bits min", "8");
    await typeNumber("n_bits max", "8");
    await user.click(screen.getAllByRole("button", { name: "Tune" })[0]);
    expect(Number((screen.getByLabelText("n_bits min") as HTMLInputElement).value)).toBe(4);
    expect(Number((screen.getByLabelText("n_bits max") as HTMLInputElement).value)).toBe(4);
  });
});

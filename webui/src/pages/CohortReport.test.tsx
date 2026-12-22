/**
 * Cohort Report page: JSON preview request, Markdown preview rendering,
 * .md/.zip/.pdf downloads and 503 surfacing when LuaLaTeX is unavailable.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import * as api from "../api";
import type { CohortReportJson } from "../api";
import { TaskProvider } from "../layout/tasks";
import CohortReport from "./CohortReport";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    describeTask: vi.fn(),
    cohortReportJson: vi.fn(),
    cohortReportArchive: vi.fn(),
  };
});

const mocked = {
  describeTask: vi.mocked(api.describeTask),
  cohortReportJson: vi.mocked(api.cohortReportJson),
  cohortReportArchive: vi.mocked(api.cohortReportArchive),
};

const reportJson = {
  markdown: "# Cohort EDA report — `toy`\n\n- Mode: plaintext\n\n## Marginal comparison\n\nNo flags.",
  mode: "plaintext",
  payload: {
    mode: "plaintext",
    task_name: "toy",
    datasets: ["train", "test"],
    reference: "train",
    target: "y",
    generated_at: "2026-12-22T00:00:00Z",
    schema: {},
    overview: [],
    marginal: {
      correction: "bh",
      alpha: 0.05,
      family_size: 1,
      omnibus_family_size: 1,
      omnibus: [],
      pairwise: { family_size: 1, pairs: [], matrix: [] },
      features: [],
      flags: [],
    },
  },
} as unknown as CohortReportJson;

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <CohortReport />
      </TaskProvider>
    </QueryClientProvider>,
  );
}

const createObjectURL = vi.fn(() => "blob:mock");
const revokeObjectURL = vi.fn();

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();
  createObjectURL.mockClear();
  revokeObjectURL.mockClear();
  Object.defineProperty(URL, "createObjectURL", {
    configurable: true,
    value: createObjectURL,
  });
  Object.defineProperty(URL, "revokeObjectURL", {
    configurable: true,
    value: revokeObjectURL,
  });
  vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => {});

  mocked.describeTask.mockResolvedValue({
    config: { target: "y", ignored_columns: [] },
    partitions: [
      { name: "train", rows: 100, columns: ["x1", "x2", "y"] },
      { name: "test", rows: 80, columns: ["x1", "x2", "y"] },
    ],
  });
  mocked.cohortReportJson.mockResolvedValue(reportJson);
  mocked.cohortReportArchive.mockResolvedValue({
    blob: new Blob(["archive"]),
    headers: new Headers(),
    filename: "cohort-toy.zip",
  });
});

afterEach(() => {
  cleanup();
  vi.restoreAllMocks();
});

describe("Cohort Report page", () => {
  it("shows an empty state without a task", () => {
    localStorage.removeItem("hesurrogate_task");
    renderPage();
    expect(screen.getByText("No task selected")).toBeTruthy();
  });

  it("generates a Markdown preview and downloads .md client-side", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });

    const mdButton = screen.getByRole("button", { name: "Download .md" }) as HTMLButtonElement;
    expect(mdButton.disabled).toBe(true);

    await user.click(screen.getByRole("button", { name: "Generate Markdown preview" }));
    await waitFor(() =>
      expect(mocked.cohortReportJson).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          datasets: "train,test",
          reference: "train",
          fmt: "json",
          alpha: 0.05,
          correction: "bh",
          seed: 0,
          max_rows: 5000,
          max_columns: 50,
          include_joint: false,
          include_support: false,
          n_permutations: 200,
        }),
      ),
    );

    expect(await screen.findByText("Report preview")).toBeTruthy();
    const pre = document.querySelector("pre");
    expect(pre?.textContent).toContain("Cohort EDA report");
    expect(
      screen.getByText(new RegExp(`${reportJson.markdown.length} Markdown characters`)),
    ).toBeTruthy();

    expect(mdButton.disabled).toBe(false);
    await user.click(mdButton);
    expect(createObjectURL).toHaveBeenCalledTimes(1);
    expect(revokeObjectURL).toHaveBeenCalledTimes(1);
    expect(screen.getByText("Downloaded cohort-toy.md")).toBeTruthy();
  });

  it("includes joint/support and linkage options, validating paired keys", async () => {
    const user = userEvent.setup();
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });
    await user.click(screen.getByRole("checkbox", { name: /include joint structure/i }));
    await user.click(screen.getByRole("checkbox", { name: /include support and novelty/i }));
    await user.click(screen.getByRole("checkbox", { name: /include linkage section/i }));

    await user.type(screen.getByLabelText("Left key (optional)"), "id");
    const previewButton = screen.getByRole("button", {
      name: "Generate Markdown preview",
    }) as HTMLButtonElement;
    expect(previewButton.disabled).toBe(true);
    expect(screen.getByText(/Provide both linkage keys/)).toBeTruthy();

    await user.type(screen.getByLabelText("Right key (optional)"), "id");
    expect(previewButton.disabled).toBe(false);
    await user.click(previewButton);

    await waitFor(() =>
      expect(mocked.cohortReportJson).toHaveBeenCalledWith(
        "toy",
        expect.objectContaining({
          datasets: "train,test",
          include_joint: true,
          include_support: true,
          left: "train",
          right: "test",
          left_key: "id",
          right_key: "id",
        }),
      ),
    );
  });

  it("downloads the ZIP source archive and surfaces a LuaLaTeX 503 on PDF", async () => {
    const user = userEvent.setup();
    mocked.cohortReportArchive.mockImplementation((_task, format) =>
      format === "pdf"
        ? Promise.reject(new Error("LuaLaTeX is not installed or is not on PATH."))
        : Promise.resolve({
            blob: new Blob(["zip"]),
            headers: new Headers(),
            filename: "cohort-toy.zip",
          }),
    );
    renderPage();
    await screen.findByRole("checkbox", { name: /train/i });

    await user.click(screen.getByRole("button", { name: "Download source .zip" }));
    await waitFor(() =>
      expect(mocked.cohortReportArchive).toHaveBeenCalledWith(
        "toy",
        "zip",
        expect.objectContaining({ datasets: "train,test" }),
      ),
    );
    expect(await screen.findByText("Downloaded cohort-toy.zip")).toBeTruthy();
    expect(createObjectURL).toHaveBeenCalledTimes(1);

    await user.click(screen.getByRole("button", { name: "Download .pdf" }));
    const alert = await screen.findByRole("alert");
    expect(alert.textContent).toContain("LuaLaTeX is not installed");
    expect(createObjectURL).toHaveBeenCalledTimes(1);
  });
});

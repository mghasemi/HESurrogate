/**
 * P8.1 — Data Preprocessing URL-synced tabs.
 *
 * The six EDA/transform tabs live in the query string (`?tab=...`), mount only the
 * active tab, and a refresh or deep link must restore the same tab. These tests pin
 * that contract without hitting the API.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes, useLocation } from "react-router-dom";

import * as api from "../api";
import { TaskProvider } from "../layout/tasks";
import Preprocessing from "./Preprocessing";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    describeTask: vi.fn(),
    taskEDA: vi.fn(),
    partitionDrift: vi.fn(),
    imputePartition: vi.fn(),
    clipOutliers: vi.fn(),
    deduplicatePartition: vi.fn(),
    encodingPreview: vi.fn(),
    duplicateAnalysis: vi.fn(),
    edaReportMarkdown: vi.fn(),
    edaReportArchive: vi.fn(),
  };
});

const mocked = {
  describeTask: vi.mocked(api.describeTask),
  taskEDA: vi.mocked(api.taskEDA),
};

function LocationProbe() {
  const location = useLocation();
  return <div data-testid="location">{location.pathname + location.search}</div>;
}

function renderPage(initialPath = "/preprocessing") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <MemoryRouter initialEntries={[initialPath]}>
          <LocationProbe />
          <Routes>
            <Route path="/preprocessing" element={<Preprocessing />} />
          </Routes>
        </MemoryRouter>
      </TaskProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();
  mocked.describeTask.mockResolvedValue({
    config: { target: "label", ignored_columns: [] },
    partitions: [
      { name: "train", rows: 120, columns: ["a", "b", "label"], sha256: "abc123" },
      { name: "calibration", rows: 40, columns: ["a", "b", "label"], sha256: "def456" },
    ],
  });
  mocked.taskEDA.mockResolvedValue({
    overview: { rows: 120, columns: 3 },
    quality_flags: { flags: [], duplicates: {}, interpretation: "No flags." },
    missing_mechanism: { mcar: {}, shifts: [] },
    formal_tests: { columns: [] },
    type_audit: { issues: [] },
  });
});

afterEach(() => {
  cleanup();
});

describe("URL-synced tabs", () => {
  it("boots on the tab named by the query string and requests its EDA tier", async () => {
    renderPage("/preprocessing?tab=quality");

    const qualityTab = await screen.findByRole("tab", { name: "Quality & missingness" });
    expect(qualityTab.getAttribute("aria-selected")).toBe("true");
    expect(screen.getByRole("tab", { name: "Overview" }).getAttribute("aria-selected")).toBe("false");
    expect(screen.getByTestId("location").textContent).toBe("/preprocessing?tab=quality");

    await waitFor(() =>
      expect(mocked.taskEDA).toHaveBeenCalledWith("toy", "train", { tier: 2, max_rows: 5000 }),
    );
    expect(await screen.findByText("Quality flags")).toBeTruthy();
    expect(screen.queryByText("Materialise clipped partition")).toBeNull();
  });

  it("writes the clicked tab to the URL and mounts only the transform panel", async () => {
    renderPage("/preprocessing?tab=overview");
    const overviewTab = await screen.findByRole("tab", { name: "Overview" });
    expect(overviewTab.getAttribute("aria-selected")).toBe("true");
    await waitFor(() => expect(mocked.taskEDA).toHaveBeenCalledTimes(1));

    const user = userEvent.setup();
    await user.click(screen.getByRole("tab", { name: "Transform" }));

    expect(screen.getByTestId("location").textContent).toBe("/preprocessing?tab=transform");
    expect(screen.getByRole("tab", { name: "Transform" }).getAttribute("aria-selected")).toBe(
      "true",
    );
    // Transform controls are mounted; the EDA-driven panels are not and no new EDA call fires.
    expect(await screen.findByText("Materialise clipped partition")).toBeTruthy();
    expect(screen.queryByText("Quality flags")).toBeNull();
    expect(mocked.taskEDA).toHaveBeenCalledTimes(1);
  });

  it("falls back to overview for an unknown tab value", async () => {
    renderPage("/preprocessing?tab=bogus");

    const overviewTab = await screen.findByRole("tab", { name: "Overview" });
    expect(overviewTab.getAttribute("aria-selected")).toBe("true");
    await waitFor(() => expect(mocked.taskEDA).toHaveBeenCalledTimes(1));
    expect(screen.getByRole("tab", { name: "Stability & drift" }).getAttribute("aria-selected")).toBe(
      "false",
    );
  });
});

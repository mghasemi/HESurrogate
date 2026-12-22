/**
 * P8.1 — Registry: architecture-mismatch promotion guard.
 *
 * A `server.zip` is machine code for one os/arch/device triple. When the working
 * version was compiled for another host the page must show MISMATCH, disable
 * promotion to production (but keep staging reachable), and offer the recompile
 * remedy. Promotion with approvers must send the parsed approver list.
 */

import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";

import * as api from "../api";
import type { RegistryTaskResponse } from "../api";
import { TaskProvider } from "../layout/tasks";
import Registry from "./Registry";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    registryTask: vi.fn(),
    promoteVersion: vi.fn(),
    recompileVersion: vi.fn(),
    rollbackVersion: vi.fn(),
    setNamedAlias: vi.fn(),
    deleteNamedAlias: vi.fn(),
  };
});

const mocked = {
  registryTask: vi.mocked(api.registryTask),
  promoteVersion: vi.mocked(api.promoteVersion),
  recompileVersion: vi.mocked(api.recompileVersion),
};

const HOST = { os: "linux", arch: "x86_64", device: "cpu" };

function registryFixture(target: Record<string, unknown>): RegistryTaskResponse {
  return {
    task_name: "toy",
    host: HOST,
    versions: {
      "v1-tree": {
        version: "v1-tree",
        state: "production",
        estimator: "DecisionTreeClassifier",
        target,
        manifest_digest: "abcdef1234567890",
        created_at: "2026-12-21T00:00:00Z",
      },
    },
    aliases: { production: "v1-tree", latest: "v1-tree" },
    named_aliases: { baseline: { model_version: "v1-tree" } },
    history: [],
    audit: [],
  };
}

function renderPage() {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <TaskProvider>
        <Registry />
      </TaskProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  localStorage.setItem("hesurrogate_task", "toy");
  api.clearNotifications();

  mocked.registryTask.mockResolvedValue(
    registryFixture({ os: "linux", arch: "arm64", device: "cpu" }),
  );
  mocked.promoteVersion.mockResolvedValue({
    task_name: "toy",
    version: "v1-tree",
    state: "staging",
    host: HOST,
    target: { os: "linux", arch: "arm64", device: "cpu" },
    approvers: ["alice", "bob"],
    required_approvals: 2,
    approvals_recorded: 2,
    cross_architecture_record_only: false,
    note: "promoted",
  });
  mocked.recompileVersion.mockResolvedValue({
    task_name: "toy",
    from_version: "v1-tree",
    version: "v1-tree-recompiled",
    target: HOST,
    metrics: { accuracy_simulated: 0.9 },
  });
});

afterEach(() => {
  cleanup();
});

describe("architecture-mismatch promotion guard", () => {
  it("shows MISMATCH, blocks production promotion, but leaves staging promotable", async () => {
    renderPage();
    expect(await screen.findByText("MISMATCH")).toBeTruthy();
    expect(screen.getByText("differs on arch")).toBeTruthy();
    expect(screen.getByRole("heading", { name: "Recompile for server architecture" })).toBeTruthy();
    expect(
      screen.getByRole("button", { name: "Recompile for Server Architecture" }),
    ).toBeTruthy();

    const user = userEvent.setup();
    const stateSelect = screen.getByLabelText("state");
    const promote = screen.getByRole("button", { name: /Promote v1-tree/ }) as HTMLButtonElement;

    // Default promote state is staging: allowed even on a mismatched circuit.
    expect(stateSelect).toHaveProperty("value", "staging");
    expect(promote.disabled).toBe(false);

    await user.selectOptions(stateSelect, "production");
    const productionButton = screen.getByRole("button", {
      name: /Promote v1-tree → production/,
    }) as HTMLButtonElement;
    expect(productionButton.disabled).toBe(true);
    expect(await screen.findByText(/compiled for .* but this host is/)).toBeTruthy();
    const crossArch = screen.getByRole("checkbox", {
      name: /allow_cross_architecture/,
    }) as HTMLInputElement;
    expect(crossArch.disabled).toBe(true);

    // Back to staging: enabled again, and approvers are serialized as unique names.
    await user.selectOptions(stateSelect, "staging");
    const stagingButton = screen.getByRole("button", {
      name: /Promote v1-tree → staging/,
    }) as HTMLButtonElement;
    expect(stagingButton.disabled).toBe(false);

    await user.type(screen.getByLabelText(/approvers/), "alice, bob alice");
    await user.clear(screen.getByLabelText("required_approvals"));
    await user.type(screen.getByLabelText("required_approvals"), "2");
    await user.click(stagingButton);

    await waitFor(() => expect(mocked.promoteVersion).toHaveBeenCalledTimes(1));
    expect(mocked.promoteVersion).toHaveBeenCalledWith("toy", "v1-tree", {
      state: "staging",
      allow_cross_architecture: false,
      approvers: ["alice", "bob"],
      required_approvals: 2,
    });
    expect(await screen.findByText(/approvals recorded: 2/)).toBeTruthy();
  });

  it("offers recompile on mismatch and posts the partition and new version", async () => {
    renderPage();
    await screen.findByText("MISMATCH");

    const user = userEvent.setup();
    await user.type(screen.getByLabelText("new_version (blank = generated)"), "v1-tree-host");
    await user.click(screen.getByRole("button", { name: "Recompile for Server Architecture" }));

    await waitFor(() => expect(mocked.recompileVersion).toHaveBeenCalledTimes(1));
    expect(mocked.recompileVersion).toHaveBeenCalledWith("toy", "v1-tree", {
      partition: "calibration",
      new_version: "v1-tree-host",
    });
    expect(await screen.findByText(/Recompiled v1-tree/)).toBeTruthy();
    expect(await screen.findByText("v1-tree-recompiled")).toBeTruthy();
  });

  it("allows production promotion when the bundle target matches the host", async () => {
    mocked.registryTask.mockResolvedValue(registryFixture(HOST));
    renderPage();

    expect(await screen.findByText("MATCH")).toBeTruthy();
    expect(screen.queryByRole("heading", { name: "Recompile for server architecture" })).toBeNull();

    const user = userEvent.setup();
    await user.selectOptions(screen.getByLabelText("state"), "production");
    const productionButton = screen.getByRole("button", {
      name: /Promote v1-tree → production/,
    }) as HTMLButtonElement;
    expect(productionButton.disabled).toBe(false);
    expect(screen.queryByText(/compiled for .* but this host is/)).toBeNull();
  });
});

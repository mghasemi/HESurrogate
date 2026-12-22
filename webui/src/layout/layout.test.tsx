import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { act, cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import { MemoryRouter, Route, Routes } from "react-router-dom";

import * as api from "../api";
import NotificationRegion from "./NotificationRegion";
import Shell from "./Shell";
import { AuthProvider } from "./auth";
import { TaskProvider } from "./tasks";

vi.mock("../api", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../api")>();
  return {
    ...actual,
    authStatus: vi.fn(),
    me: vi.fn(),
    login: vi.fn(),
    logout: vi.fn(),
    listTasks: vi.fn(),
    listActiveJobs: vi.fn(),
    health: vi.fn(),
    ready: vi.fn(),
    registryTask: vi.fn(),
  };
});

const mocked = {
  authStatus: vi.mocked(api.authStatus),
  me: vi.mocked(api.me),
  login: vi.mocked(api.login),
  logout: vi.mocked(api.logout),
  listTasks: vi.mocked(api.listTasks),
  listActiveJobs: vi.mocked(api.listActiveJobs),
  health: vi.mocked(api.health),
  ready: vi.mocked(api.ready),
  registryTask: vi.mocked(api.registryTask),
};

const principal = {
  user_id: 1,
  username: "mehdi",
  is_admin: true,
  source: "session" as const,
  user: {
    user_id: 1,
    username: "mehdi",
    is_active: true,
    created_at: "2026-12-21T00:00:00Z",
    updated_at: "2026-12-21T00:00:00Z",
    is_admin: true,
  },
};

function unauthorised(): api.ApiError {
  return new api.ApiError({
    status: 401,
    code: "unauthenticated",
    message: "Authentication required",
    method: "GET",
    path: "/api/auth/me",
  });
}

function renderShell(initialPath = "/") {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } });
  return render(
    <QueryClientProvider client={client}>
      <AuthProvider>
        <TaskProvider>
          <MemoryRouter initialEntries={[initialPath]}>
            <Routes>
              <Route element={<Shell />}>
                <Route index element={<p>PAGE CONTENT</p>} />
                <Route path="jobs" element={<p>JOBS PAGE</p>} />
              </Route>
            </Routes>
          </MemoryRouter>
        </TaskProvider>
      </AuthProvider>
    </QueryClientProvider>,
  );
}

beforeEach(() => {
  localStorage.clear();
  api.clearNotifications();
  mocked.authStatus.mockResolvedValue({
    auth_enforced: false,
    login_available: true,
    bootstrap_required: false,
    session_ttl_seconds: 3600,
  });
  mocked.me.mockResolvedValue({
    user_id: null,
    username: "anonymous",
    is_admin: false,
    source: "anonymous",
  });
  mocked.listTasks.mockResolvedValue({ tasks: ["toy", "wine"] });
  mocked.listActiveJobs.mockResolvedValue({ jobs: [], count: 0 });
  mocked.health.mockResolvedValue({
    status: "ok",
    version: "0.1.0.dev0",
    state_dir: "/tmp",
    registry_root: null,
    runtime_mounted: false,
  });
  mocked.ready.mockResolvedValue({
    status: "ready",
    version: "0.1.0.dev0",
    checks: { storage_writable: true, compiler_linker: true, registry_root: true },
    environment: {
      python: "3.11.15",
      platform: "linux",
      machine: "x86_64",
      target: { os: "linux", arch: "x86_64", device: "cpu", machine: "x86_64" },
      linker: "/usr/bin/ld",
      packages: { "concrete-ml": "1.9.0", "concrete-python": "2.10.0" },
    },
    storage: { root: "/tmp", registry: "/tmp/registry" },
    auth_enforced: false,
    job: { isolation: "process", timeout_s: 3600 },
  });
  mocked.registryTask.mockResolvedValue({
    task_name: "toy",
    host: {},
    versions: {},
    aliases: { latest: "v1", production: "v1" },
    named_aliases: {},
    history: [],
  });
  mocked.login.mockResolvedValue({
    user: {
      user_id: 1,
      username: "mehdi",
      is_active: true,
      created_at: "2026-12-21T00:00:00Z",
      updated_at: "2026-12-21T00:00:00Z",
      is_admin: true,
    },
    expires_in: 3600,
  });
  mocked.logout.mockResolvedValue({ ok: true });
});

afterEach(() => {
  cleanup();
});

describe("auth gate", () => {
  it("renders the shell in open mode (no auth enforced)", async () => {
    renderShell();
    expect(await screen.findByText("PAGE CONTENT")).toBeTruthy();
    expect(screen.getByRole("link", { name: "Dashboard" })).toBeTruthy();
    expect(screen.getByText("no auth")).toBeTruthy();
    expect(screen.queryByText("Sign in")).toBeNull();
  });

  it("blocks every route and shows sign-in when auth is enforced and the caller is anonymous", async () => {
    mocked.authStatus.mockResolvedValue({
      auth_enforced: true,
      login_available: true,
      bootstrap_required: false,
      session_ttl_seconds: 3600,
    });
    mocked.me.mockRejectedValue(unauthorised());

    renderShell();
    expect(await screen.findByRole("heading", { name: "Sign in" })).toBeTruthy();
    expect(screen.queryByText("PAGE CONTENT")).toBeNull();
    expect(screen.queryByRole("link", { name: "Dashboard" })).toBeNull();

    // After a successful login the session cookie resolves to a principal.
    mocked.me.mockResolvedValue(principal);
    const user = userEvent.setup();
    await user.type(screen.getByLabelText("Username"), "mehdi");
    await user.type(screen.getByLabelText("Password"), "secret-pass");
    await user.click(screen.getByRole("button", { name: "Sign in" }));

    expect(mocked.login).toHaveBeenCalledWith("mehdi", "secret-pass");
    expect(await screen.findByText("PAGE CONTENT")).toBeTruthy();
  });

  it("accepts an API key from the sign-in screen and persists it", async () => {
    mocked.authStatus.mockResolvedValue({
      auth_enforced: true,
      login_available: true,
      bootstrap_required: false,
      session_ttl_seconds: 3600,
    });
    mocked.me.mockRejectedValueOnce(unauthorised());
    mocked.me.mockResolvedValue({ ...principal, source: "api_key" });

    renderShell();
    await screen.findByRole("heading", { name: "Sign in" });

    const user = userEvent.setup();
    await user.type(screen.getByLabelText(/API key \(personal key/), "hsk_demo");
    await user.click(screen.getByRole("button", { name: "Use API key" }));

    await waitFor(() => expect(screen.getByText("PAGE CONTENT")).toBeTruthy());
    expect(localStorage.getItem("hesurrogate_api_key")).toBe("hsk_demo");
    expect(mocked.login).not.toHaveBeenCalled();
  });

  it("shows bootstrap instructions instead of the form when no accounts exist", async () => {
    mocked.authStatus.mockResolvedValue({
      auth_enforced: true,
      login_available: false,
      bootstrap_required: true,
      session_ttl_seconds: 3600,
    });
    mocked.me.mockRejectedValue(unauthorised());

    renderShell();
    expect(await screen.findByText(/No accounts exist yet/)).toBeTruthy();
    expect(screen.queryByLabelText("Username")).toBeNull();
    expect(screen.getByText(/HESURROGATE_ADMIN_USERNAME/)).toBeTruthy();
  });
});

describe("app shell", () => {
  it("renders the grouped sidebar and the top bar pills", async () => {
    mocked.listActiveJobs.mockResolvedValue({
      jobs: [{ job_id: "j1", task_name: "toy", kind: "fhe_experiment", status: "running", created_at: "", updated_at: "" }],
      count: 2,
    });
    renderShell();
    await screen.findByText("PAGE CONTENT");

    for (const group of ["Overview", "1. Data", "2. Model", "3. Release", "4. Operate", "System"]) {
      expect(screen.getByText(group)).toBeTruthy();
    }
    expect(screen.getByRole("link", { name: "Encrypted Inference" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Evaluation Keys" })).toBeTruthy();
    expect(screen.getByRole("link", { name: "Settings / Audit" })).toBeTruthy();

    expect(await screen.findByText("2 jobs active")).toBeTruthy();
    expect(await screen.findByText("API online")).toBeTruthy();
    expect(await screen.findByText("x86_64 · CPU")).toBeTruthy();
  });

  it("selects a task, persists it and shows the serving pill from the production alias", async () => {
    renderShell();
    await screen.findByText("PAGE CONTENT");
    await screen.findByRole("option", { name: "toy" });
    const user = userEvent.setup();
    const picker = screen.getByLabelText("Task") as HTMLSelectElement;
    await user.selectOptions(picker, "toy");

    expect(localStorage.getItem("hesurrogate_task")).toBe("toy");
    expect(await screen.findByText("Serving v1 · toy")).toBeTruthy();
  });

  it("adds a new task from the picker and keeps it selectable", async () => {
    renderShell();
    await screen.findByText("PAGE CONTENT");
    const user = userEvent.setup();
    const picker = screen.getByLabelText("Task") as HTMLSelectElement;
    await user.selectOptions(picker, "__new_task__");

    const input = await screen.findByLabelText("New task name");
    await user.type(input, "fresh-task{Enter}");

    expect(localStorage.getItem("hesurrogate_task")).toBe("fresh-task");
    expect(screen.getByLabelText("Task")).toHaveProperty("value", "fresh-task");
  });

  it("shows the signed-in identity menu and signs out", async () => {
    mocked.authStatus.mockResolvedValue({
      auth_enforced: true,
      login_available: true,
      bootstrap_required: false,
      session_ttl_seconds: 3600,
    });
    mocked.me.mockResolvedValue(principal);
    renderShell();
    await screen.findByText("PAGE CONTENT");

    expect(screen.getByText("mehdi · admin")).toBeTruthy();
    const user = userEvent.setup();
    await user.click(screen.getByText("mehdi · admin"));
    await user.click(screen.getByRole("button", { name: "Sign out" }));
    expect(mocked.logout).toHaveBeenCalledTimes(1);
  });
});

describe("notification region", () => {
  it("renders pushed notifications and dismisses them", async () => {
    render(<NotificationRegion />);
    act(() => {
      api.notify("error", "boom", { status: 409, code: "conflict", requestId: "req-1" });
    });
    expect(screen.getByText("boom")).toBeTruthy();
    expect(screen.getByText(/409 conflict/)).toBeTruthy();
    expect(screen.getByText("request req-1")).toBeTruthy();

    const user = userEvent.setup();
    await user.click(screen.getByRole("button", { name: 'Dismiss "boom"' }));
    expect(screen.queryByText("boom")).toBeNull();
  });
});

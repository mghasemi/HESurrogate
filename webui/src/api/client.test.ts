import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  ApiError,
  clearNotifications,
  getNotifications,
  get,
  post,
  requestBlob,
  requestForm,
  requestText,
  setApiBase,
  setApiKey,
  subscribeNotifications,
} from "./index";

function fakeResponse(init: {
  status?: number;
  statusText?: string;
  body?: string;
  headers?: Record<string, string>;
  blob?: Blob;
}): Response {
  const status = init.status ?? 200;
  const headers = new Headers(init.headers ?? {});
  return {
    ok: status >= 200 && status < 300,
    status,
    statusText: init.statusText ?? "",
    headers,
    text: async () => init.body ?? "",
    json: async () => JSON.parse(init.body ?? "null"),
    blob: async () => init.blob ?? new Blob([init.body ?? ""]),
  } as unknown as Response;
}

const fetchMock = vi.fn();

beforeEach(() => {
  localStorage.clear();
  clearNotifications();
  setApiBase("");
  setApiKey("");
  vi.stubGlobal("fetch", fetchMock);
  fetchMock.mockReset();
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("request wrapper", () => {
  it("attaches X-API-Key, credentials and query params, and parses JSON", async () => {
    setApiKey("hsk_test");
    fetchMock.mockResolvedValue(fakeResponse({ body: JSON.stringify({ status: "ok" }) }));

    const result = await get<{ status: string }>("/api/jobs", {
      query: { task_name: "toy", limit: 5, skip: undefined },
    });

    expect(result).toEqual({ status: "ok" });
    expect(fetchMock).toHaveBeenCalledTimes(1);
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("/api/jobs?task_name=toy&limit=5");
    expect(init.method).toBe("GET");
    expect(init.credentials).toBe("include");
    expect((init.headers as Record<string, string>)["X-API-Key"]).toBe("hsk_test");
    expect(init.body).toBeUndefined();
  });

  it("sends JSON bodies on POST with Content-Type", async () => {
    fetchMock.mockResolvedValue(fakeResponse({ body: JSON.stringify({ job_id: "j1" }) }));
    await post<{ job_id: string }>("/api/jobs/x/stop", { mode: "pause" });
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ mode: "pause" }));
    expect((init.headers as Record<string, string>)["Content-Type"]).toBe("application/json");
  });

  it("parses the standard envelope into ApiError and emits a toast notification", async () => {
    fetchMock.mockResolvedValue(
      fakeResponse({
        status: 404,
        statusText: "Not Found",
        body: JSON.stringify({
          detail: "No job 'abc' found",
          status: 404,
          error: "not_found",
          request_id: "req-abc",
        }),
        headers: { "X-Reason": "missing-job" },
      }),
    );
    const seen: unknown[] = [];
    const unsubscribe = subscribeNotifications((items) => seen.push(items));

    await expect(get("/api/jobs/abc")).rejects.toMatchObject({
      name: "ApiError",
      status: 404,
      code: "not_found",
      message: "No job 'abc' found",
      requestId: "req-abc",
      reason: "missing-job",
    });
    unsubscribe();

    const notifications = getNotifications();
    expect(notifications).toHaveLength(1);
    expect(notifications[0]).toMatchObject({
      level: "error",
      status: 404,
      code: "not_found",
      requestId: "req-abc",
      message: "No job 'abc' found",
    });
    expect(seen).toHaveLength(1);
  });

  it.each([
    [401, "unauthenticated"],
    [403, "forbidden"],
    [409, "conflict"],
    [413, "payload_too_large"],
    [422, "unprocessable_entity"],
  ])("maps HTTP %i (%s) to a typed ApiError", async (status, code) => {
    fetchMock.mockResolvedValue(
      fakeResponse({
        status,
        body: JSON.stringify({ detail: "refused", status, error: code, request_id: "r" }),
      }),
    );
    await expect(get("/api/x")).rejects.toMatchObject({ status, code, message: "refused" });
    expect(getNotifications()).toHaveLength(1);
  });

  it("silences the notification when silent is true", async () => {
    fetchMock.mockResolvedValue(
      fakeResponse({
        status: 422,
        body: JSON.stringify({
          detail: [{ loc: ["body", "name"], msg: "Field required" }],
          status: 422,
          error: "unprocessable_entity",
          request_id: "r",
        }),
      }),
    );
    const error = await get("/api/x", { silent: true }).catch((e: unknown) => e);
    expect(error).toBeInstanceOf(ApiError);
    expect((error as ApiError).message).toBe("name: Field required");
    expect(getNotifications()).toHaveLength(0);
  });

  it("wraps a fetch rejection as a network_error ApiError and notifies", async () => {
    fetchMock.mockRejectedValue(new TypeError("Failed to fetch"));
    setApiBase("http://127.0.0.1:8013");
    await expect(get("/api/health")).rejects.toMatchObject({
      status: 0,
      code: "network_error",
    });
    expect(getNotifications()[0]?.message).toContain("http://127.0.0.1:8013");
  });
});

describe("multipart and binary helpers", () => {
  it("requestForm does not set Content-Type (the browser owns the boundary)", async () => {
    setApiKey("hsk_test");
    fetchMock.mockResolvedValue(fakeResponse({ body: JSON.stringify({ key_uid: "k1" }) }));
    const form = new FormData();
    form.append("name", "value");

    const result = await requestForm<{ key_uid: string }>("/api/keys/toy/production", form);

    expect(result).toEqual({ key_uid: "k1" });
    const [, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(init.method).toBe("POST");
    expect(init.body).toBe(form);
    expect((init.headers as Record<string, string>)["Content-Type"]).toBeUndefined();
    expect((init.headers as Record<string, string>)["X-API-Key"]).toBe("hsk_test");
  });

  it("requestBlob returns the blob, headers and filename from Content-Disposition", async () => {
    fetchMock.mockResolvedValue(
      fakeResponse({
        body: "",
        blob: new Blob(["ciphertext"]),
        headers: {
          "Content-Disposition": 'attachment; filename="toy-production-client.zip"',
          "X-FHE-Execution-Ms": "12.5",
        },
      }),
    );

    const result = await requestBlob("/api/models/toy/production/client-specs");

    expect(result.filename).toBe("toy-production-client.zip");
    expect(result.headers.get("X-FHE-Execution-Ms")).toBe("12.5");
    expect(await result.blob.text()).toBe("ciphertext");
  });

  it("requestText returns markdown without JSON parsing", async () => {
    fetchMock.mockResolvedValue(fakeResponse({ body: "# Bundle report" }));
    await expect(requestText("/api/bundles/toy/v1/report.md")).resolves.toBe("# Bundle report");
  });
});

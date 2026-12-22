import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

import {
  jobLogs,
  jobStreamUrl,
  openJobStream,
  setApiBase,
  setApiKey,
  stopJob,
} from "./index";

class FakeWebSocket {
  static instances: FakeWebSocket[] = [];
  url: string;
  onopen: (() => void) | null = null;
  onmessage: ((event: { data: string }) => void) | null = null;
  onclose: (() => void) | null = null;
  closed = false;

  constructor(url: string) {
    this.url = url;
    FakeWebSocket.instances.push(this);
  }

  close(): void {
    this.closed = true;
  }

  emit(data: unknown): void {
    this.onmessage?.({ data: typeof data === "string" ? data : JSON.stringify(data) });
  }
}

const fetchMock = vi.fn();

function jsonResponse(body: unknown): Response {
  return {
    ok: true,
    status: 200,
    statusText: "OK",
    headers: new Headers(),
    text: async () => JSON.stringify(body),
  } as unknown as Response;
}

beforeEach(() => {
  localStorage.clear();
  FakeWebSocket.instances = [];
  setApiBase("http://127.0.0.1:8013");
  setApiKey("");
  fetchMock.mockReset();
  vi.stubGlobal("fetch", fetchMock);
  vi.stubGlobal("WebSocket", FakeWebSocket);
});

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("job endpoints", () => {
  it("stopJob posts the mode to /api/jobs/{id}/stop", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ job_id: "j1", status: "paused" }));
    await stopJob("j1", "pause");
    const [url, init] = fetchMock.mock.calls[0] as [string, RequestInit];
    expect(url).toBe("http://127.0.0.1:8013/api/jobs/j1/stop");
    expect(init.method).toBe("POST");
    expect(init.body).toBe(JSON.stringify({ mode: "pause" }));
  });

  it("jobLogs passes the severity and pagination filters as query params", async () => {
    fetchMock.mockResolvedValue(jsonResponse({ entries: [], counts: {}, total: 0 }));
    await jobLogs("j1", { level: "WARNING", limit: 50, since_seq: 7, query: "overflow" });
    const [url] = fetchMock.mock.calls[0] as [string];
    expect(url).toContain("http://127.0.0.1:8013/api/jobs/j1/logs?");
    expect(url).toContain("level=WARNING");
    expect(url).toContain("limit=50");
    expect(url).toContain("since_seq=7");
    expect(url).toContain("query=overflow");
  });
});

describe("job WebSocket stream", () => {
  it("builds the stream URL with the API key as api_key", () => {
    setApiKey("hsk_ws");
    expect(jobStreamUrl("job 1")).toBe(
      "ws://127.0.0.1:8013/api/jobs/job%201/stream?api_key=hsk_ws",
    );
  });

  it("delivers JobRecord frames and server error frames and closes on unsubscribe", () => {
    const records: unknown[] = [];
    const errors: string[] = [];
    const unsubscribe = openJobStream("j1", {
      onRecord: (record) => records.push(record),
      onError: (message) => errors.push(message),
    });

    const socket = FakeWebSocket.instances[0];
    expect(socket.url).toContain("/api/jobs/j1/stream");

    socket.emit({ job_id: "j1", status: "running", task_name: "toy" });
    socket.emit({ error: "job not found" });
    socket.emit("not json");
    expect(records).toEqual([{ job_id: "j1", status: "running", task_name: "toy" }]);
    expect(errors).toEqual(["job not found"]);

    unsubscribe();
    expect(socket.closed).toBe(true);
  });
});

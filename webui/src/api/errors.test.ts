import { describe, expect, it } from "vitest";

import {
  ApiError,
  buildApiError,
  formatDetail,
  HTTP_STATUS_CODES,
  networkApiError,
  parseErrorEnvelope,
} from "./errors";

function envelope(status: number, detail: unknown, error?: string, requestId = "req-123"): string {
  return JSON.stringify({
    detail,
    status,
    error: error ?? HTTP_STATUS_CODES[status] ?? "http_error",
    request_id: requestId,
  });
}

describe("standard error envelope mapping", () => {
  it.each([
    [400, "bad_request", "Invalid request body"],
    [401, "unauthenticated", "Authentication required"],
    [403, "forbidden", "This key belongs to another user"],
    [404, "not_found", "No job 'abc' found"],
    [409, "conflict", "Job is not running in this API process"],
    [413, "payload_too_large", "request body is 600 bytes; the limit is 512"],
    [422, "unprocessable_entity", "target column is not a column of any partition"],
  ] as const)("maps HTTP %i to status, code, message and request id", (status, code, detail) => {
    const error = buildApiError({
      status,
      statusText: "Error",
      body: envelope(status, detail, code),
      method: "POST",
      path: "/api/experiments/t/run",
    });
    expect(error).toBeInstanceOf(ApiError);
    expect(error.status).toBe(status);
    expect(error.code).toBe(code);
    expect(error.message).toBe(detail);
    expect(error.requestId).toBe("req-123");
    expect(error.summary()).toContain(`POST /api/experiments/t/run → ${status} ${code}`);
  });

  it("renders FastAPI 422 validation lists as field: message pairs", () => {
    const body = envelope(422, [
      { loc: ["body", "username"], msg: "Field required", type: "missing" },
      { loc: ["body", "password"], msg: "String should have at least 8 characters" },
    ]);
    const error = buildApiError({ status: 422, body, method: "POST", path: "/api/auth/login" });
    expect(error.code).toBe("unprocessable_entity");
    expect(error.message).toBe(
      "username: Field required; password: String should have at least 8 characters",
    );
    expect(Array.isArray(error.detail)).toBe(true);
  });

  it("carries the X-Reason refusal code and header request id", () => {
    const body = JSON.stringify({ detail: "dataset-unusable", status: 422, error: "unprocessable_entity" });
    const error = buildApiError({
      status: 422,
      body,
      reason: "dataset-unusable",
      requestId: "hdr-99",
      method: "POST",
      path: "/api/experiments/t/run",
    });
    expect(error.reason).toBe("dataset-unusable");
    expect(error.requestId).toBe("hdr-99");
  });

  it("falls back to the status message when the body is not an envelope", () => {
    const error = buildApiError({
      status: 502,
      statusText: "Bad Gateway",
      body: "<html>Bad Gateway</html>",
      method: "GET",
      path: "/api/health",
    });
    expect(error.code).toBe("http_error");
    expect(error.message).toBe("<html>Bad Gateway</html>");
    expect(error.status).toBe(502);

    const empty = buildApiError({ status: 401, body: "", statusText: "Unauthorized", method: "GET", path: "/api/auth/me" });
    expect(empty.code).toBe("unauthenticated");
    expect(empty.message).toBe("Authentication required: sign in or configure an API key.");
  });
});

describe("parseErrorEnvelope / formatDetail", () => {
  it("returns null for non-JSON and array bodies", () => {
    expect(parseErrorEnvelope("not json")).toBeNull();
    expect(parseErrorEnvelope("[1,2,3]")).toBeNull();
    expect(parseErrorEnvelope("")).toBeNull();
    expect(parseErrorEnvelope(null)).toBeNull();
  });

  it("extracts only envelope fields and ignores unrelated keys", () => {
    expect(parseErrorEnvelope(JSON.stringify({ detail: "x", status: 403, error: "forbidden", request_id: null, extra: 1 }))).toEqual({
      detail: "x",
      status: 403,
      error: "forbidden",
      request_id: null,
    });
  });

  it("formats strings, objects and empty details", () => {
    expect(formatDetail("plain")).toBe("plain");
    expect(formatDetail({ code: "x" })).toBe('{"code":"x"}');
    expect(formatDetail(null)).toBeNull();
    expect(formatDetail([])).toBeNull();
  });
});

describe("networkApiError", () => {
  it("wraps a fetch failure as status 0 network_error", () => {
    const error = networkApiError("GET", "/api/health", "http://127.0.0.1:8013", new TypeError("Failed to fetch"));
    expect(error.status).toBe(0);
    expect(error.code).toBe("network_error");
    expect(error.message).toContain("http://127.0.0.1:8013");
    expect(error.message).toContain("Failed to fetch");
  });
});

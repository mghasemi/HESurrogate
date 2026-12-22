import { beforeEach, describe, expect, it, vi } from "vitest";

import {
  apiUrl,
  authHeaders,
  getApiBase,
  getApiKey,
  setApiBase,
  setApiKey,
  websocketUrl,
} from "./config";

beforeEach(() => {
  localStorage.clear();
  vi.unstubAllEnvs();
});

describe("API base resolution", () => {
  it("is same-origin (empty) by default", () => {
    expect(getApiBase()).toBe("");
    expect(apiUrl("/api/health")).toBe("/api/health");
  });

  it("uses the VITE_API_BASE_URL fallback when localStorage has no override", () => {
    vi.stubEnv("VITE_API_BASE_URL", "http://api.example.test/");
    expect(getApiBase()).toBe("http://api.example.test");
    expect(apiUrl("/api/ready")).toBe("http://api.example.test/api/ready");
  });

  it("lets the localStorage override win and strips trailing slashes", () => {
    vi.stubEnv("VITE_API_BASE_URL", "http://api.example.test");
    setApiBase("https://hesurrogate.local///");
    expect(getApiBase()).toBe("https://hesurrogate.local");
    expect(localStorage.getItem("hesurrogate_api_base")).toBe("https://hesurrogate.local");

    setApiBase("");
    expect(localStorage.getItem("hesurrogate_api_base")).toBeNull();
    expect(getApiBase()).toBe("http://api.example.test");
  });
});

describe("API key", () => {
  it("is empty by default and sent as X-API-Key when set", () => {
    expect(getApiKey()).toBe("");
    expect(authHeaders()).toEqual({});

    setApiKey("  hsk_secret  ");
    expect(getApiKey()).toBe("hsk_secret");
    expect(authHeaders()).toEqual({ "X-API-Key": "hsk_secret" });

    setApiKey("");
    expect(authHeaders()).toEqual({});
  });
});

describe("websocketUrl", () => {
  it("upgrades http to ws and appends the api_key query parameter", () => {
    setApiBase("http://127.0.0.1:8013");
    setApiKey("hsk_abc 123");
    expect(websocketUrl("/api/jobs/xyz/stream")).toBe(
      "ws://127.0.0.1:8013/api/jobs/xyz/stream?api_key=hsk_abc%20123",
    );
  });

  it("upgrades https to wss and joins an existing query string with &", () => {
    setApiBase("https://hesurrogate.example.com");
    setApiKey("hsk_key");
    expect(websocketUrl("/api/jobs/xyz/stream?since_seq=3")).toBe(
      "wss://hesurrogate.example.com/api/jobs/xyz/stream?since_seq=3&api_key=hsk_key",
    );
  });

  it("omits the query parameter when no key is configured", () => {
    setApiBase("http://127.0.0.1:8013");
    expect(websocketUrl("/api/jobs/xyz/stream")).toBe("ws://127.0.0.1:8013/api/jobs/xyz/stream");
  });

  it("falls back to the page origin when no base is configured", () => {
    const url = websocketUrl("/api/jobs/xyz/stream");
    expect(url.startsWith("ws://")).toBe(true);
    expect(url).toContain("/api/jobs/xyz/stream");
  });
});

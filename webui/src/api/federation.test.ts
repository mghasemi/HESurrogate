/**
 * Contract tests for the federation API module: import upload multipart part,
 * aggregation body pass-through and provenance endpoints.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";

import * as client from "./client";
import {
  aggregateFederation,
  deleteFederationImport,
  getFederationAggregation,
  getFederationImport,
  listFederationAggregations,
  listFederationImports,
  uploadModelCard,
} from "./federation";

vi.mock("./client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./client")>();
  return {
    ...actual,
    del: vi.fn(),
    get: vi.fn(),
    post: vi.fn(),
    requestForm: vi.fn(),
  };
});

const mocked = {
  del: vi.mocked(client.del),
  get: vi.mocked(client.get),
  post: vi.mocked(client.post),
  requestForm: vi.mocked(client.requestForm),
};

describe("federation API module", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocked.get.mockResolvedValue({} as never);
    mocked.post.mockResolvedValue({} as never);
    mocked.del.mockResolvedValue({} as never);
    mocked.requestForm.mockResolvedValue({} as never);
  });

  it("uploads a model card as multipart file to the encoded task path", async () => {
    const file = new File(["zip-bytes"], "party-a.modelcard", {
      type: "application/octet-stream",
    });
    await uploadModelCard("my task", file);
    expect(mocked.requestForm).toHaveBeenCalledTimes(1);
    const [path, form] = mocked.requestForm.mock.calls[0] as [string, FormData];
    expect(path).toBe("/api/federation/my%20task/imports");
    const uploaded = form.get("file");
    expect(uploaded).toBeInstanceOf(File);
    expect((uploaded as File).name).toBe("party-a.modelcard");
  });

  it("lists imports and aggregation drafts for the task", async () => {
    await listFederationImports("retro");
    await listFederationAggregations("retro");
    expect(mocked.get).toHaveBeenNthCalledWith(1, "/api/federation/retro/imports");
    expect(mocked.get).toHaveBeenNthCalledWith(
      2,
      "/api/federation/retro/aggregations",
    );
  });

  it("gets and deletes one import", async () => {
    await getFederationImport("retro", "imp/1");
    await deleteFederationImport("retro", "imp 1");
    expect(mocked.get).toHaveBeenCalledWith("/api/federation/retro/imports/imp%2F1");
    expect(mocked.del).toHaveBeenCalledWith("/api/federation/retro/imports/imp%201");
  });

  it("posts the aggregation body unchanged", async () => {
    const body = {
      strategy: "sample_weighted" as const,
      import_ids: ["a", "b"],
      weights: { "party-a": 1, "party-b": 3 },
      preprocessor: { kind: "identity" as const },
      dp: { enabled: true, epsilon: 1, delta: 1e-5, clip_norm: 1 },
      n_bits: 4,
    };
    await aggregateFederation("my task", body);
    expect(mocked.post).toHaveBeenCalledWith(
      "/api/federation/my%20task/aggregate",
      body,
    );
  });

  it("gets one aggregation draft by id", async () => {
    await getFederationAggregation("retro", "agg 1");
    expect(mocked.get).toHaveBeenCalledWith(
      "/api/federation/retro/aggregations/agg%201",
    );
  });
});

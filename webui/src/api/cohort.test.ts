/**
 * Contract tests for the cohort API module: endpoint paths, task-name
 * encoding, body pass-through and GET query serialization for report exports.
 */

import { beforeEach, describe, expect, it, vi } from "vitest";

import * as client from "./client";
import {
  cohortReportArchive,
  cohortReportJson,
  cohortReportMarkdown,
  compareCohort,
  linkageAnalysis,
} from "./cohort";

vi.mock("./client", async (importOriginal) => {
  const actual = await importOriginal<typeof import("./client")>();
  return {
    ...actual,
    get: vi.fn(),
    post: vi.fn(),
    requestBlob: vi.fn(),
    requestText: vi.fn(),
  };
});

const mocked = {
  get: vi.mocked(client.get),
  post: vi.mocked(client.post),
  requestBlob: vi.mocked(client.requestBlob),
  requestText: vi.mocked(client.requestText),
};

describe("cohort API module", () => {
  beforeEach(() => {
    vi.clearAllMocks();
    mocked.get.mockResolvedValue({} as never);
    mocked.post.mockResolvedValue({} as never);
    mocked.requestBlob.mockResolvedValue({
      blob: new Blob(["x"]),
      headers: new Headers(),
      filename: "cohort-retro.zip",
    });
    mocked.requestText.mockResolvedValue("# report");
  });

  it("posts compare requests to the encoded task path", async () => {
    const body = {
      datasets: ["train", "test"],
      reference: "train",
      include_joint: true,
      n_permutations: 100,
    };
    await compareCohort("my task", body);
    expect(mocked.post).toHaveBeenCalledWith("/api/datasets/my%20task/compare", body);
  });

  it("posts linkage requests to the encoded task path", async () => {
    const body = {
      left: "parent",
      right: "child",
      mode: "exact" as const,
      left_key: "id",
      right_key: ["region", "code"],
    };
    await linkageAnalysis("retro", body);
    expect(mocked.post).toHaveBeenCalledWith("/api/datasets/retro/linkage", body);
  });

  it("serializes report JSON requests with fmt=json and explicit query fields", async () => {
    await cohortReportJson("retro", {
      datasets: "train,val,test",
      reference: "train",
      target: "y",
      alpha: 0.1,
      correction: "holm",
      seed: 7,
      include_joint: true,
      include_support: true,
      n_permutations: 50,
      max_rows: null,
      max_columns: 25,
      left: "parent",
      right: "child",
      left_key: "id",
      right_key: "id",
    });
    expect(mocked.get).toHaveBeenCalledWith("/api/datasets/retro/cohort-report", {
      query: expect.objectContaining({
        datasets: "train,val,test",
        reference: "train",
        target: "y",
        fmt: "json",
        alpha: 0.1,
        correction: "holm",
        seed: 7,
        include_joint: true,
        include_support: true,
        n_permutations: 50,
        max_columns: 25,
        left: "parent",
        right: "child",
        left_key: "id",
        right_key: "id",
      }),
    });
  });

  it("requests Markdown, ZIP and PDF variants with the matching fmt", async () => {
    const params = { datasets: "train,test", seed: 0 };
    await cohortReportMarkdown("retro", params);
    expect(mocked.requestText).toHaveBeenCalledWith("/api/datasets/retro/cohort-report", {
      query: expect.objectContaining({ datasets: "train,test", seed: 0, fmt: "md" }),
    });

    await cohortReportArchive("retro", "zip", params);
    expect(mocked.requestBlob).toHaveBeenCalledWith("/api/datasets/retro/cohort-report", {
      query: expect.objectContaining({ datasets: "train,test", seed: 0, fmt: "zip" }),
    });

    await cohortReportArchive("retro", "pdf", params);
    expect(mocked.requestBlob).toHaveBeenCalledWith("/api/datasets/retro/cohort-report", {
      query: expect.objectContaining({ datasets: "train,test", seed: 0, fmt: "pdf" }),
    });
  });
});

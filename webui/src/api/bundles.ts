/**
 * Bundle inspector endpoints (`/api/bundles`): versions list, schema-v2 manifest,
 * fail-closed checksum verification, lineage, Markdown report, artifact downloads.
 */

import { get, post, requestBlob, requestText } from "./client";
import type { BundleListResponse, BundleVerifyResult, RunConfig } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const listBundles = (taskName: string) =>
  get<BundleListResponse>(`/api/bundles/${seg(taskName)}`);

export const bundleManifest = (taskName: string, version: string) =>
  get<Record<string, unknown>>(`/api/bundles/${seg(taskName)}/${seg(version)}/manifest`);

/** Fail-closed integrity verification; returns `{verified: false, error}` rather than throwing. */
export const verifyBundle = (taskName: string, version: string) =>
  post<BundleVerifyResult>(`/api/bundles/${seg(taskName)}/${seg(version)}/verify`);

export const bundleRunConfig = (taskName: string, version: string) =>
  get<RunConfig>(`/api/bundles/${seg(taskName)}/${seg(version)}/run-config`);

export const bundleReportMarkdown = (taskName: string, version: string) =>
  requestText(`/api/bundles/${seg(taskName)}/${seg(version)}/report.md`);

export type BundleArtifact =
  | "client"
  | "server"
  | "preprocessor"
  | "all"
  | "client.zip"
  | "server.zip"
  | "preprocessor.joblib";

/** Download `client.zip` | `server.zip` | `preprocessor.joblib` | the whole bundle. */
export const downloadBundleArtifact = (
  taskName: string,
  version: string,
  artifact: BundleArtifact,
) =>
  requestBlob(`/api/bundles/${seg(taskName)}/${seg(version)}/download/${artifact}`);

export const bundleSummary = (taskName: string, version: string) =>
  get<Record<string, unknown>>(`/api/bundles/${seg(taskName)}/${seg(version)}/summary`);

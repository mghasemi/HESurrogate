/**
 * Dataset endpoints (`/api/datasets`): CSV partition upload, preview, tiered EDA,
 * materialised transforms, partition drift, EDA reports and the FHE pre-flight advisory.
 */

import { get, post, put, requestBlob, requestForm, requestText } from "./client";
import type {
  EncodeTargetRequest,
  EncodingPreviewResponse,
  PartitionInfo,
  PartitionPreview,
  PreflightReport,
  SensitiveScanReport,
  TaskDescription,
  TaskConfig,
  TransformRequest,
  TransformResponse,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Upload one CSV partition (multipart: `file`, `name`, `target`, `delimiter`, `overwrite`). */
export function uploadPartition(
  taskName: string,
  file: File,
  options: { name?: string; target?: string | null; delimiter?: string; overwrite?: boolean } = {},
) {
  const form = new FormData();
  form.append("file", file);
  if (options.name) form.append("name", options.name);
  if (options.target) form.append("target", options.target);
  if (options.delimiter) form.append("delimiter", options.delimiter);
  if (options.overwrite) form.append("overwrite", "true");
  return requestForm<PartitionInfo>(`/api/datasets/${seg(taskName)}/partitions`, form);
}

/** Register a small partition from JSON rows (notebook/agent convenience). */
export function registerInlinePartition(
  taskName: string,
  name: string,
  body: { rows: Array<Record<string, unknown>>; target?: string | null },
) {
  return post<PartitionInfo>(`/api/datasets/${seg(taskName)}/partitions/${seg(name)}`, body);
}

export const describeTask = (taskName: string) =>
  get<TaskDescription>(`/api/datasets/${seg(taskName)}`);

export const setTarget = (taskName: string, target: string | null) =>
  put<TaskConfig>(`/api/datasets/${seg(taskName)}/target`, { target });

export const setIgnoredColumns = (taskName: string, columns: string[]) =>
  put<TaskConfig>(`/api/datasets/${seg(taskName)}/ignored-columns`, { columns });

export const previewPartition = (taskName: string, partition: string, limit = 20) =>
  get<PartitionPreview>(`/api/datasets/${seg(taskName)}/${seg(partition)}/preview`, {
    query: { limit },
  });

export interface EDAParams {
  tier?: 1 | 2 | 3;
  max_rows?: number;
  max_columns?: number;
  target?: string;
  random_state?: number;
  [key: string]: string | number | undefined;
}

export const taskEDA = (taskName: string, partition: string, params: EDAParams = {}) =>
  get<Record<string, unknown>>(`/api/datasets/${seg(taskName)}/${seg(partition)}/preprocessing`, {
    query: params,
  });

export const partitionDrift = (
  taskName: string,
  partition: string,
  reference = "train",
  sampleRows?: number,
) =>
  get<Record<string, unknown>>(
    `/api/datasets/${seg(taskName)}/${seg(partition)}/partition-drift`,
    { query: { reference, sample_rows: sampleRows } },
  );

export const imputePartition = (taskName: string, body: TransformRequest) =>
  post<TransformResponse>(`/api/datasets/${seg(taskName)}/impute`, body);

export const clipOutliers = (taskName: string, body: TransformRequest) =>
  post<TransformResponse>(`/api/datasets/${seg(taskName)}/clip-outliers`, body);

export const deduplicatePartition = (taskName: string, body: TransformRequest) =>
  post<TransformResponse>(`/api/datasets/${seg(taskName)}/deduplicate`, body);

/** Encode a categorical/binary target into integers as a new immutable partition. */
export const encodeTarget = (taskName: string, body: EncodeTargetRequest) =>
  post<TransformResponse>(`/api/datasets/${seg(taskName)}/encode-target`, body);

/** PII-like column-name and value-pattern scan (counts only, never cell values). */
export const sensitiveScan = (taskName: string, partition: string, maxScanRows = 1000) =>
  get<SensitiveScanReport>(`/api/datasets/${seg(taskName)}/${seg(partition)}/sensitive-scan`, {
    query: { max_scan_rows: maxScanRows },
  });

/** Preview the fold-local feature encoding (width matters for FHE circuits). */
export const encodingPreview = (
  taskName: string,
  partition: string,
  params: { sample_rows?: number; max_outputs?: number } = {},
) =>
  get<EncodingPreviewResponse>(
    `/api/datasets/${seg(taskName)}/${seg(partition)}/encoding-preview`,
    { query: { sample_rows: params.sample_rows, max_outputs: params.max_outputs } },
  );

/** Descriptive duplicate-row analysis (no writes). */
export const duplicateAnalysis = (taskName: string, partition: string, maxRows = 20000) =>
  get<Record<string, unknown>>(`/api/datasets/${seg(taskName)}/${seg(partition)}/duplicates`, {
    query: { max_rows: maxRows },
  });

export const edaReport = (taskName: string, partition: string, params: EDAParams = {}) =>
  get<{ markdown: string; payload: Record<string, unknown> }>(
    `/api/datasets/${seg(taskName)}/${seg(partition)}/eda-report`,
    { query: { tier: params.tier, max_rows: params.max_rows } },
  );

/** Download the EDA report as Markdown text (`md`). */
export async function edaReportMarkdown(
  taskName: string,
  partition: string,
  params: EDAParams = {},
): Promise<string> {
  return requestText(`/api/datasets/${seg(taskName)}/${seg(partition)}/eda-report/md`, {
    query: { tier: params.tier, max_rows: params.max_rows },
  });
}

/** Download the EDA report as PDF or LaTeX source ZIP (`pdf` | `zip`). */
export function edaReportArchive(
  taskName: string,
  partition: string,
  format: "pdf" | "zip",
  params: EDAParams = {},
) {
  return requestBlob(`/api/datasets/${seg(taskName)}/${seg(partition)}/eda-report/${format}`, {
    query: { tier: params.tier, max_rows: params.max_rows },
  });
}

/** Advisory FHE pre-flight (always `blocking: false`). */
export const preflight = (
  taskName: string,
  options: { partition?: string; target?: string } = {},
) =>
  get<PreflightReport>(`/api/datasets/${seg(taskName)}/preflight`, {
    query: { partition: options.partition, target: options.target },
  });

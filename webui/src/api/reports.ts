/**
 * Explainability report endpoints (`/api/reports`): submit a report job, poll its
 * status, download produced files (`report.md`, `results.json`, `report.tex`,
 * `report.pdf`, `report.zip`) and list eligible partitions.
 */

import { get, post, requestBlob } from "./client";
import type {
  ExplainReportRequest,
  PartitionInfo,
  ReportFilename,
  ReportStatus,
  ReportSubmission,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const createExplainReport = (taskName: string, body: ExplainReportRequest) =>
  post<ReportSubmission>(`/api/reports/${seg(taskName)}/explain`, body);

export const reportStatus = (taskName: string, jobId: string) =>
  get<ReportStatus>(`/api/reports/${seg(taskName)}/${seg(jobId)}`);

export const downloadReportFile = (taskName: string, jobId: string, filename: ReportFilename) =>
  requestBlob(`/api/reports/${seg(taskName)}/${seg(jobId)}/${seg(filename)}`);

export const reportPartitions = (taskName: string) =>
  get<{ task_name: string; partitions: PartitionInfo[] }>(`/api/reports/${seg(taskName)}/partitions`);

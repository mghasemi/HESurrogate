/**
 * Job endpoints (`/api/jobs`): listing, live summaries, logs, stop/rename and the
 * WebSocket progress stream. Job kinds include `fhe_experiment`, `fhe_baseline`,
 * `fhe_compile` and `explain_report`; a new kind appears as a plain string on purpose.
 */

import { get, patch, post } from "./client";
import type { RequestOptions } from "./client";
import { subscribeJobStream } from "./websocket";
import type {
  ActiveJobsResponse,
  JobLogQuery,
  JobLogsResponse,
  JobRecord,
  JobsResponse,
} from "./types";

export const listJobs = (
  taskName?: string,
  options: Pick<RequestOptions, "silent"> = {},
) =>
  get<JobsResponse>("/api/jobs", { query: { task_name: taskName }, ...options });

/** Summaries of jobs actually live in this API process (cheap 4 s poll). */
export const listActiveJobs = (
  taskName?: string,
  options: Pick<RequestOptions, "silent"> = { silent: true },
) => get<ActiveJobsResponse>("/api/jobs/active", { query: { task_name: taskName }, ...options });

export const getJob = (
  jobId: string,
  options: Pick<RequestOptions, "silent"> = {},
) => get<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, options);

export const renameJob = (jobId: string, label: string | null) =>
  patch<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}`, { label });

export const stopJob = (jobId: string, mode: "pause" | "cancel") =>
  post<JobRecord>(`/api/jobs/${encodeURIComponent(jobId)}/stop`, { mode });

export const jobLogs = (jobId: string, filters: JobLogQuery = {}) =>
  get<JobLogsResponse>(`/api/jobs/${encodeURIComponent(jobId)}/logs`, { query: filters });

/** Subscribe to the job's WebSocket progress stream; returns an unsubscribe fn. */
export const subscribeToJob = subscribeJobStream;

export { jobStreamUrl, openJobStream } from "./websocket";

/**
 * FHE-aware experiment endpoints (`/api/experiments`): catalogue, asynchronous
 * search submission, leaderboard, resume and available partitions.
 */

import { get, post } from "./client";
import type {
  CatalogResponse,
  ExperimentRequest,
  ExperimentSubmission,
  LeaderboardResponse,
  PartitionInfo,
  TaskConfig,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const catalog = () => get<CatalogResponse>("/api/experiments/catalog");

/** Submit an EOA / SurrogateRandomCV search as a background job (202). */
export const runExperiment = (taskName: string, body: ExperimentRequest) =>
  post<ExperimentSubmission>(`/api/experiments/${seg(taskName)}/run`, body);

/** Submit one fixed 4-bit candidate as a named baseline (202). */
export const runBaseline = (taskName: string, body: ExperimentRequest) =>
  post<ExperimentSubmission>(`/api/experiments/${seg(taskName)}/baseline`, body);

export const leaderboard = (taskName: string, jobId: string) =>
  get<LeaderboardResponse>(`/api/experiments/${seg(taskName)}/${seg(jobId)}/leaderboard`);

/** Re-submit a paused/failed/interrupted/timed-out experiment from its saved request (202). */
export const resumeExperiment = (taskName: string, jobId: string) =>
  post<ExperimentSubmission>(`/api/experiments/${seg(taskName)}/${seg(jobId)}/resume`);

export const experimentPartitions = (taskName: string) =>
  get<{ config: TaskConfig; partitions: PartitionInfo[] }>(
    `/api/experiments/${seg(taskName)}/partitions`,
  );

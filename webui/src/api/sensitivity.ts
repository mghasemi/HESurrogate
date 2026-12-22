/**
 * Dataset-level feature analysis (`/api/sensitivity`): SensAprx Sobol / Morris /
 * delta sensitivity (asynchronous job), Pearson correlation pruning and the
 * feature correlation matrix. Plaintext only — no circuit is compiled or queried.
 */

import { get, post } from "./client";
import type {
  CorrelationMatrixResponse,
  CorrelationThresholdResponse,
  SensitivityRunRequest,
  SensitivitySubmission,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const runSensitivity = (taskName: string, body: SensitivityRunRequest) =>
  post<SensitivitySubmission>(`/api/sensitivity/${seg(taskName)}/run`, body);

export const correlationThreshold = (
  taskName: string,
  options: { threshold?: number; partition?: string } = {},
) =>
  post<CorrelationThresholdResponse>(`/api/sensitivity/${seg(taskName)}/correlation-threshold`, undefined, {
    query: { threshold: options.threshold, partition: options.partition },
  });

export const correlationMatrix = (
  taskName: string,
  options: { partition?: string; max_features?: number } = {},
) =>
  get<CorrelationMatrixResponse>(`/api/sensitivity/${seg(taskName)}/correlation-matrix`, {
    query: { partition: options.partition, max_features: options.max_features },
  });

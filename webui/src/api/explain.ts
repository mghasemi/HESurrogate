/**
 * Explainability endpoints (`/api/explain`): global importance/PDP/ALE and SALib
 * sensitivity, computed against simulated circuit predictions.
 */

import { post } from "./client";
import type { GlobalExplainRequest, SensitivityRequest } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const globalExplanations = (taskName: string, version: string, body: GlobalExplainRequest = {}) =>
  post<Record<string, unknown>>(
    `/api/explain/${seg(taskName)}/${seg(version)}/global`,
    body,
  );

export const sensitivity = (taskName: string, version: string, body: SensitivityRequest = {}) =>
  post<Record<string, unknown>>(
    `/api/explain/${seg(taskName)}/${seg(version)}/sensitivity`,
    body,
  );

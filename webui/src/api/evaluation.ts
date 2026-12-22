/**
 * Evaluation endpoints (`/api/evaluation`): repeated nested CV, paired version
 * comparison, clear-vs-FHE fidelity, dataset usability check and version listing.
 * Every predictive number these routes return is an `fhe="simulate"` number.
 */

import { get, post } from "./client";
import type {
  CompareRequest,
  EvaluationVersionsResponse,
  FidelityRequest,
  NestedCVRequest,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const nestedCv = (taskName: string, body: NestedCVRequest) =>
  post<Record<string, unknown>>(`/api/evaluation/${seg(taskName)}/nested-cv`, body);

export const compareVersions = (taskName: string, body: CompareRequest) =>
  post<Record<string, unknown>>(`/api/evaluation/${seg(taskName)}/compare`, body);

export const fidelityReport = (taskName: string, version: string, body: FidelityRequest = {}) =>
  post<Record<string, unknown>>(
    `/api/evaluation/${seg(taskName)}/${seg(version)}/fidelity`,
    body,
  );

export const checkEvaluation = (taskName: string, partition = "test") =>
  post<Record<string, unknown>>(`/api/evaluation/${seg(taskName)}/check`, undefined, {
    query: { partition },
  });

export const evaluationVersions = (taskName: string) =>
  get<EvaluationVersionsResponse>(`/api/evaluation/${seg(taskName)}/versions`);

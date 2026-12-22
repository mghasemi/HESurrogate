/**
 * Multi-dataset (cohort) EDA and linkage endpoints
 * (`POST /api/datasets/{task}/compare`, `POST .../linkage`,
 * `GET .../cohort-report`). Plaintext, client-side analysis only.
 */

import { get, post, requestBlob, requestText } from "./client";
import type { QueryParams } from "./client";
import type {
  CohortCompareRequest,
  CohortCompareResponse,
  CohortLinkageRequest,
  CohortLinkageResponse,
  CohortReportJson,
  CohortReportParams,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

function reportQuery(params: CohortReportParams, fmt: string): QueryParams {
  return {
    datasets: params.datasets,
    reference: params.reference,
    target: params.target,
    fmt,
    alpha: params.alpha,
    correction: params.correction,
    max_rows: params.max_rows,
    max_columns: params.max_columns,
    seed: params.seed,
    include_joint: params.include_joint,
    include_support: params.include_support,
    n_permutations: params.n_permutations,
    kernel_max_rows: params.kernel_max_rows,
    support_max_rows: params.support_max_rows,
    left: params.left,
    right: params.right,
    left_key: params.left_key,
    right_key: params.right_key,
  };
}

export const compareCohort = (taskName: string, body: CohortCompareRequest) =>
  post<CohortCompareResponse>(`/api/datasets/${seg(taskName)}/compare`, body);

export const linkageAnalysis = (taskName: string, body: CohortLinkageRequest) =>
  post<CohortLinkageResponse>(`/api/datasets/${seg(taskName)}/linkage`, body);

export const cohortReportJson = (taskName: string, params: CohortReportParams) =>
  get<CohortReportJson>(`/api/datasets/${seg(taskName)}/cohort-report`, {
    query: reportQuery(params, "json"),
  });

export const cohortReportMarkdown = (taskName: string, params: CohortReportParams) =>
  requestText(`/api/datasets/${seg(taskName)}/cohort-report`, {
    query: reportQuery(params, "md"),
  });

export const cohortReportArchive = (
  taskName: string,
  format: "pdf" | "zip",
  params: CohortReportParams,
) =>
  requestBlob(`/api/datasets/${seg(taskName)}/cohort-report`, {
    query: reportQuery(params, format),
  });

/**
 * Federation endpoints (`/api/federation`): restricted `.modelcard` imports,
 * plaintext aggregation drafts and their provenance. No encryption runs in the
 * browser; a compiled draft becomes a normal FHE bundle through the bundles
 * compile route with `federation_aggregation=<aggregation_id>`.
 */

import { del, get, post, requestForm } from "./client";
import type {
  FederationAggregateRequest,
  FederationAggregationDetail,
  FederationAggregationsResponse,
  FederationImportRecord,
  FederationImportsResponse,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Upload one party `.modelcard` archive (multipart part `file`). */
export function uploadModelCard(taskName: string, file: File | Blob) {
  const form = new FormData();
  form.append("file", file, (file as File).name || "party.modelcard");
  return requestForm<FederationImportRecord>(
    `/api/federation/${seg(taskName)}/imports`,
    form,
  );
}

export const listFederationImports = (taskName: string) =>
  get<FederationImportsResponse>(`/api/federation/${seg(taskName)}/imports`);

export const getFederationImport = (taskName: string, importId: string) =>
  get<FederationImportRecord>(
    `/api/federation/${seg(taskName)}/imports/${seg(importId)}`,
  );

export const deleteFederationImport = (taskName: string, importId: string) =>
  del<{ deleted: string; task_name: string; sha256?: string | null }>(
    `/api/federation/${seg(taskName)}/imports/${seg(importId)}`,
  );

export const aggregateFederation = (taskName: string, body: FederationAggregateRequest) =>
  post<FederationAggregationDetail>(
    `/api/federation/${seg(taskName)}/aggregate`,
    body,
  );

export const listFederationAggregations = (taskName: string) =>
  get<FederationAggregationsResponse>(
    `/api/federation/${seg(taskName)}/aggregations`,
  );

export const getFederationAggregation = (taskName: string, aggregationId: string) =>
  get<FederationAggregationDetail>(
    `/api/federation/${seg(taskName)}/aggregations/${seg(aggregationId)}`,
  );

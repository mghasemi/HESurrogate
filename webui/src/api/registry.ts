/**
 * Registry endpoints (`/api/registry`): lifecycle versions, named aliases, promotion
 * with the architecture guard, and the recompile remedy for a mismatched circuit.
 */

import { del, get, post } from "./client";
import type { RequestOptions } from "./client";
import type {
  NamedAliasRequest,
  PromoteRequest,
  PromoteResponse,
  RecompileRequest,
  RecompileResponse,
  RegistryTaskResponse,
  RollbackRequest,
  RollbackResponse,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const registryTask = (
  taskName: string,
  options: Pick<RequestOptions, "silent"> = {},
) => get<RegistryTaskResponse>(`/api/registry/${seg(taskName)}`, options);

/**
 * Cross-task registry listing (the Phase-6 runtime view): every servable bundle
 * with its metadata; unloadable bundles carry an `error` field.
 */
export const registryModels = (options: Pick<RequestOptions, "silent"> = {}) =>
  get<{
    models: Array<{
      task_name?: string;
      model_version?: string;
      estimator?: string;
      error?: string;
      [key: string]: unknown;
    }>;
    note?: string;
  }>("/api/registry", options);

/** Promote one version; a 409 names an architecture mismatch against `host`. */
export const promoteVersion = (taskName: string, version: string, body: PromoteRequest) =>
  post<PromoteResponse>(`/api/registry/${seg(taskName)}/${seg(version)}/promote`, body);

/** Recompile on this host from the saved quantised model and register a new version. */
export const recompileVersion = (taskName: string, version: string, body: RecompileRequest = {}) =>
  post<RecompileResponse>(`/api/registry/${seg(taskName)}/${seg(version)}/recompile`, body);

export const namedAliases = (taskName: string) =>
  get<{
    task_name: string;
    named_aliases: Record<string, { model_version: string; [key: string]: unknown }>;
  }>(`/api/registry/${seg(taskName)}/aliases`);

/** Point a lifecycle alias back at a prior version (or the last version in that state). */
export const rollbackVersion = (taskName: string, body: RollbackRequest) =>
  post<RollbackResponse>(`/api/registry/${seg(taskName)}/rollback`, body);

/** Set or replace a human-readable named alias. */
export const setNamedAlias = (taskName: string, body: NamedAliasRequest) =>
  post<{ task_name: string; name: string; model_version: string }>(
    `/api/registry/${seg(taskName)}/aliases`,
    body,
  );

/** Delete a named alias; the version it pointed at is untouched. */
export const deleteNamedAlias = (taskName: string, name: string) =>
  del<{ task_name: string; name: string; model_version?: string }>(
    `/api/registry/${seg(taskName)}/aliases/${seg(name)}`,
  );

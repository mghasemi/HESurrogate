/**
 * Phase-6 dashboard routes kept as the migration bridge while the React pages replace
 * the single-file dashboard: the synchronous inline experiment endpoint and the flat
 * `/api/registry` views. New pages should use the domain modules instead
 * (`experiments.ts`, `bundles.ts`, `registry.ts`).
 */

import { get, post } from "./client";
import type { Json } from "./types";

/** Leaderboard rows from the legacy JSONL store, newest first. */
export const listLegacyExperiments = (limit = 50) =>
  get<{ experiments: Array<Record<string, unknown>> }>("/api/experiments", {
    query: { limit },
  });

/** Run one synchronous inline-dataset experiment (legacy dashboard form). */
export function createLegacyExperiment(payload: {
  estimator?: string;
  n_bits_min?: number;
  n_bits_max?: number;
  max_bit_width?: number | null;
  max_latency_ms?: number | null;
  p_error?: number | null;
  error_mode?: string;
  max_iter?: number;
  min_evals?: number;
  cv?: number;
  simulate?: boolean;
  random_state?: number;
  dataset: { features: number[][]; target: Array<number | string> };
}) {
  return post<Json>("/api/experiments", payload);
}

export const legacyRegistryModels = (silent = false) =>
  get<Json>("/api/registry", { silent });

export const legacyRegistryBundle = (taskName: string, version: string) =>
  get<Json>(
    `/api/registry/${encodeURIComponent(taskName)}/${encodeURIComponent(version)}`,
  );

export const legacyRegistryVerify = (taskName: string, version: string) =>
  get<Json>(
    `/api/registry/${encodeURIComponent(taskName)}/${encodeURIComponent(version)}/verify`,
  );

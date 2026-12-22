/** Quality-gate endpoint (`/api/gates/{task}/{version}/evaluate`). */

import { post } from "./client";
import type { GateEvaluation, GateRequest } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** A failed gate is a 200 with `passed: false`; 409 means the bundle cannot be gated. */
export const evaluateGates = (taskName: string, version: string, body: GateRequest = {}) =>
  post<GateEvaluation>(`/api/gates/${seg(taskName)}/${seg(version)}/evaluate`, body);

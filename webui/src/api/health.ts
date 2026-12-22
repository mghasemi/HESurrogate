/** Health, readiness and the policy manifest (`/api/health`, `/api/ready`, `/api/policy`). */

import { get } from "./client";
import type { RequestOptions } from "./client";
import type { HealthResponse, PolicyResponse, ReadyResponse } from "./types";

export const health = (options: Pick<RequestOptions, "silent"> = {}) =>
  get<HealthResponse>("/api/health", options);

export const ready = (options: Pick<RequestOptions, "silent"> = {}) =>
  get<ReadyResponse>("/api/ready", options);

export const policy = () => get<PolicyResponse>("/api/policy");

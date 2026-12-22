/** Health, readiness and the policy manifest (`/api/health`, `/api/ready`, `/api/policy`). */

import { get } from "./client";
import type { HealthResponse, PolicyResponse, ReadyResponse } from "./types";

export const health = () => get<HealthResponse>("/api/health");

export const ready = () => get<ReadyResponse>("/api/ready");

export const policy = () => get<PolicyResponse>("/api/policy");

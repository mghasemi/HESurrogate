/** Task discovery (`GET /api/tasks`) powering the Web UI's shared task picker. */

import { del, get, post } from "./client";
import type { RequestOptions } from "./client";
import type {
  ShareGrantRequest,
  TasksResponse,
  TaskSharesResponse,
} from "./types";

export const listTasks = (options: Pick<RequestOptions, "silent"> = {}) =>
  get<TasksResponse>("/api/tasks", options);

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Owners/admins: who has which role on a task (viewer/editor/owner). */
export const taskShares = (taskName: string) =>
  get<TaskSharesResponse>(`/api/tasks/${seg(taskName)}/shares`);

export const grantTaskShare = (taskName: string, body: ShareGrantRequest) =>
  post<TaskSharesResponse & { grant: Record<string, unknown> }>(
    `/api/tasks/${seg(taskName)}/shares`,
    body,
  );

export const revokeTaskShare = (taskName: string, userId: number) =>
  del<TaskSharesResponse & { removed: boolean }>(
    `/api/tasks/${seg(taskName)}/shares/${encodeURIComponent(String(userId))}`,
  );

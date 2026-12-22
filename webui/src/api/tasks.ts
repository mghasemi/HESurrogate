/** Task discovery (`GET /api/tasks`) powering the Web UI's shared task picker. */

import { get } from "./client";
import type { RequestOptions } from "./client";
import type { TasksResponse } from "./types";

export const listTasks = (options: Pick<RequestOptions, "silent"> = {}) =>
  get<TasksResponse>("/api/tasks", options);

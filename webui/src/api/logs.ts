/** Global structured-log query across jobs (`GET /api/logs`) for the Logs page. */

import { get } from "./client";
import type { RequestOptions } from "./client";
import type { GlobalLogQuery, GlobalLogsResponse } from "./types";

export const queryLogs = (
  filters: GlobalLogQuery = {},
  options: Pick<RequestOptions, "silent"> = {},
) => get<GlobalLogsResponse>("/api/logs", { query: filters, ...options });

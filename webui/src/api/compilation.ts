/** Compilation endpoints (`/api/bundles/{task}/{version}/compile`, status). */

import { get, post } from "./client";
import type { CompileRequest, CompileStatus, CompileSubmission } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Submit calibration → compile → verify as a background job (202). */
export const compileVersion = (taskName: string, version: string, body: CompileRequest) =>
  post<CompileSubmission>(`/api/bundles/${seg(taskName)}/${seg(version)}/compile`, body);

export const compileStatus = (taskName: string, jobId: string) =>
  get<CompileStatus>(`/api/bundles/${seg(taskName)}/compile/${seg(jobId)}`);

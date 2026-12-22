/** Compilation endpoints (`/api/bundles/{task}/{version}/compile`, status). */

import { get, post } from "./client";
import type {
  BaselineRequest,
  CompileRequest,
  CompileStatus,
  CompileSubmission,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Submit calibration → compile → verify as a background job (202). */
export const compileVersion = (taskName: string, version: string, body: CompileRequest) =>
  post<CompileSubmission>(`/api/bundles/${seg(taskName)}/${seg(version)}/compile`, body);

/** Fit one fixed single-pipeline baseline and compile it as a bundle (202). */
export const trainBaseline = (taskName: string, body: BaselineRequest) =>
  post<CompileSubmission>(`/api/bundles/${seg(taskName)}/baseline`, body);

/** Status of one compilation job (also used for baseline compile jobs). */
export const compileStatus = (taskName: string, jobId: string) =>
  get<CompileStatus>(`/api/bundles/${seg(taskName)}/compile/${seg(jobId)}`);

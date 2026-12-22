/**
 * Evaluation-key endpoints (`/api/keys`): upload a *public* evaluation key (.ek) bound
 * to `(user, task, resolved version)`, list the caller's keys, describe or revoke one.
 * The private FHE key never leaves the client.
 */

import { del, get, requestForm } from "./client";
import { apiUrl, authHeaders } from "./config";
import { buildApiError, networkApiError } from "./errors";
import { notifyError } from "./notifications";
import type { KeyListResponse, KeyRecord, KeyUploadResponse } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

/** Upload a public evaluation key as multipart (`evaluation_keys` file part). */
export function uploadEvaluationKey(taskName: string, ref: string, file: File | Blob) {
  const form = new FormData();
  form.append("evaluation_keys", file, (file as File).name || "evaluation-keys.ek");
  return requestForm<KeyUploadResponse>(`/api/keys/${seg(taskName)}/${seg(ref)}`, form);
}

/**
 * Upload a public evaluation key as a raw `application/octet-stream` body.
 * Same error contract as the multipart variant; kept for clients that already
 * hold the bytes (no FormData wrapping).
 */
export async function uploadEvaluationKeyRaw(
  taskName: string,
  ref: string,
  payload: ArrayBuffer | Uint8Array,
): Promise<KeyUploadResponse> {
  const path = `/api/keys/${seg(taskName)}/${seg(ref)}`;
  const headers: Record<string, string> = { ...authHeaders(), "Content-Type": "application/octet-stream" };
  let response: Response;
  try {
    response = await fetch(apiUrl(path), {
      method: "POST",
      credentials: "include",
      headers,
      body: payload as BodyInit,
    });
  } catch (cause) {
    const failure = networkApiError("POST", path, apiUrl(""), cause);
    notifyError(failure);
    throw failure;
  }
  if (!response.ok) {
    const failure = buildApiError({
      status: response.status,
      statusText: response.statusText,
      body: await response.text().catch(() => null),
      reason: response.headers.get("X-Reason"),
      requestId: response.headers.get("X-Request-ID"),
      method: "POST",
      path,
    });
    notifyError(failure);
    throw failure;
  }
  return (await response.json()) as KeyUploadResponse;
}

export const listEvaluationKeys = () => get<KeyListResponse>("/api/keys");

export const describeEvaluationKey = (keyUid: string) =>
  get<KeyRecord>(`/api/keys/${seg(keyUid)}`);

export const revokeEvaluationKey = (keyUid: string) =>
  del<{ revoked: KeyRecord }>(`/api/keys/${seg(keyUid)}`);

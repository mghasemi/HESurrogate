/**
 * WebSocket helpers for progress streams.
 *
 * The only server WebSocket today is `/api/jobs/{job_id}/stream`, which pushes
 * the job record every 500 ms until the job reaches a terminal state (the
 * server closes the socket then). Browsers cannot set custom headers on a
 * WebSocket handshake, so the API key rides as the `api_key` query parameter.
 */

import { websocketUrl } from "./config";
import type { JobRecord } from "./types";

export interface JobStreamHandlers {
  onRecord?: (record: JobRecord) => void;
  /** Server-sent `{error: "..."}` frame (e.g. "job not found"). */
  onError?: (message: string) => void;
  onClose?: () => void;
  onOpen?: () => void;
}

/** URL for the job progress stream (including the API key when configured). */
export function jobStreamUrl(jobId: string): string {
  return websocketUrl(`/api/jobs/${encodeURIComponent(jobId)}/stream`);
}

/**
 * Subscribe to a job's WebSocket progress stream. Returns a function that
 * closes the socket; no automatic reconnect (the caller polls as a fallback).
 */
export function openJobStream(jobId: string, handlers: JobStreamHandlers): () => void {
  const socket = new WebSocket(jobStreamUrl(jobId));
  socket.onopen = () => handlers.onOpen?.();
  socket.onmessage = (event) => {
    let payload: unknown;
    try {
      payload = JSON.parse(String(event.data));
    } catch {
      return; // malformed frame: ignore rather than crash the stream
    }
    if (!payload || typeof payload !== "object") return;
    const object = payload as Record<string, unknown>;
    if (typeof object.error === "string") {
      handlers.onError?.(object.error);
      return;
    }
    handlers.onRecord?.(payload as JobRecord);
  };
  socket.onclose = () => handlers.onClose?.();
  return () => {
    try {
      socket.close();
    } catch {
      /* already closed */
    }
  };
}

/** Convenience wrapper: record-only subscriber. Returns an unsubscribe function. */
export function subscribeJobStream(jobId: string, onRecord: (record: JobRecord) => void): () => void {
  return openJobStream(jobId, { onRecord });
}

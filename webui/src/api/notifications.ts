/**
 * Toast/banner notification store.
 *
 * A tiny subscribable array — no React dependency — that the fetch wrapper
 * pushes failures into and the layout's toast/banner region renders. Later
 * pages can call `notify` for their own confirmations without coupling to a
 * specific UI library.
 */

import { ApiError } from "./errors";

export type NotificationLevel = "error" | "warning" | "success" | "info";

export interface AppNotification {
  id: number;
  level: NotificationLevel;
  message: string;
  title?: string;
  /** HTTP status when the notification came from an API failure. */
  status?: number;
  code?: string;
  requestId?: string | null;
  /** Epoch milliseconds. */
  at: number;
}

type Listener = (notifications: AppNotification[]) => void;

let nextId = 1;
const items: AppNotification[] = [];
const listeners = new Set<Listener>();
/** Stable snapshot for React's useSyncExternalStore (identity changes only on emit). */
let snapshot: AppNotification[] = [];

function emit(): void {
  snapshot = items.map((item) => ({ ...item }));
  for (const listener of listeners) listener(snapshot);
}

/** Push a notification; returns the stored entry. */
export function notify(
  level: NotificationLevel,
  message: string,
  extra: Partial<Omit<AppNotification, "id" | "level" | "message" | "at">> = {},
): AppNotification {
  const entry: AppNotification = { id: nextId++, level, message, at: Date.now(), ...extra };
  items.push(entry);
  // Keep the banner bounded: oldest entry is dropped beyond 50.
  if (items.length > 50) items.splice(0, items.length - 50);
  emit();
  return entry;
}

/**
 * Surface an unknown thrown value as a notification.
 *
 * `ApiError` carries the envelope message, code, status and request id; other
 * errors fall back to their message.
 */
export function notifyError(error: unknown, extra: { title?: string } = {}): AppNotification {
  if (error instanceof ApiError) {
    return notify("error", error.message, {
      title: extra.title,
      status: error.status,
      code: error.code,
      requestId: error.requestId,
    });
  }
  const message = error instanceof Error ? error.message : String(error);
  return notify("error", message, { title: extra.title });
}

/** Subscribe to notification changes; returns an unsubscribe function. */
export function subscribeNotifications(listener: Listener): () => void {
  listeners.add(listener);
  return () => {
    listeners.delete(listener);
  };
}

export function getNotifications(): AppNotification[] {
  return snapshot;
}

export function dismissNotification(id: number): void {
  const index = items.findIndex((item) => item.id === id);
  if (index >= 0) {
    items.splice(index, 1);
    emit();
  }
}

export function clearNotifications(): void {
  if (items.length) {
    items.splice(0, items.length);
    emit();
  }
}

/**
 * API base URL and credential storage for the HESurrogate control-plane client.
 *
 * Requests default to a *same-origin* base (""): the Vite dev server proxies
 * `/api` to the control plane (see vite.config.ts), and in production FastAPI
 * serves the SPA on the same origin, so the browser never needs CORS. Point at
 * an absolute API URL via `VITE_API_BASE_URL` or the runtime override saved by
 * the Settings page (`setApiBase`).
 *
 * The API key lives in `localStorage` and is sent as `X-API-Key` on HTTP
 * requests and as an `api_key` query parameter on WebSocket handshakes (browsers
 * cannot set custom headers on a WebSocket). The browser session cookie is
 * HttpOnly and therefore never visible here.
 */

const BASE_STORAGE_KEY = "hesurrogate_api_base";
const KEY_STORAGE_KEY = "hesurrogate_api_key";

function storage(): Storage | null {
  try {
    return typeof localStorage !== "undefined" ? localStorage : null;
  } catch {
    return null;
  }
}

/** Configured API base ("" means same-origin). */
export function getApiBase(): string {
  const override = storage()?.getItem(BASE_STORAGE_KEY) ?? "";
  const env = (import.meta.env?.VITE_API_BASE_URL as string | undefined) ?? "";
  return (override || env || "").replace(/\/+$/, "");
}

/** Save an absolute API base; an empty value clears the override. */
export function setApiBase(url: string): void {
  const trimmed = url.trim().replace(/\/+$/, "");
  const store = storage();
  if (!store) return;
  if (trimmed) store.setItem(BASE_STORAGE_KEY, trimmed);
  else store.removeItem(BASE_STORAGE_KEY);
}

/**
 * Absolute API base (never empty), for URLs that need a scheme — WebSocket
 * handshakes and direct downloads. Falls back to the page's own origin.
 */
export function getEffectiveApiBase(): string {
  const configured = getApiBase();
  if (configured) return configured;
  if (typeof window !== "undefined" && window.location?.origin) return window.location.origin;
  return "http://localhost";
}

/** Shared API key; empty string when none is configured. */
export function getApiKey(): string {
  return storage()?.getItem(KEY_STORAGE_KEY) ?? "";
}

export function setApiKey(key: string): void {
  const trimmed = key.trim();
  const store = storage();
  if (!store) return;
  if (trimmed) store.setItem(KEY_STORAGE_KEY, trimmed);
  else store.removeItem(KEY_STORAGE_KEY);
}

/** Auth header for HTTP requests (empty object when no key is configured). */
export function authHeaders(): Record<string, string> {
  const key = getApiKey();
  return key ? { "X-API-Key": key } : {};
}

/** URL for an API path under the configured base ("/api/..." stays same-origin when unset). */
export function apiUrl(path: string): string {
  const normalized = path.startsWith("/") ? path : `/${path}`;
  return `${getApiBase()}${normalized}`;
}

/**
 * WebSocket URL for a path: http→ws / https→wss and the API key appended as
 * `api_key` when configured (the server accepts it on WebSocket handshakes).
 */
export function websocketUrl(path: string): string {
  const base = getEffectiveApiBase().replace(/^http/i, "ws");
  const key = getApiKey();
  const normalized = path.startsWith("/") ? path : `/${path}`;
  if (!key) return `${base}${normalized}`;
  const separator = normalized.includes("?") ? "&" : "?";
  return `${base}${normalized}${separator}api_key=${encodeURIComponent(key)}`;
}

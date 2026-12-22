/**
 * Centralized fetch wrapper for the HESurrogate control-plane API.
 *
 * - Reads the API base and key from `localStorage` (falling back to
 *   `VITE_API_BASE_URL` or same-origin) — see `config.ts`.
 * - Attaches `X-API-Key` on HTTP requests; `credentials: "include"` rides the
 *   HttpOnly session cookie.
 * - Parses the standard error envelope into a typed `ApiError` and surfaces a
 *   toast/banner notification unless `silent: true` is passed.
 *
 * Use `request` for JSON endpoints, `requestForm` for `multipart/form-data`
 * uploads (the boundary is set by the browser), `requestBlob`/`requestText` for
 * downloads and reports.
 */

import { apiUrl, authHeaders, getEffectiveApiBase } from "./config";
import { ApiError, buildApiError, networkApiError } from "./errors";
import { notifyError } from "./notifications";

export type HttpMethod = "GET" | "POST" | "PUT" | "PATCH" | "DELETE";

export type QueryValue = string | number | boolean | null | undefined;
export type QueryParams = Record<string, QueryValue | QueryValue[]>;

export interface RequestOptions {
  query?: QueryParams;
  body?: unknown;
  headers?: Record<string, string>;
  signal?: AbortSignal;
  /** Suppress the automatic error notification (caller handles the failure). */
  silent?: boolean;
}

export interface BinaryResponse {
  blob: Blob;
  headers: Headers;
  /** Filename from `Content-Disposition`, when the server sent one. */
  filename: string | null;
}

function encodeQuery(query?: QueryParams): string {
  if (!query) return "";
  const params = new URLSearchParams();
  for (const [key, value] of Object.entries(query)) {
    if (value === undefined || value === null) continue;
    if (Array.isArray(value)) {
      for (const item of value) {
        if (item !== undefined && item !== null) params.append(key, String(item));
      }
    } else {
      params.append(key, String(value));
    }
  }
  const text = params.toString();
  return text ? `?${text}` : "";
}

function buildUrl(path: string, query?: QueryParams): string {
  const url = apiUrl(path);
  const qs = encodeQuery(query);
  if (!qs) return url;
  return `${url}${url.includes("?") ? "&" : "?"}${qs.slice(1)}`;
}

function filenameFromDisposition(header: string | null): string | null {
  if (!header) return null;
  const match = /filename\*?=(?:UTF-8'')?"?([^";]+)"?/i.exec(header);
  return match ? decodeURIComponent(match[1]) : null;
}

async function readError(response: Response, method: string, path: string): Promise<ApiError> {
  let body: string | null = null;
  try {
    body = await response.text();
  } catch {
    body = null;
  }
  return buildApiError({
    status: response.status,
    statusText: response.statusText,
    body,
    reason: response.headers.get("X-Reason"),
    requestId: response.headers.get("X-Request-ID"),
    method,
    path,
  });
}

async function send(
  method: HttpMethod,
  path: string,
  url: string,
  init: RequestInit,
  silent: boolean,
): Promise<Response> {
  let response: Response;
  try {
    response = await fetch(url, init);
  } catch (cause) {
    if (cause instanceof DOMException && cause.name === "AbortError") throw cause;
    const failure = networkApiError(method, path, getEffectiveApiBase(), cause);
    if (!silent) notifyError(failure);
    throw failure;
  }
  if (!response.ok) {
    const failure = await readError(response, method, path);
    if (!silent) notifyError(failure);
    throw failure;
  }
  return response;
}

/** Send a JSON request and parse the JSON response. */
export async function request<T>(
  method: HttpMethod,
  path: string,
  options: RequestOptions = {},
): Promise<T> {
  const { query, body, headers = {}, signal, silent = false } = options;
  const url = buildUrl(path, query);
  const finalHeaders: Record<string, string> = { ...authHeaders(), ...headers };
  const hasBody = body !== undefined && method !== "GET";
  if (hasBody && !("Content-Type" in finalHeaders)) finalHeaders["Content-Type"] = "application/json";
  const response = await send(
    method,
    path,
    url,
    {
      method,
      credentials: "include",
      headers: Object.keys(finalHeaders).length ? finalHeaders : undefined,
      body: hasBody ? JSON.stringify(body) : undefined,
      signal,
    },
    silent,
  );
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  if (!text) return undefined as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    return text as unknown as T;
  }
}

export const get = <T>(path: string, options?: RequestOptions) =>
  request<T>("GET", path, options);
export const post = <T>(path: string, body?: unknown, options?: RequestOptions) =>
  request<T>("POST", path, { ...options, body });
export const put = <T>(path: string, body?: unknown, options?: RequestOptions) =>
  request<T>("PUT", path, { ...options, body });
export const patch = <T>(path: string, body?: unknown, options?: RequestOptions) =>
  request<T>("PATCH", path, { ...options, body });
export const del = <T>(path: string, options?: RequestOptions) =>
  request<T>("DELETE", path, options);

/**
 * `multipart/form-data` upload with the same error contract as `request`.
 *
 * The `Content-Type` header is deliberately NOT set: the browser adds the
 * boundary itself. Cookie auth and `X-API-Key` still apply.
 */
export async function requestForm<T>(
  path: string,
  form: FormData,
  options: { silent?: boolean; signal?: AbortSignal } = {},
): Promise<T> {
  const response = await send(
    "POST",
    path,
    apiUrl(path),
    {
      method: "POST",
      credentials: "include",
      headers: Object.keys(authHeaders()).length ? authHeaders() : undefined,
      body: form,
      signal: options.signal,
    },
    options.silent ?? false,
  );
  if (response.status === 204) return undefined as T;
  const text = await response.text();
  if (!text) return undefined as T;
  try {
    return JSON.parse(text) as T;
  } catch {
    return text as unknown as T;
  }
}

/** Multipart POST returning an opaque binary response (e.g. ciphertext outputs). */
export async function requestFormBlob(
  path: string,
  form: FormData,
  options: { silent?: boolean; signal?: AbortSignal } = {},
): Promise<BinaryResponse> {
  const response = await send(
    "POST",
    path,
    apiUrl(path),
    {
      method: "POST",
      credentials: "include",
      headers: Object.keys(authHeaders()).length ? authHeaders() : undefined,
      body: form,
      signal: options.signal,
    },
    options.silent ?? false,
  );
  return {
    blob: await response.blob(),
    headers: response.headers,
    filename: filenameFromDisposition(response.headers.get("Content-Disposition")),
  };
}

/** Generic binary/text download or raw-body POST; never parses the success body. */
export async function requestBlob(
  path: string,
  options: {
    method?: HttpMethod;
    query?: QueryParams;
    body?: BodyInit;
    headers?: Record<string, string>;
    signal?: AbortSignal;
    silent?: boolean;
  } = {},
): Promise<BinaryResponse> {
  const { method = "GET", query, body, headers = {}, signal, silent = false } = options;
  const url = buildUrl(path, query);
  const finalHeaders: Record<string, string> = { ...authHeaders(), ...headers };
  const response = await send(
    method,
    path,
    url,
    {
      method,
      credentials: "include",
      headers: Object.keys(finalHeaders).length ? finalHeaders : undefined,
      body,
      signal,
    },
    silent,
  );
  return {
    blob: await response.blob(),
    headers: response.headers,
    filename: filenameFromDisposition(response.headers.get("Content-Disposition")),
  };
}

/** Text response (Markdown reports, logs); same error contract. */
export async function requestText(
  path: string,
  options: { query?: QueryParams; silent?: boolean; signal?: AbortSignal } = {},
): Promise<string> {
  const result = await requestBlob(path, { ...options });
  return result.blob.text();
}

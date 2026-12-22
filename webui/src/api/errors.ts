/**
 * API error model and standard-envelope parsing.
 *
 * Every failure the HESurrogate control plane produces on purpose has one JSON
 * shape (api/main.py::_envelope):
 *
 *     { "detail": ..., "status": 404, "error": "not_found", "request_id": "..." }
 *
 * `buildApiError` maps that envelope (and the non-JSON fallbacks: proxy errors,
 * truncated bodies) onto a typed `ApiError` carrying the HTTP status, the
 * machine-readable code, the request id, and the optional `X-Reason` header so
 * the UI can branch on refusals without string matching.
 */

export interface ErrorEnvelope {
  detail: unknown;
  status: number;
  error: string;
  request_id: string | null;
}

/** Machine codes the API uses for its envelope `error` field (api/main.py::ERROR_CODES). */
export const HTTP_STATUS_CODES: Record<number, string> = {
  400: "bad_request",
  401: "unauthenticated",
  403: "forbidden",
  404: "not_found",
  409: "conflict",
  413: "payload_too_large",
  415: "unsupported_media_type",
  422: "unprocessable_entity",
  429: "rate_limited",
  500: "internal_error",
  501: "not_implemented",
  504: "timeout",
};

/** Fallback human message per status when the server sent no detail. */
export const STATUS_MESSAGES: Record<number, string> = {
  400: "The request was invalid.",
  401: "Authentication required: sign in or configure an API key.",
  403: "This account is not allowed to perform that action.",
  404: "The requested resource was not found.",
  409: "The request conflicts with the current state of the resource.",
  413: "The upload is too large.",
  415: "Unsupported content type for this endpoint.",
  422: "The request failed validation.",
  429: "Too many requests: try again later.",
  500: "The server hit an internal error.",
  501: "This operation is not implemented by the server.",
  504: "The server operation timed out.",
};

/** Parse a JSON error envelope; returns null for non-JSON or non-object bodies. */
export function parseErrorEnvelope(body: string | null | undefined): Partial<ErrorEnvelope> | null {
  if (!body) return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(body);
  } catch {
    return null;
  }
  if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) return null;
  const object = parsed as Record<string, unknown>;
  const envelope: Partial<ErrorEnvelope> = {};
  if ("detail" in object) envelope.detail = object.detail;
  if (typeof object.status === "number") envelope.status = object.status;
  if (typeof object.error === "string") envelope.error = object.error;
  if (typeof object.request_id === "string" || object.request_id === null) {
    envelope.request_id = object.request_id as string | null;
  }
  return envelope;
}

/**
 * Render `detail` as one readable string.
 *
 * Validation failures arrive as a list of `{loc, msg, type}` entries; dumping
 * that JSON hides which field was wrong, so they are rendered as
 * "field: message" pairs joined by "; ".
 */
export function formatDetail(detail: unknown): string | null {
  if (detail === null || detail === undefined) return null;
  if (typeof detail === "string") return detail || null;
  if (Array.isArray(detail)) {
    const parts = detail.map((item) => {
      if (item && typeof item === "object") {
        const entry = item as { loc?: unknown[]; msg?: string };
        const field = Array.isArray(entry.loc)
          ? entry.loc
              .filter((part) => part !== "body")
              .map((part) => String(part))
              .join(".")
          : "";
        return `${field || "request"}: ${entry.msg ?? JSON.stringify(item)}`;
      }
      return typeof item === "string" ? item : JSON.stringify(item);
    });
    const joined = parts.filter(Boolean).join("; ");
    return joined || null;
  }
  if (typeof detail === "object") return JSON.stringify(detail);
  return String(detail);
}

export class ApiError extends Error {
  /** HTTP status code (0 for a network failure). */
  readonly status: number;
  /** Envelope `error` code, e.g. `"not_found"`, or `"network_error"`. */
  readonly code: string;
  /** Raw `detail` value from the envelope (string, list, or object). */
  readonly detail: unknown;
  /** `X-Request-ID` echo, for correlating with server logs. */
  readonly requestId: string | null;
  /** Machine refusal reason from the `X-Reason` header, when present. */
  readonly reason: string | null;
  readonly method: string;
  readonly path: string;

  constructor(init: {
    status: number;
    code: string;
    message: string;
    detail?: unknown;
    requestId?: string | null;
    reason?: string | null;
    method: string;
    path: string;
  }) {
    super(init.message);
    this.name = "ApiError";
    this.status = init.status;
    this.code = init.code;
    this.detail = init.detail ?? null;
    this.requestId = init.requestId ?? null;
    this.reason = init.reason ?? null;
    this.method = init.method;
    this.path = init.path;
  }

  /** One-line rendering for logs and diagnostics. */
  summary(): string {
    return `${this.method} ${this.path} → ${this.status} ${this.code}: ${this.message}`;
  }
}

export interface ApiErrorSource {
  status: number;
  statusText?: string;
  /** Response body text (JSON envelope, or anything else the proxy returned). */
  body?: string | null;
  /** `X-Reason` header. */
  reason?: string | null;
  /** `X-Request-ID` header, used when the envelope has none. */
  requestId?: string | null;
  method: string;
  path: string;
}

/** Build a typed `ApiError` from an HTTP failure response. */
export function buildApiError(source: ApiErrorSource): ApiError {
  const { status, statusText, body, reason, requestId, method, path } = source;
  const envelope = parseErrorEnvelope(body);
  const detail = envelope && "detail" in envelope ? envelope.detail : body?.trim() || null;
  const formatted = envelope ? formatDetail(envelope.detail) : detail ? String(detail) : null;
  const code = envelope?.error ?? HTTP_STATUS_CODES[status] ?? "http_error";
  const message = formatted ?? STATUS_MESSAGES[status] ?? statusText ?? `HTTP ${status}`;
  return new ApiError({
    status,
    code,
    message,
    detail: detail ?? null,
    requestId: envelope?.request_id ?? requestId ?? null,
    reason: reason ?? null,
    method,
    path,
  });
}

/** Wrap a fetch-level failure (DNS, refused connection, aborted proxy) as an `ApiError`. */
export function networkApiError(method: string, path: string, base: string, cause: unknown): ApiError {
  const reason = cause instanceof Error ? cause.message : String(cause);
  return new ApiError({
    status: 0,
    code: "network_error",
    message: `Cannot reach the API at ${base} (${reason})`,
    method,
    path,
  });
}

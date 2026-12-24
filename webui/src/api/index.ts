/**
 * Typed client for the HESurrogate control-plane API.
 *
 * Organised one module per API domain; the shared machinery lives in
 * `client.ts` (fetch wrapper), `config.ts` (base/key storage), `errors.ts`
 * (standard envelope parsing) and `notifications.ts` (toast/banner store).
 */

export * from "./types";
export * from "./config";
export * from "./errors";
export * from "./notifications";
export * from "./client";
export * from "./websocket";
export * from "./health";
export * from "./tasks";
export * from "./auth";
export * from "./jobs";
export * from "./logs";
export * from "./datasets";
export * from "./cohort";
export * from "./experiments";
export * from "./compilation";
export * from "./bundles";
export * from "./evaluation";
export * from "./explain";
export * from "./reports";
export * from "./gates";
export * from "./registry";
export * from "./keys";
export * from "./inference";
export * from "./projects";
export * from "./design";
export * from "./sensitivity";
export * from "./federation";
export * from "./legacy";

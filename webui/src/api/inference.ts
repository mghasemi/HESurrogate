/**
 * Serving plane (`/api/models`, `/api/inference`): servable bundles, the client-only
 * specs archive (`client.zip` + preprocessor + manifest), and ciphertext-only
 * `/predict-fhe`. Plaintext features are refused by design and never sent by this
 * client — `predictFhe` only accepts opaque bytes.
 */

import { get, requestBlob, requestFormBlob } from "./client";
import type { ModelsResponse } from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const listModels = () => get<ModelsResponse>("/api/models");

/** Client-only archive for key generation and local encryption. */
export const clientSpecs = (taskName: string, ref: string) =>
  requestBlob(`/api/models/${seg(taskName)}/${seg(ref)}/client-specs`);

export interface PredictFheOptions {
  /** Serialized ciphertexts, one per row (opaque bytes only). */
  payloads: Blob[];
  /** A stored public evaluation key id (from `POST /api/keys/...`). */
  keyUid?: string;
  /** Or an inline public evaluation key part — never both with `keyUid` (server 409). */
  evaluationKeys?: Blob;
  silent?: boolean;
}

/**
 * Run the circuit on serialized ciphertexts and return the serialized ciphertext
 * outputs. Headers carry `X-FHE-Execution-Ms`, `X-Model-Version`,
 * `X-HESurrogate-Rows` and `X-Request-ID`.
 */
export function predictFhe(taskName: string, ref: string, options: PredictFheOptions) {
  const form = new FormData();
  for (const payload of options.payloads) form.append("payloads", payload, "payload.bin");
  if (options.keyUid) form.append("key_uid", options.keyUid);
  if (options.evaluationKeys) {
    form.append("evaluation_keys", options.evaluationKeys, "evaluation-keys.ek");
  }
  return requestFormBlob(`/api/inference/${seg(taskName)}/${seg(ref)}/predict-fhe`, form, {
    silent: options.silent,
  });
}

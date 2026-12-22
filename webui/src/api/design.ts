/**
 * Experiment-design endpoints (`/api/design`): Latin-hypercube initial plans and
 * GP-LCB next-point suggestions. Plaintext only.
 */

import { post } from "./client";
import type {
  DesignVariable,
  LatinHypercubeRequest,
  LatinHypercubeResponse,
  SuggestNextRequest,
  SuggestNextResponse,
} from "./types";

export function latinHypercube(variables: DesignVariable[], body: LatinHypercubeRequest) {
  return post<LatinHypercubeResponse>("/api/design/latin-hypercube", { variables, ...body });
}

/** Alias of `latinHypercube` (API plan §2.3 naming). */
export function initialPlan(variables: DesignVariable[], body: LatinHypercubeRequest) {
  return post<LatinHypercubeResponse>("/api/design/initial-plan", { variables, ...body });
}

export function suggestNext(body: SuggestNextRequest) {
  return post<SuggestNextResponse>("/api/design/suggest-next", body);
}

/** Alias of `suggestNext`. */
export function suggest(body: SuggestNextRequest) {
  return post<SuggestNextResponse>("/api/design/suggest", body);
}

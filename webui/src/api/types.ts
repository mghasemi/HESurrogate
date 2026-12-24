/**
 * Shared types for the HESurrogate control-plane API.
 *
 * These mirror the payloads returned by `api/routers/*.py` and the request
 * schemas in `api/schemas/experiments.py`. Anything the API returns as a
 * free-form dict stays `Record<string, unknown>` rather than an invented shape.
 */

export type Json = Record<string, unknown>;

/* ------------------------------------------------------------------ */
/* Health                                                              */
/* ------------------------------------------------------------------ */

export interface HealthResponse {
  status: "ok";
  version: string;
  state_dir: string;
  registry_root: string | null;
  runtime_mounted: boolean;
}

export interface ReadyResponse {
  status: "ready" | "degraded";
  version: string;
  checks: {
    storage_writable: boolean;
    compiler_linker: boolean;
    registry_root: boolean;
  };
  environment: {
    python: string;
    platform: string;
    machine: string;
    target: {
      os: string;
      arch: string;
      device: string;
      machine?: string;
      [key: string]: unknown;
    };
    linker: string | null;
    packages: Record<string, string | null>;
  };
  storage: { root: string; registry: string };
  auth_enforced: boolean;
  job: { isolation: string; timeout_s: number };
}

export interface PolicyResponse {
  excluded_server_workflows: Array<Record<string, unknown>>;
  [key: string]: unknown;
}

/* ------------------------------------------------------------------ */
/* Auth                                                                */
/* ------------------------------------------------------------------ */

export interface AuthStatus {
  auth_enforced: boolean;
  login_available: boolean;
  bootstrap_required: boolean;
  session_ttl_seconds: number;
}

export interface PublicUser {
  user_id: number;
  username: string;
  is_active: boolean;
  created_at: string;
  updated_at: string;
  is_admin?: boolean;
}

export interface Principal {
  user_id: number | null;
  username: string;
  is_admin: boolean;
  source: "session" | "api_key" | "static" | "anonymous";
  user?: PublicUser | null;
  auth_enforced?: boolean;
  [key: string]: unknown;
}

export interface ApiKeyRecord {
  id: number;
  user_id: number;
  name: string;
  prefix: string;
  created_at: string;
  last_used_at: string | null;
  revoked_at: string | null;
}

/* ------------------------------------------------------------------ */
/* Jobs & logs                                                         */
/* ------------------------------------------------------------------ */

export type JobStatus =
  | "queued"
  | "running"
  | "paused"
  | "cancelled"
  | "interrupted"
  | "timed_out"
  | "completed"
  | "failed";

export interface JobLogCounts {
  DEBUG: number;
  INFO: number;
  WARNING: number;
  ERROR: number;
  CRITICAL: number;
}

export interface JobRecord {
  job_id: string;
  task_name: string;
  kind: string;
  backend?: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  result: Record<string, unknown> | null;
  error: string | null;
  label?: string | null;
  display_name?: string;
  aliased_at?: string | null;
  aliased_by?: string | null;
  heartbeat_at?: string | null;
  elapsed_seconds?: number | null;
  deadline_s?: number | null;
  isolation?: string;
  resumable?: boolean;
  checkpoint_ready?: boolean | null;
  log_counts?: JobLogCounts;
  resume?: Record<string, unknown> | null;
  timeout?: Record<string, unknown> | null;
  requested_by?: string;
  [key: string]: unknown;
}

/** The trimmed record `/api/jobs/active` and list summaries carry. */
export interface JobSummary {
  job_id: string;
  task_name: string;
  display_name?: string;
  kind: string;
  backend?: string;
  status: JobStatus;
  created_at: string;
  updated_at: string;
  heartbeat_at?: string | null;
  elapsed_seconds?: number | null;
  deadline_s?: number | null;
  timeout?: Record<string, unknown> | null;
  log_counts?: JobLogCounts;
}

export interface JobsResponse {
  jobs: JobRecord[];
}

export interface ActiveJobsResponse {
  jobs: JobSummary[];
  count: number;
}

export type LogLevel = "DEBUG" | "INFO" | "WARNING" | "ERROR" | "CRITICAL";

export interface LogEntry {
  seq: number;
  ts: string;
  level: LogLevel;
  logger: string;
  message: string;
  job_id: string;
  task_name: string | null;
  kind: string | null;
  [key: string]: unknown;
}

export interface JobLogsResponse {
  entries: LogEntry[];
  counts: Record<LogLevel, number>;
  total: number;
}

export interface GlobalLogsResponse extends JobLogsResponse {
  /** Counts across every severity under the non-severity filters (for the chips). */
  counts_all: Record<LogLevel, number>;
}

export interface JobLogQuery {
  level?: LogLevel;
  /** Comma-separated explicit severity set, e.g. "WARNING,ERROR". */
  levels?: string;
  query?: string;
  limit?: number;
  since_seq?: number;
  [key: string]: string | number | undefined;
}

export interface GlobalLogQuery {
  job_id?: string;
  task_name?: string;
  kind?: string;
  project_id?: string;
  level?: string;
  levels?: string;
  query?: string;
  limit?: number;
  since_seq?: number;
  [key: string]: string | number | undefined;
}

export interface TaskShare {
  user_id: number;
  username: string | null;
  is_active: boolean;
  role: "viewer" | "editor" | "owner";
  granted_by: number | null;
  created_at: string;
}

export interface TaskSharesResponse {
  kind: string;
  resource_id: string;
  shares: TaskShare[];
  auth_enforced: boolean;
}

export interface ShareGrantRequest {
  username: string;
  role: "viewer" | "editor" | "owner";
}

/* ------------------------------------------------------------------ */
/* Datasets                                                            */
/* ------------------------------------------------------------------ */

export interface PartitionInfo {
  name: string;
  rows: number;
  columns: string[];
  sha256?: string | null;
  fingerprint?: string | null;
  target?: string | null;
  owner?: string | null;
  lineage?: Record<string, unknown> | null;
  [key: string]: unknown;
}

export interface TaskConfig {
  target?: string | null;
  ignored_columns?: string[] | null;
  [key: string]: unknown;
}

export interface TaskDescription {
  config: TaskConfig;
  partitions: PartitionInfo[];
}

export interface PartitionPreview {
  partition: string;
  rows: number;
  columns: string[];
  dtypes: Record<string, string>;
  preview: Array<Record<string, unknown>>;
}

/** Common body of `impute`, `clip-outliers` and `deduplicate`. */
export interface TransformRequest {
  partition: string;
  new_partition: string;
  method: string;
  columns?: string[] | null;
  params?: Record<string, unknown>;
}

export interface TransformResponse extends PartitionInfo {
  transform: Record<string, unknown>;
}

export interface SensitiveValueFinding {
  column: string;
  pattern_counts: Record<string, number>;
  scanned_values: number;
}

export interface SensitiveScanReport {
  pii_columns: string[];
  sensitive_columns: string[];
  value_findings: SensitiveValueFinding[];
  value_scan: { rows_scanned: number; row_limit: number; truncated: boolean };
  warnings: string[];
}

export interface EncodeTargetRequest {
  partition: string;
  new_partition: string;
  method: "binary" | "ordinal";
  target?: string | null;
}

export interface EncodingPreviewColumn {
  column: string;
  dtype: string;
  kind: string;
  encoding: string;
  cardinality: number;
  missing: number;
  output_feature_count: number;
  output_columns: string[];
  output_columns_truncated: number;
  high_cardinality: boolean;
}

export interface EncodingPreviewResponse {
  input_features: string[];
  input_feature_count: number;
  output_features: string[];
  output_feature_count: number;
  shown_output_features: string[];
  preview: Array<Record<string, unknown>>;
  per_column: EncodingPreviewColumn[];
  sampled: boolean;
  sample_rows: number;
  notes: string[];
}

export interface PreflightMessage {
  code: string;
  severity: string;
  blocking?: boolean;
  message: string;
  columns?: string[];
  [key: string]: unknown;
}

export interface PreflightReport {
  partition: string;
  blocking: boolean;
  messages: PreflightMessage[];
  fhe: PreflightMessage[];
  [key: string]: unknown;
}

/* ------------------------------------------------------------------ */
/* Experiments & compilation                                           */
/* ------------------------------------------------------------------ */

export interface FHESearchSpace {
  n_bits_min?: number;
  n_bits_max?: number;
  error_mode?: "p_error" | "global_p_error" | string;
  p_error?: number | null;
  global_p_error?: number | null;
  rounding_threshold_bits?: number | number[] | null;
  max_depth?: Record<string, number> | null;
  n_estimators?: Record<string, number> | null;
}

export interface FHEBudget {
  max_bit_width?: number | null;
  max_estimated_latency_ms?: number | null;
}

export interface SearchEffort {
  cv?: number;
  max_iter?: number;
  min_evals?: number;
}

export interface ExperimentRequest {
  estimator?: string;
  strategy?: "surrogate" | "eoa" | "single" | string;
  max_generations?: number;
  surrogate_itrs?: number | null;
  fhe_search_space?: FHESearchSpace;
  fhe_budget?: FHEBudget;
  search?: SearchEffort;
  evaluation_mode?: "simulate" | "clear" | string;
  partition?: string;
  calibration_partition?: string;
  client_steps?: string[];
  model_params?: Record<string, unknown>;
  random_state?: number;
  label?: string | null;
}

export interface ExperimentSubmission {
  job_id: string;
  status: JobStatus;
  kind: string;
  spec?: Record<string, unknown>;
  resumed_from?: string;
  note?: string;
  [key: string]: unknown;
}

export interface CatalogEstimator {
  name: string;
  family: string | null;
  tasks: string[];
  defaults: Record<string, unknown>;
  bit_width_params: string[];
  rounding_capable: boolean;
  fhe_notes: string | null;
}

export interface CatalogResponse {
  estimators: CatalogEstimator[];
  limits: Record<string, unknown>;
  client_steps: string[];
  evaluation_modes: string[];
  presets: Record<string, Record<string, unknown>>;
  ciphertext_formats: string[];
  note: string;
}

export interface LeaderboardResponse {
  job_id: string;
  task_name: string;
  status: JobStatus;
  leaderboard: Record<string, unknown> | null;
  candidates?: ExperimentCandidate[];
  dataset: Record<string, unknown> | null;
  spec: Record<string, unknown> | null;
  audit: Record<string, unknown> | null;
}

/** One evaluated candidate from an experiment's search trial ledger. */
export interface ExperimentCandidate {
  trial: number | string | null;
  status?: string | null;
  stage?: string | null;
  params?: Record<string, unknown>;
  /** Integer for linear/MLP terminals; `{op_inputs, op_leaves}` for tree terminals. */
  n_bits?: number | Record<string, number> | null;
  max_depth?: number | null;
  n_estimators?: number | null;
  evaluation_mode?: string | null;
  cv_score?: number | null;
  folds_scored?: number | null;
  folds_admissible?: number | null;
  folds_rejected?: number | null;
  max_integer_bit_width?: number | null;
  programmable_bootstrap_count?: number | null;
  latency_ms_proxy?: number | null;
  overflow_count?: number | null;
  compile_failure_count?: number | null;
  violation_count?: number | null;
  violations?: string[];
  penalised?: boolean;
  pipeline_summary?: string;
  clear_score?: number | null;
  simulated_refit_score?: number | null;
  clear_vs_simulated_delta?: number | null;
  is_best?: boolean;
  error?: string | null;
}

export interface CompileRequest {
  estimator?: string;
  fhe_search_space?: FHESearchSpace;
  model_params?: Record<string, unknown>;
  client_steps?: string[];
  partition?: string;
  calibration_partition?: string;
  evaluation_mode?: string;
  random_state?: number;
  n_verify_samples?: number;
  ciphertext_format?: string;
  via_mlir?: boolean;
  rust_export?: boolean;
  verify_execute?: boolean;
  register_bundle?: boolean;
  federation_aggregation?: string | null;
  label?: string | null;
}

export interface CompileSubmission {
  job_id: string;
  status: JobStatus;
  kind: string;
  version: string;
}

export interface CompileStatus {
  job_id: string;
  status: JobStatus;
  version?: string;
  result: Record<string, unknown> | null;
  error: string | null;
  log_counts?: JobLogCounts;
}

/* ------------------------------------------------------------------ */
/* Bundles & registry                                                  */
/* ------------------------------------------------------------------ */

export interface BundleArtifactRecord {
  path: string;
  role?: string;
  sha256?: string;
  bytes?: number;
  [key: string]: unknown;
}

export interface BundleFheSummary {
  ciphertext_format?: string | null;
  /** Integer for linear/MLP terminals; `{op_inputs, op_leaves}` for tree terminals. */
  n_bits?: number | Record<string, number> | null;
  max_integer_bit_width?: number | null;
  programmable_bootstrap_count?: number | null;
  compilation_seconds?: number | null;
  target?: Record<string, unknown> | null;
  stage_passed?: boolean | null;
  [key: string]: unknown;
}

export interface BundleVersionEntry {
  version: string;
  path?: string;
  state?: string;
  created_at?: string;
  target?: Record<string, unknown> | null;
  estimator?: string;
  manifest_digest?: string | null;
  manifest_digest_now?: string | null;
  integrity_error?: string;
  metrics?: Record<string, unknown> | null;
  fhe?: BundleFheSummary;
  artifacts?: BundleArtifactRecord[];
  known_gaps?: string[];
  [key: string]: unknown;
}

export interface BundleListResponse {
  task_name: string;
  versions: BundleVersionEntry[];
  host: Record<string, unknown>;
  aliases?: Record<string, string>;
  named_aliases?: Record<string, { model_version: string; state?: string }>;
}

export interface BaselineRequest {
  estimator?: string;
  client_steps?: string[];
  model_params?: Record<string, unknown>;
  partition?: string;
  calibration_partition?: string;
  n_bits?: number;
  error_mode?: string;
  p_error?: number | null;
  global_p_error?: number | null;
  rounding_threshold_bits?: number | number[] | null;
  random_state?: number;
  n_verify_samples?: number;
  rust_export?: boolean;
  verify_execute?: boolean;
  version?: string | null;
  label?: string | null;
}

export interface BundleVerifyResult {
  verified: boolean;
  manifest_digest?: string;
  error?: string;
  path?: string;
  note?: string;
  [key: string]: unknown;
}

export interface RunConfig {
  task_name: string;
  version: string;
  path: string;
  schema_version?: number;
  manifest_digest?: string;
  created_at?: string;
  estimator?: string;
  metrics?: Record<string, unknown>;
  known_gaps?: string[];
  fhe: Record<string, unknown>;
  calibration?: Record<string, unknown> | null;
  dataset_fingerprint?: string | null;
  hardware?: Record<string, unknown>;
  artifacts?: Array<Record<string, unknown>>;
  api?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface RegistryTaskResponse {
  task_name: string;
  host: Record<string, unknown>;
  versions: Record<string, BundleVersionEntry>;
  /** Lifecycle pointers (``latest``, ``candidate``, ``production``, …) → version id. */
  aliases: Record<string, string>;
  named_aliases: Record<string, { model_version: string; state?: string; [key: string]: unknown }>;
  history: Array<Record<string, unknown>>;
  /** Audit log: register / promote / approval / rollback / alias events. */
  audit?: Array<Record<string, unknown>>;
}

export interface TasksResponse {
  tasks: string[];
}

export interface PromoteRequest {
  state: string;
  allow_cross_architecture?: boolean;
  approvers?: string[];
  required_approvals?: number;
}

export interface PromoteResponse {
  task_name: string;
  version: string;
  state: string;
  host: Record<string, unknown>;
  target: Record<string, unknown> | null;
  approvers?: string[];
  required_approvals?: number;
  approvals_recorded?: number;
  cross_architecture_record_only: boolean;
  note: string;
}

export interface RollbackRequest {
  state: string;
  model_version?: string | null;
}

export interface RollbackResponse {
  status: string;
  task_name: string;
  state: string;
  previous: string | null;
  model_version: string | null;
  aliases: Record<string, string>;
  note: string;
}

export interface NamedAliasRequest {
  name: string;
  model_version: string;
}

export interface RecompileRequest {
  partition?: string;
  new_version?: string | null;
}

export interface RecompileResponse {
  task_name: string;
  from_version: string;
  version: string;
  target: Record<string, unknown> | null;
  metrics: Record<string, unknown>;
}

/* ------------------------------------------------------------------ */
/* Evaluation & explainability                                         */
/* ------------------------------------------------------------------ */

export interface NestedCVRequest {
  estimator?: string;
  fhe_search_space?: FHESearchSpace;
  param_grid?: Record<string, unknown[]> | null;
  outer_splits?: number;
  inner_splits?: number;
  scoring?: string | null;
  partition?: string;
  calibration_fraction?: number;
  random_state?: number;
}

export interface CompareRequest {
  version_a: string;
  version_b: string;
  partition?: string;
}

export interface FidelityRequest {
  partition?: string;
  n_bins?: number;
}

export interface EvaluationVersionsResponse {
  task_name: string;
  versions: Record<string, BundleVersionEntry>;
}

export interface GlobalExplainRequest {
  partition?: string;
  n_repeats?: number;
  features?: string[] | null;
  pdp_features?: string[] | null;
  ale_features?: string[] | null;
  grid_resolution?: number;
  bins?: number;
  max_rows?: number;
}

export interface SensitivityRequest {
  partition?: string;
  method?: "sobol" | "morris" | "delta" | string;
  samples?: number;
  max_rows?: number;
  features?: string[] | null;
}

export interface ExplainReportRequest {
  version: string;
  partition?: string;
  title?: string;
  importance?: boolean;
  pdp_features?: string[] | null;
  ale_features?: string[] | null;
  pdp_grid?: number;
  bins?: number;
  local_rows?: number;
  sensitivity?: "sobol" | "morris" | "delta" | "off";
  sensitivity_samples?: number;
  max_rows?: number;
  pdf?: boolean;
}

export interface ReportSubmission {
  job_id: string;
  status: JobStatus;
  kind: string;
}

export interface ReportStatus {
  job_id: string;
  status: JobStatus;
  result: Record<string, unknown> | null;
  error: string | null;
}

export type ReportFilename = "report.md" | "results.json" | "report.tex" | "report.pdf" | "report.zip";

export interface GateRequest {
  partition?: string;
  min_accuracy?: number | null;
  max_accuracy_drop?: number;
  min_label_agreement?: number;
  max_bit_width?: number;
  require_encrypted_sanity?: boolean;
  encrypted_tolerance?: number;
  encrypted_rows?: number;
}

export interface GateVerdict {
  gate: string;
  passed: boolean;
  detail: string;
  skipped?: boolean;
  observed?: unknown;
  policy?: unknown;
  required?: unknown;
  manifest_digest?: string;
  metrics?: Record<string, unknown>;
  mode?: string;
  [key: string]: unknown;
}

export interface GateEvaluation {
  task_name?: string;
  version?: string;
  partition?: string;
  dataset?: Record<string, unknown>;
  passed: boolean;
  failed_gates?: string[];
  gates: GateVerdict[];
  circuit_provenance?: Record<string, unknown>;
  mode?: string;
  note?: string;
  [key: string]: unknown;
}

/* ------------------------------------------------------------------ */
/* Evaluation keys & inference                                         */
/* ------------------------------------------------------------------ */

export interface KeyRecord {
  key_uid: string;
  user_id: number | string;
  task_name: string;
  model_version: string;
  arch: string | null;
  bytes: number;
  sha256: string;
  created_at: string;
  expires_at: string | null;
  ciphertext_format?: string | null;
}

export interface KeyUploadResponse {
  key_uid: string;
  model_version: string;
  arch: string | null;
  ciphertext_format?: string | null;
  bytes: number;
  sha256: string;
  created_at: string;
  expires_at: string | null;
}

export interface KeyListResponse {
  keys: KeyRecord[];
  count: number;
}

export interface ModelInfo {
  task_name?: string;
  model_version?: string;
  [key: string]: unknown;
}

export interface ModelsResponse {
  models: ModelInfo[];
  host: Record<string, unknown>;
}

/* ------------------------------------------------------------------ */
/* Projects                                                            */
/* ------------------------------------------------------------------ */

export type ProjectStatus = "proposed" | "under_investigation" | "inconclusive" | string;

export interface ProjectCreate {
  title: string;
  question: string;
  hypothesis: string;
  task_name?: string | null;
  decision?: string | null;
}

export interface ProjectPatch {
  status?: ProjectStatus;
  decision?: string | null;
  notes?: string | null;
}

export interface EvidenceAppend {
  kind: "experiment" | "compilation" | "evaluation" | "fidelity" | "gate" | "note";
  summary: string;
  refs?: Record<string, unknown>;
}

export interface EvidenceEntry {
  evidence_id: string;
  kind: string;
  summary: string;
  refs: Record<string, unknown>;
  recorded_at: string;
  recorded_by: string;
}

export interface Project extends Json {
  project_id: string;
  title: string;
  question: string;
  hypothesis: string;
  task_name: string | null;
  decision: string | null;
  status: ProjectStatus;
  notes: string | null;
  created_at: string;
  created_by: string;
  updated_at: string;
  evidence?: EvidenceEntry[];
  evidence_count?: number;
  history?: Array<Record<string, unknown>>;
}

/* ------------------------------------------------------------------ */
/* Experiment design                                                   */
/* ------------------------------------------------------------------ */

export interface DesignVariable {
  name: string;
  low: number;
  high: number;
}

export interface LatinHypercubeRequest {
  n_samples: number;
  random_state?: number | null;
}

export interface SuggestNextRequest {
  variables: DesignVariable[];
  samples: number[][];
  values: number[];
  n_candidates?: number;
  beta?: number;
  random_state?: number | null;
}

export interface LatinHypercubeResponse {
  columns: string[];
  points: number[][];
}

export interface SuggestNextResponse {
  columns: string[];
  result: Record<string, unknown>;
}

/* ------------------------------------------------------------------ */
/* Dataset-level feature analysis                                      */
/* ------------------------------------------------------------------ */

export interface SensitivityRunRequest {
  partition?: string;
  method?: "sobol" | "morris" | "delta-mmnt" | string;
  n_features_to_select?: number;
  num_smpl?: number;
  max_rows?: number;
}

export interface SensitivitySubmission {
  job_id: string;
  status: JobStatus;
  kind: string;
}

export interface SensitivityResult {
  method: string;
  estimator?: string | null;
  partition: string;
  target: string;
  feature_columns: string[];
  excluded_feature_names: string[];
  row_count: number;
  num_smpl: number;
  n_features_to_select: number;
  top_feature_indices: number[];
  top_feature_names: string[];
  weights: Array<number | null>;
  interpretation?: Record<string, unknown>;
}

export interface CorrelationThresholdResponse {
  threshold: number;
  partition: string;
  feature_columns: string[];
  kept_feature_names: string[];
  dropped_feature_names: string[];
  excluded_feature_names: string[];
  row_count: number;
  interpretation?: Record<string, unknown>;
}

export interface CorrelationMatrixResponse {
  task_name: string;
  partition: string;
  kind: string;
  labels: string[];
  columns: string[];
  values: Array<Array<number | null>>;
  excluded_feature_names: string[];
  row_count: number;
  interpretation?: Record<string, unknown>;
}

/* ------------------------------------------------------------------ */
/* Multi-dataset (cohort) EDA and linkage                              */
/* ------------------------------------------------------------------ */

export interface CohortCompareRequest {
  datasets: string[];
  reference?: string | null;
  features?: string[] | null;
  target?: string | null;
  alpha?: number;
  correction?: "bh" | "holm" | "none";
  max_rows?: number | null;
  max_columns?: number;
  seed?: number;
  include_joint?: boolean;
  include_support?: boolean;
  n_permutations?: number;
  kernel_max_rows?: number;
  support_max_rows?: number;
}

export interface CohortOverviewRow {
  dataset: string;
  rows: number;
  columns: number;
  duplicate_rows: number;
  duplicate_rate: number;
  schema_hash: string;
}

export interface CohortFeatureRow {
  column: string;
  kind?: string | null;
  reason?: string | null;
  n_reference?: number | null;
  n_current?: number | null;
  raw_p?: number | null;
  q_value?: number | null;
  flagged?: boolean;
  flags?: string[];
  significant?: boolean;
  [key: string]: unknown;
}

export interface CohortOmnibusRow {
  column: string;
  kind?: string | null;
  test?: string | null;
  p_method?: string | null;
  statistic?: number | null;
  df?: number | null;
  raw_p?: number | null;
  q_value?: number | null;
  significant?: boolean;
  effect?: number | null;
  effect_measure?: string | null;
  reason?: string | null;
  [key: string]: unknown;
}

export interface CohortMatrixCell {
  dataset: string;
  flagged_features: number;
  significant_features: number;
  tested_features: number;
  self?: boolean;
}

export interface CohortMatrixRow {
  dataset: string;
  cells: CohortMatrixCell[];
}

export interface CohortPairSummary {
  reference: string;
  current: string;
  family_size: number;
  features: CohortFeatureRow[];
  [key: string]: unknown;
}

export interface CohortConsolidatedFeature {
  column: string;
  kind?: string | null;
  pairwise_tested?: number;
  flagged_pairs?: number;
  flagged?: boolean;
  flags?: string[];
  max_effect?: number | null;
  max_effect_measure?: string | null;
  max_effect_pair?: string[] | null;
  omnibus_test?: string | null;
  omnibus_raw_p?: number | null;
  omnibus_q_value?: number | null;
  omnibus_significant?: boolean;
  omnibus_effect?: number | null;
  reason?: string | null;
  [key: string]: unknown;
}

export interface CohortFlagEntry {
  column: string;
  reference: string;
  current: string;
  flags: string[];
}

export interface CohortMarginalBlock {
  datasets?: string[];
  reference?: string;
  target?: string | null;
  correction: string;
  alpha: number;
  family_size: number;
  omnibus_family_size: number;
  thresholds?: Record<string, Record<string, number>>;
  omnibus: CohortOmnibusRow[];
  pairwise: {
    family_size: number;
    pairs: CohortPairSummary[];
    matrix: CohortMatrixRow[];
  };
  features: CohortConsolidatedFeature[];
  flags: CohortFlagEntry[];
  scope?: string;
  caveats?: string[];
}

export interface CohortSchemaBlock {
  columns?: {
    common?: string[];
    union?: string[];
    only?: Record<string, string[]>;
    truncated?: boolean;
  };
  type_mismatches?: Array<{
    column: string;
    types: Record<string, string | null>;
    reason: string;
  }>;
  missingness?: Array<{
    column: string;
    role?: string;
    datasets: Record<string, number>;
    max_rate?: number;
    spread?: number;
  }>;
  target?: {
    column?: string | null;
    present?: Record<string, boolean>;
    composition?: Record<
      string,
      { n: number; n_unique: number; counts: Record<string, number>; shares: Record<string, number> } | null
    >;
    total_variation?: Record<string, number | null>;
  };
  numeric_ranges?: Array<{
    column: string;
    datasets: Record<
      string,
      { count: number; min: number | null; max: number | null; deciles?: number[] | null; reason?: string }
    >;
    outside_reference_share?: Record<string, number | null>;
  }>;
  provenance?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface CohortJointBlock {
  correlations?: Array<{
    reference: string;
    current: string;
    features: string[];
    n_reference: number;
    n_current: number;
    frobenius: number | null;
    max_abs_difference: number | null;
    raw_p: number | null;
    reason?: string | null;
    [key: string]: unknown;
  }>;
  distance?: Array<{
    reference: string;
    current: string;
    features: string[];
    energy?: { statistic: number | null; raw_p: number | null };
    mmd?: { statistic: number | null; bandwidth: number | null; raw_p: number | null };
    reason?: string | null;
    [key: string]: unknown;
  }>;
  permanova?: {
    distance?: string | null;
    features?: string[];
    statistic?: number | null;
    raw_p?: number | null;
    df_between?: number | null;
    df_within?: number | null;
    n_total?: number;
    n_datasets?: number;
    n_permutations?: number;
    reason?: string | null;
    [key: string]: unknown;
  };
  pca?: {
    features?: string[];
    n_components?: number;
    explained_variance_ratio?: number[];
    scores?: Record<string, number[][]>;
    n_per_dataset?: Record<string, number>;
    reason?: string | null;
    [key: string]: unknown;
  };
  provenance?: Record<string, unknown>;
}

export interface CohortSupportEntry {
  source: string;
  target: string;
  features: string[];
  n_source: number;
  n_target: number;
  k?: number | null;
  outside_rate?: number | null;
  source_nn_p95?: number | null;
  source_nn_median?: number | null;
  target_to_source_quantiles?: { median: number; p90: number; p95: number; max: number } | null;
  target_knn_mean_quantiles?: { median: number; p90: number; p95: number; max: number } | null;
  reason?: string | null;
  [key: string]: unknown;
}

export interface CohortSupportBlock {
  k?: number;
  support: CohortSupportEntry[];
  provenance?: Record<string, unknown>;
  [key: string]: unknown;
}

export interface CohortCompareResponse {
  mode: string;
  task_name: string;
  datasets: string[];
  reference: string;
  target: string | null;
  generated_at?: string;
  schema: CohortSchemaBlock;
  overview: CohortOverviewRow[];
  marginal: CohortMarginalBlock;
  joint?: CohortJointBlock;
  support?: CohortSupportBlock;
  provenance?: Record<string, unknown>;
}

export interface CohortLinkageRequest {
  left: string;
  right: string;
  mode?: "discover" | "exact";
  columns?: string[] | null;
  left_key?: string | string[] | null;
  right_key?: string | string[] | null;
  target?: string | null;
  numeric_tolerance?: number;
  max_examples?: number;
  selection_bias_bootstrap?: number;
  max_bias_columns?: number;
  seed?: number;
}

export interface CohortKeyStatsRow {
  column: string;
  rows: number;
  null_count: number;
  null_rate: number;
  n_unique: number;
  uniqueness_rate: number;
  duplicate_rows: number;
  max_rows_per_key: number;
  mean_rows_per_key?: number | null;
  exact_key: boolean;
  candidate: boolean;
}

export interface CohortInclusionDependency {
  child_side: string;
  child_column: string;
  parent_side: string;
  parent_column: string;
  matched_rows: number;
  child_non_null_rows: number;
  child_null_count: number;
  coverage: number | null;
  orphan_rows: number;
  orphan_rate: number | null;
  n_distinct_child: number;
  n_distinct_parent: number;
  overlap_distinct: number;
  jaccard: number | null;
  cardinality: string;
  child_exact_key: boolean;
  parent_exact_key: boolean;
  child_max_rows_per_key: number;
  parent_max_rows_per_key: number;
}

export interface CohortRenamedColumn {
  left_column: string;
  right_column: string;
  name_similarity: number;
  value_overlap: number | null;
  jaccard: number | null;
  shared_distinct: number;
  reason: string;
}

export interface CohortConflictRow {
  column: string;
  comparable_rows: number;
  agree_rows: number;
  conflict_rows: number;
  agree_rate: number | null;
  null_mismatch_rows: number;
  both_null_rows: number;
  examples: Array<{
    left_key: Record<string, unknown>;
    right_key: Record<string, unknown>;
    left_value: unknown;
    right_value: unknown;
  }>;
}

export interface CohortSelectionBiasSide {
  matched_rows: number;
  unmatched_rows: number;
  features: CohortFeatureRow[];
  family_size: number;
  flagged_features: string[];
  reason?: string | null;
}

export interface CohortJoinDiagnostics {
  left_rows: number;
  right_rows: number;
  left_key: string[];
  right_key: string[];
  joined_rows: number;
  cardinality: string;
  left: {
    rows: number;
    matched_rows: number;
    unmatched_rows: number;
    orphan_rows: number;
    matched_rate: number;
    null_key_rows: number;
    duplicate_key_rows: number;
    [key: string]: unknown;
  };
  right: {
    rows: number;
    matched_rows: number;
    unmatched_rows: number;
    orphan_rows: number;
    matched_rate: number;
    null_key_rows: number;
    duplicate_key_rows: number;
    [key: string]: unknown;
  };
  fan_out: {
    max_right_rows_per_left_row: number;
    mean_right_rows_per_left_row: number | null;
    max_left_rows_per_right_row: number;
    mean_left_rows_per_right_row: number | null;
    one_to_one: boolean;
  };
  shared_columns: string[];
  conflict_matrix: CohortConflictRow[];
  selection_bias: {
    left: CohortSelectionBiasSide;
    right: CohortSelectionBiasSide;
  };
  leakage: {
    target?: string | null;
    flagged: boolean;
    join_keys: Array<{ side: string; column: string; reason: string }>;
    flagged_columns: Array<{
      side: string;
      column: string;
      reason: string;
      evidence?: Record<string, unknown>;
    }>;
  };
  provenance?: Record<string, unknown>;
}

export interface CohortLinkageKeys {
  left_rows: number;
  right_rows: number;
  columns?: {
    left: string[];
    right: string[];
    common: string[];
    only_left: string[];
    only_right: string[];
    truncated?: boolean;
  };
  primary_keys: {
    left: CohortKeyStatsRow[];
    right: CohortKeyStatsRow[];
  };
  composite_keys: {
    left: Array<{ columns: string[]; rows: number; n_unique: number; exact_key: boolean }>;
    right: Array<{ columns: string[]; rows: number; n_unique: number; exact_key: boolean }>;
  };
  inclusion_dependencies: CohortInclusionDependency[];
  renamed_columns: CohortRenamedColumn[];
  provenance?: Record<string, unknown>;
}

export interface CohortLinkageResponse {
  mode: string;
  task_name: string;
  left: string;
  right: string;
  analysis: "discover" | "exact";
  target?: string | null;
  keys: CohortLinkageKeys;
  join: CohortJoinDiagnostics | null;
}

export interface CohortReportParams {
  datasets: string;
  reference?: string;
  target?: string;
  fmt?: "md" | "json" | "pdf" | "zip";
  alpha?: number;
  correction?: "bh" | "holm" | "none";
  max_rows?: number | null;
  max_columns?: number;
  seed?: number;
  include_joint?: boolean;
  include_support?: boolean;
  n_permutations?: number;
  kernel_max_rows?: number;
  support_max_rows?: number;
  left?: string;
  right?: string;
  left_key?: string;
  right_key?: string;
}

export interface CohortReportPayload extends CohortCompareResponse {
  linkage?: {
    left: string;
    right: string;
    keys: CohortLinkageKeys;
    join: CohortJoinDiagnostics | null;
  };
}

export interface CohortReportJson {
  markdown: string;
  payload: CohortReportPayload;
  mode: string;
}


/* ------------------------------------------------------------------ */
/* Federation (plan F1-F6)                                             */
/* ------------------------------------------------------------------ */

export type FederationStrategy = "mean" | "sample_weighted" | "forest_union";

export interface FederationImportRecord {
  import_id: string;
  task_name?: string | null;
  filename?: string | null;
  uploader?: string | null;
  uploaded_at?: string | null;
  bytes?: number | null;
  sha256?: string | null;
  schema_version?: string | null;
  schema_sha256?: string | null;
  family?: string | null;
  party_id?: string | null;
  created_at?: string | null;
  n_features?: number | null;
  feature_names?: string[] | null;
  dtypes?: string[] | null;
  preprocessor_sha256?: string | null;
  hyperparams?: Record<string, unknown> | null;
  n_arrays?: number | null;
  arrays?: Record<string, unknown> | null;
  files?: Record<string, unknown> | Record<string, unknown>[] | null;
  summary?: Record<string, unknown> | null;
}

export interface FederationImportsResponse {
  task_name: string;
  imports: FederationImportRecord[];
  count: number;
  limit: number;
}

export type FederationPreprocessorPolicy =
  | { kind: "identity" }
  | { kind: "fit"; partition?: string; transformer?: "StandardScaler" | "MinMaxScaler" }
  | { kind: "supplied"; source_version?: string };

export interface FederationDpPolicy {
  enabled: boolean;
  epsilon?: number | null;
  delta?: number;
  clip_norm?: number;
  seed?: number | null;
}

export interface FederationAggregateRequest {
  strategy: FederationStrategy;
  import_ids?: string[] | null;
  weights?: Record<string, number> | null;
  preprocessor?: FederationPreprocessorPolicy;
  dp?: FederationDpPolicy;
  n_bits?: number;
  partition?: string;
}

export interface FederationDpBlock {
  mechanism?: string;
  accountant?: string;
  epsilon?: number;
  delta?: number;
  clip_norm?: number;
  sensitivity?: number;
  sigma?: number;
  n_parties?: number;
  max_weight?: number;
  clipped_parties?: number;
  seed?: number | null;
  check?: {
    delta?: number;
    achieved_epsilon?: number;
    delta_le_requested?: boolean;
    [key: string]: unknown;
  };
  [key: string]: unknown;
}

export interface FederationDpValue {
  dp?: FederationDpBlock | "none" | null;
  federation?: { dp?: FederationDpBlock | "none" | null; [key: string]: unknown };
  [key: string]: unknown;
}

export interface FederationAggregationSummary {
  aggregation_id: string;
  task_name?: string | null;
  strategy?: FederationStrategy | string | null;
  party_ids?: string[];
  n_parties?: number;
  schema_sha256?: string | null;
  preprocessor_sha256?: string | null;
  preprocessor_policy?: Record<string, unknown> | null;
  dp?: FederationDpBlock | "none" | null;
  n_bits?: number | null;
  created_at?: string | null;
  status?: string | null;
}

export interface FederationAggregationsResponse {
  task_name: string;
  aggregations: FederationAggregationSummary[];
  count: number;
}

export interface FederationPartyProvenance {
  party_id?: string;
  import_id?: string;
  import_sha256?: string | null;
  family?: string | null;
  weight?: number;
  [key: string]: unknown;
}

export interface FederationAggregationDetail extends FederationAggregationSummary {
  files?: string[];
  parties?: FederationPartyProvenance[];
  feature_names?: string[];
  dtypes?: string[];
  aggregated_model?: Record<string, unknown>;
  partition?: { name?: string; rows?: number; sha256?: string | null };
  aggregated_modelcard_sha256?: string | null;
  requested_by?: string | null;
  federation?: Record<string, unknown>;
  [key: string]: unknown;
}

/**
 * P3 — Model Bundles, calibration & compilation.
 *
 * P3.1: bundles table (alias, state, architecture badge, bit-width, simulated score)
 *       merging registered bundles with compile jobs, and the Train Baseline modal
 *       (`POST /api/bundles/{task}/baseline`: one fixed pipeline, no search).
 * P3.2: Calibrate & Compile drawer (`POST /api/bundles/{task}/{version}/compile`) with
 *       calibration partition, ciphertext format, MLIR/Rust export, verify samples and a
 *       live compilation job tracker.
 * P3.3: bundle inspector — split-pipeline diagram, per-artifact SHA-256/size/downloads,
 *       fail-closed Verify Integrity, lineage (run-config) and report downloads.
 *
 * Every predictive number shown is the manifest's `metrics_mode` (simulated), never an
 * encrypted score; encrypted claims live on the Quality Gates page.
 */

import { useEffect, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import {
  bundleManifest,
  bundleReportMarkdown,
  bundleRunConfig,
  catalog,
  compileStatus,
  compileVersion,
  describeTask,
  downloadBundleArtifact,
  listBundles,
  listJobs,
  trainBaseline,
  verifyBundle,
} from "../api";
import type {
  BaselineRequest,
  BundleArtifact,
  BundleVersionEntry,
  CatalogEstimator,
  CompileRequest,
  CompileStatus,
  FHESearchSpace,
  JobRecord,
  PartitionInfo,
  RunConfig,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  downloadBlob,
  Stat,
  StatusBadge,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

/** Collapse the int | [min,max] | {op_inputs, op_leaves} shapes to one width. */
function numericNBits(value: unknown): number | null {
  if (typeof value === "number" && Number.isFinite(value)) return value;
  if (Array.isArray(value)) {
    const numbers = value.filter(
      (entry): entry is number => typeof entry === "number" && Number.isFinite(entry),
    );
    return numbers.length ? Math.max(...numbers) : null;
  }
  if (value && typeof value === "object") {
    const numbers = Object.values(value as Record<string, unknown>).filter(
      (entry): entry is number => typeof entry === "number" && Number.isFinite(entry),
    );
    return numbers.length ? Math.max(...numbers) : null;
  }
  return null;
}

const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);
const DIRECT_ARTIFACTS = new Set(["client.zip", "server.zip", "preprocessor.joblib"]);

function fmtBytes(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} kB`;
  return `${(value / (1024 * 1024)).toFixed(2)} MB`;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function optionalNumber(text: string): number | null {
  if (!text.trim()) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

function parseRounding(text: string): number | number[] | null {
  if (!text.trim()) return null;
  const parts = text
    .split(/[,\s]+/)
    .filter(Boolean)
    .map((part) => Number(part));
  if (!parts.length || parts.some((value) => !Number.isInteger(value) || value < 2 || value > 16)) {
    return null;
  }
  return parts.length === 1 ? parts[0] : parts;
}

function formatNBits(value: unknown): string {
  if (typeof value === "number") return String(value);
  if (Array.isArray(value)) return value.join(", ");
  if (value && typeof value === "object") {
    const entries = Object.entries(value as Record<string, unknown>);
    if (entries.length) return entries.map(([key, item]) => `${key}=${String(item)}`).join(", ");
  }
  return "—";
}

function targetText(record: Record<string, unknown> | null | undefined): string {
  const target = asRecord(record);
  if (!target.os && !target.arch) return "—";
  return `${String(target.os ?? "?")}/${String(target.arch ?? "?")} · ${String(target.device ?? "?")}`;
}

function aliasTone(alias: string): "ok" | "info" | "warn" | "muted" {
  if (alias === "production") return "ok";
  if (alias === "staging" || alias === "validated") return "info";
  if (alias === "latest" || alias === "candidate") return "muted";
  return "info";
}

/* ------------------------------------------------------------------ */
/* Compilation job polling                                             */
/* ------------------------------------------------------------------ */

function useCompileJob(task: string, jobId: string | null) {
  return useQuery({
    queryKey: ["compile-status", task, jobId],
    queryFn: () => compileStatus(task, jobId as string),
    enabled: !!jobId,
    retry: false,
    refetchInterval: (query) => {
      const status = (query.state.data as CompileStatus | undefined)?.status;
      return status && TERMINAL.has(status) ? false : 1500;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
}

function CompileJobCard({
  jobId,
  version,
  query,
}: {
  jobId: string | null;
  version: string | null;
  query: ReturnType<typeof useCompileJob>;
}) {
  if (!jobId) return null;
  const job = query.data;
  const result = asRecord(job?.result);
  const passed = result.passed;
  const failedCompile = job?.status === "completed" && passed === false;
  return (
    <Card
      title="Compilation job"
      sub="Calibration → compile → simulation gate runs in an isolated child process."
    >
      <div className="row" style={{ alignItems: "center" }}>
        <span className="muted">Job</span>
        <span className="mono-cell">{jobId}</span>
        {job && <StatusBadge status={job.status} />}
        {version && (
          <>
            <span className="muted">version</span>
            <span className="mono-cell">{version}</span>
          </>
        )}
        <Link to="/jobs" className="btn small">
          Job tracker
        </Link>
      </div>
      {query.isError && <ErrorNote error={query.error} />}
      {job?.error && <ErrorNote error={job.error} />}
      {failedCompile && (
        <ErrorNote
          error={
            result.message
              ? String(result.message)
              : "compilation failed; no bundle was written (see the job tracker)"
          }
        />
      )}
      {job?.status === "completed" && passed === true && (
        <div className="ok-text" style={{ marginTop: 8 }}>
          Bundle <span className="mono-cell">{String(result.version ?? version ?? "—")}</span>{" "}
          compiled and registered. Verified: {String(result.verified ?? "—")}; target{" "}
          {targetText(asRecord(result.target))}; simulated accuracy{" "}
          {fmtNum(asRecord(result.metrics).accuracy_simulated)}.
        </div>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------------ */
/* P3.2 Calibrate & Compile drawer                                     */
/* ------------------------------------------------------------------ */

interface CompileInitial {
  version: string;
  estimator: string;
  clientStep: string;
  partition: string;
  calibrationPartition: string;
  nBits: number;
  errorMode: "p_error" | "global_p_error";
  errorRate: string;
  roundingText: string;
  nVerify: number;
  ciphertextFormat: string;
  rustExport: boolean;
  verifyExecute: boolean;
  randomState: number;
  modelParams: Record<string, unknown>;
}

function CompileDrawer({
  task,
  initial,
  partitions,
  estimators,
  clientSteps,
  onClose,
  onInspect,
}: {
  task: string;
  initial: CompileInitial;
  partitions: PartitionInfo[];
  estimators: CatalogEstimator[];
  clientSteps: string[];
  onClose: () => void;
  onInspect: (version: string) => void;
}) {
  const queryClient = useQueryClient();
  const [form, setForm] = useState<CompileInitial>(initial);
  const [clientError, setClientError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: string; version: string } | null>(null);
  const handledJob = useRef<string | null>(null);

  const set = <K extends keyof CompileInitial>(key: K, value: CompileInitial[K]) =>
    setForm((previous) => ({ ...previous, [key]: value }));

  const selectedEstimator = estimators.find((entry) => entry.name === form.estimator) ?? null;
  const roundingCapable = selectedEstimator?.rounding_capable ?? false;

  const mutation = useMutation({
    mutationFn: (args: { version: string; body: CompileRequest }) =>
      compileVersion(task, args.version, args.body),
    onSuccess: (submission) => setJob({ id: submission.job_id, version: submission.version }),
  });
  const jobQuery = useCompileJob(task, job?.id ?? null);

  useEffect(() => {
    if (
      job &&
      jobQuery.data &&
      TERMINAL.has(jobQuery.data.status) &&
      handledJob.current !== job.id
    ) {
      handledJob.current = job.id;
      void queryClient.invalidateQueries({ queryKey: ["bundles", task] });
      void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
    }
  }, [job, jobQuery.data, queryClient, task]);

  const submit = () => {
    setClientError(null);
    const version = form.version.trim();
    if (!version) return setClientError("New version name is required (never overwrite a bundle).");
    if (!form.partition) return setClientError("Pick a training partition.");
    if (!Number.isInteger(form.nBits) || form.nBits < 2 || form.nBits > 8) {
      return setClientError("n_bits must be an integer in [2, 8].");
    }
    if (!Number.isInteger(form.nVerify) || form.nVerify < 1 || form.nVerify > 20) {
      return setClientError("n_verify_samples must be an integer in [1, 20].");
    }
    const rate = optionalNumber(form.errorRate);
    if (form.errorRate.trim() && rate === null) {
      return setClientError("Error rate must be a number or blank.");
    }
    if (form.roundingText.trim() && roundingCapable && parseRounding(form.roundingText) === null) {
      return setClientError(
        "rounding_threshold_bits must be integers in [2, 16] (e.g. 6 or 4,6), or blank.",
      );
    }
    const fheSpace: FHESearchSpace = {
      n_bits_min: form.nBits,
      n_bits_max: form.nBits,
      error_mode: form.errorMode,
      p_error: form.errorMode === "p_error" ? rate : null,
      global_p_error: form.errorMode === "global_p_error" ? rate : null,
      rounding_threshold_bits: roundingCapable ? parseRounding(form.roundingText) : null,
    };
    const body: CompileRequest = {
      estimator: form.estimator,
      fhe_search_space: fheSpace,
      model_params: form.modelParams,
      client_steps: [form.clientStep],
      partition: form.partition,
      calibration_partition: form.calibrationPartition.trim() || "calibration",
      evaluation_mode: "simulate",
      random_state: form.randomState,
      n_verify_samples: form.nVerify,
      ciphertext_format: form.ciphertextFormat,
      via_mlir: true,
      rust_export: form.rustExport,
      verify_execute: form.verifyExecute,
      register_bundle: true,
      label: `compile ${version}`,
    };
    mutation.mutate({ version, body });
  };

  const liveJob = jobQuery.data && !TERMINAL.has(jobQuery.data.status);
  const completedPassed =
    jobQuery.data?.status === "completed" && asRecord(jobQuery.data.result).passed === true;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Calibrate and compile"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-head">
          <div>
            <h2>Calibrate &amp; Compile</h2>
            <div className="muted">
              Fits one pipeline, calibrates the inputset, compiles the circuit and runs the
              simulated release gate, then registers a new candidate bundle.
            </div>
          </div>
          <button type="button" className="btn small" onClick={onClose}>
            Close
          </button>
        </div>

        <fieldset>
          <legend>Identity &amp; data</legend>
          <div className="field">
            <label htmlFor="cc-version">New model version (required)</label>
            <input
              id="cc-version"
              value={form.version}
              onChange={(event) => set("version", event.target.value)}
              placeholder="e.g. v2 or baseline-lr-b4"
            />
          </div>
          <div className="row">
            <div className="field" style={{ flex: "1 1 220px" }}>
              <label htmlFor="cc-estimator">Estimator</label>
              <select
                id="cc-estimator"
                value={form.estimator}
                onChange={(event) => set("estimator", event.target.value)}
              >
                {estimators.length === 0 && <option value={form.estimator}>{form.estimator}</option>}
                {estimators.map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name}
                    {entry.rounding_capable ? " · rounding" : ""}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="cc-client-step">Client preprocessor</label>
              <select
                id="cc-client-step"
                value={form.clientStep}
                onChange={(event) => set("clientStep", event.target.value)}
              >
                {clientSteps.map((step) => (
                  <option key={step} value={step}>
                    {step}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="cc-partition">Training partition</label>
              <select
                id="cc-partition"
                value={form.partition}
                onChange={(event) => set("partition", event.target.value)}
              >
                {partitions.length === 0 && <option value={form.partition}>{form.partition}</option>}
                {partitions.map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name} ({fmtNum(entry.rows)} rows)
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="cc-calibration">Calibration partition</label>
              <input
                id="cc-calibration"
                value={form.calibrationPartition}
                onChange={(event) => set("calibrationPartition", event.target.value)}
                placeholder="calibration (falls back to train)"
              />
            </div>
          </div>
        </fieldset>

        <fieldset>
          <legend>FHE parameters</legend>
          <div className="row">
            <div className="field" style={{ flex: "0 0 100px" }}>
              <label htmlFor="cc-bits">n_bits</label>
              <input
                id="cc-bits"
                type="number"
                min={2}
                max={8}
                value={form.nBits}
                onChange={(event) => set("nBits", Number(event.target.value))}
              />
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="cc-error-mode">Error mode</label>
              <select
                id="cc-error-mode"
                value={form.errorMode}
                onChange={(event) =>
                  set("errorMode", event.target.value as "p_error" | "global_p_error")
                }
              >
                <option value="p_error">p_error</option>
                <option value="global_p_error">global_p_error</option>
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 160px" }}>
              <label htmlFor="cc-error-rate">
                {form.errorMode === "p_error" ? "p_error" : "global_p_error"} (blank = sample)
              </label>
              <input
                id="cc-error-rate"
                value={form.errorRate}
                onChange={(event) => set("errorRate", event.target.value)}
                placeholder="e.g. 0.0001"
              />
            </div>
            <div className="field" style={{ flex: "0 1 180px" }}>
              <label htmlFor="cc-rounding">
                rounding_threshold_bits {roundingCapable ? "" : "(adapter only)"}
              </label>
              <input
                id="cc-rounding"
                disabled={!roundingCapable}
                value={form.roundingText}
                onChange={(event) => set("roundingText", event.target.value)}
                placeholder={roundingCapable ? "e.g. 6" : "not supported by this terminal"}
              />
            </div>
          </div>
          <div className="row">
            <div className="field" style={{ flex: "0 1 210px" }}>
              <label htmlFor="cc-format">ciphertext_format</label>
              <select
                id="cc-format"
                value={form.ciphertextFormat}
                onChange={(event) => set("ciphertextFormat", event.target.value)}
              >
                <option value="concrete">concrete</option>
                <option value="tfhe-rs">tfhe-rs</option>
              </select>
            </div>
            <div className="field" style={{ flex: "0 0 180px" }}>
              <label htmlFor="cc-verify-samples">n_verify_samples</label>
              <input
                id="cc-verify-samples"
                type="number"
                min={1}
                max={20}
                value={form.nVerify}
                onChange={(event) => set("nVerify", Number(event.target.value))}
              />
            </div>
            <div className="field" style={{ flex: "0 0 130px" }}>
              <label htmlFor="cc-seed">random_state</label>
              <input
                id="cc-seed"
                type="number"
                value={form.randomState}
                onChange={(event) => set("randomState", Number(event.target.value))}
              />
            </div>
          </div>
          <div className="row" style={{ alignItems: "center" }}>
            <label className="radio-row" style={{ margin: 0 }}>
              <input type="checkbox" checked disabled /> via_mlir (MLIR export; always true on
              concrete-ml 1.9)
            </label>
          </div>
          <div className="row">
            <label className="radio-row" style={{ margin: 0 }}>
              <input
                type="checkbox"
                checked={form.rustExport}
                onChange={(event) => set("rustExport", event.target.checked)}
              />
              rust_export (emit concrete-macro Rust crate next to server.zip)
            </label>
            <label className="radio-row" style={{ margin: 0 }}>
              <input
                type="checkbox"
                checked={form.verifyExecute}
                onChange={(event) => set("verifyExecute", event.target.checked)}
              />
              verify_execute (keygen + encrypted gate; expensive, nondeterministic across keygens)
            </label>
          </div>
          <div className="hint">
            ciphertext_format=tfhe-rs is refused by the API on concrete-python 2.10
            (X-Reason: unsupported-ciphertext-format); it stays selectable so the refusal is visible
            before any job starts. via_mlir is recorded only — concrete-ml already saves via MLIR;
            rust_export actually writes the Rust crate. verify_execute is the only option that
            produces an encrypted (fhe=&quot;execute&quot;) claim.
          </div>
        </fieldset>

        {clientError && <ErrorNote error={clientError} />}
        {mutation.isError && <ErrorNote error={mutation.error} />}

        <div className="row" style={{ alignItems: "center" }}>
          <button
            type="button"
            className="btn primary"
            disabled={mutation.isPending || !!liveJob}
            onClick={submit}
          >
            {mutation.isPending ? "Submitting…" : "Compile bundle"}
          </button>
          {completedPassed && job && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                onInspect(job.version);
                onClose();
              }}
            >
              Open inspector for {job.version}
            </button>
          )}
        </div>

        <div style={{ marginTop: 12 }}>
          <CompileJobCard jobId={job?.id ?? null} version={job?.version ?? null} query={jobQuery} />
        </div>
      </aside>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* P3.1 Train Baseline drawer                                          */
/* ------------------------------------------------------------------ */

function BaselineDrawer({
  task,
  partitions,
  estimators,
  clientSteps,
  onClose,
  onInspect,
}: {
  task: string;
  partitions: PartitionInfo[];
  estimators: CatalogEstimator[];
  clientSteps: string[];
  onClose: () => void;
  onInspect: (version: string) => void;
}) {
  const queryClient = useQueryClient();
  const [estimator, setEstimator] = useState(estimators[0]?.name ?? "LogisticRegression");
  const [clientStep, setClientStep] = useState(clientSteps[0] ?? "StandardScaler");
  const [partition, setPartition] = useState(
    partitions.some((entry) => entry.name === "train")
      ? "train"
      : (partitions[0]?.name ?? "train"),
  );
  const [calibration, setCalibration] = useState("calibration");
  const [nBits, setNBits] = useState(4);
  const [errorMode, setErrorMode] = useState<"p_error" | "global_p_error">("p_error");
  const [errorRate, setErrorRate] = useState("");
  const [roundingText, setRoundingText] = useState("");
  const [version, setVersion] = useState("");
  const [randomState, setRandomState] = useState(0);
  const [nVerify, setNVerify] = useState(3);
  const [verifyExecute, setVerifyExecute] = useState(false);
  const [clientError, setClientError] = useState<string | null>(null);
  const [job, setJob] = useState<{ id: string; version: string } | null>(null);
  const handledJob = useRef<string | null>(null);

  const selectedEstimator = estimators.find((entry) => entry.name === estimator) ?? null;
  const roundingCapable = selectedEstimator?.rounding_capable ?? false;

  const mutation = useMutation({
    mutationFn: (body: BaselineRequest) => trainBaseline(task, body),
    onSuccess: (submission) => setJob({ id: submission.job_id, version: submission.version }),
  });
  const jobQuery = useCompileJob(task, job?.id ?? null);

  useEffect(() => {
    if (
      job &&
      jobQuery.data &&
      TERMINAL.has(jobQuery.data.status) &&
      handledJob.current !== job.id
    ) {
      handledJob.current = job.id;
      void queryClient.invalidateQueries({ queryKey: ["bundles", task] });
      void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
    }
  }, [job, jobQuery.data, queryClient, task]);

  const submit = () => {
    setClientError(null);
    if (!Number.isInteger(nBits) || nBits < 2 || nBits > 8) {
      return setClientError("n_bits must be an integer in [2, 8].");
    }
    const rate = optionalNumber(errorRate);
    if (errorRate.trim() && rate === null) {
      return setClientError("Error rate must be a number or blank.");
    }
    if (roundingText.trim() && roundingCapable && parseRounding(roundingText) === null) {
      return setClientError(
        "rounding_threshold_bits must be integers in [2, 16] (e.g. 6 or 4,6), or blank.",
      );
    }
    const body: BaselineRequest = {
      estimator,
      client_steps: [clientStep],
      partition,
      calibration_partition: calibration.trim() || "calibration",
      n_bits: nBits,
      error_mode: errorMode,
      p_error: errorMode === "p_error" ? rate : null,
      global_p_error: errorMode === "global_p_error" ? rate : null,
      rounding_threshold_bits: roundingCapable ? parseRounding(roundingText) : null,
      random_state: randomState,
      n_verify_samples: nVerify,
      verify_execute: verifyExecute,
      version: version.trim() || null,
      label: "baseline",
    };
    mutation.mutate(body);
  };

  const liveJob = jobQuery.data && !TERMINAL.has(jobQuery.data.status);
  const completedPassed =
    jobQuery.data?.status === "completed" && asRecord(jobQuery.data.result).passed === true;

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      <aside
        className="drawer"
        role="dialog"
        aria-modal="true"
        aria-label="Train baseline"
        onClick={(event) => event.stopPropagation()}
      >
        <div className="drawer-head">
          <div>
            <h2>Train Baseline</h2>
            <div className="muted">
              One fixed SplitFHEPipeline candidate (no search), compiled and registered as a
              candidate bundle with a simulated score.
            </div>
          </div>
          <button type="button" className="btn small" onClick={onClose}>
            Close
          </button>
        </div>

        <fieldset>
          <legend>Pipeline</legend>
          <div className="row">
            <div className="field" style={{ flex: "1 1 220px" }}>
              <label htmlFor="bl-estimator">Estimator</label>
              <select
                id="bl-estimator"
                value={estimator}
                onChange={(event) => setEstimator(event.target.value)}
              >
                {estimators.length === 0 && <option value={estimator}>{estimator}</option>}
                {estimators.map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 180px" }}>
              <label htmlFor="bl-client">Client preprocessor</label>
              <select
                id="bl-client"
                value={clientStep}
                onChange={(event) => setClientStep(event.target.value)}
              >
                {clientSteps.map((step) => (
                  <option key={step} value={step}>
                    {step}
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="bl-partition">Training partition</label>
              <select
                id="bl-partition"
                value={partition}
                onChange={(event) => setPartition(event.target.value)}
              >
                {partitions.length === 0 && <option value={partition}>{partition}</option>}
                {partitions.map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name} ({fmtNum(entry.rows)} rows)
                  </option>
                ))}
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="bl-calibration">Calibration partition</label>
              <input
                id="bl-calibration"
                value={calibration}
                onChange={(event) => setCalibration(event.target.value)}
                placeholder="calibration (falls back to train)"
              />
            </div>
          </div>
          <div className="row">
            <div className="field" style={{ flex: "0 0 110px" }}>
              <label htmlFor="bl-bits">n_bits</label>
              <input
                id="bl-bits"
                type="number"
                min={2}
                max={8}
                value={nBits}
                onChange={(event) => setNBits(Number(event.target.value))}
              />
            </div>
            <div className="field" style={{ flex: "0 1 160px" }}>
              <label htmlFor="bl-error-mode">Error mode</label>
              <select
                id="bl-error-mode"
                value={errorMode}
                onChange={(event) => setErrorMode(event.target.value as "p_error" | "global_p_error")}
              >
                <option value="p_error">p_error</option>
                <option value="global_p_error">global_p_error</option>
              </select>
            </div>
            <div className="field" style={{ flex: "0 1 160px" }}>
              <label htmlFor="bl-error-rate">Error rate (blank = sampled)</label>
              <input
                id="bl-error-rate"
                value={errorRate}
                onChange={(event) => setErrorRate(event.target.value)}
                placeholder="e.g. 0.0001"
              />
            </div>
            <div className="field" style={{ flex: "0 1 170px" }}>
              <label htmlFor="bl-rounding">
                rounding_threshold_bits {roundingCapable ? "" : "(adapter only)"}
              </label>
              <input
                id="bl-rounding"
                disabled={!roundingCapable}
                value={roundingText}
                onChange={(event) => setRoundingText(event.target.value)}
                placeholder={roundingCapable ? "e.g. 6" : "not supported by this terminal"}
              />
            </div>
          </div>
          <div className="row">
            <div className="field" style={{ flex: "1 1 220px" }}>
              <label htmlFor="bl-version">Version (blank = auto baseline-…)</label>
              <input
                id="bl-version"
                value={version}
                onChange={(event) => setVersion(event.target.value)}
                placeholder="auto: baseline-<estimator>-b<n_bits>-<stamp>"
              />
            </div>
            <div className="field" style={{ flex: "0 0 130px" }}>
              <label htmlFor="bl-seed">random_state</label>
              <input
                id="bl-seed"
                type="number"
                value={randomState}
                onChange={(event) => setRandomState(Number(event.target.value))}
              />
            </div>
            <div className="field" style={{ flex: "0 0 170px" }}>
              <label htmlFor="bl-samples">n_verify_samples</label>
              <input
                id="bl-samples"
                type="number"
                min={1}
                max={20}
                value={nVerify}
                onChange={(event) => setNVerify(Number(event.target.value))}
              />
            </div>
            <label className="radio-row" style={{ margin: 0, alignSelf: "end" }}>
              <input
                type="checkbox"
                checked={verifyExecute}
                onChange={(event) => setVerifyExecute(event.target.checked)}
              />
              verify_execute (keygen + encrypted gate)
            </label>
          </div>
        </fieldset>

        {clientError && <ErrorNote error={clientError} />}
        {mutation.isError && <ErrorNote error={mutation.error} />}

        <div className="row" style={{ alignItems: "center" }}>
          <button
            type="button"
            className="btn primary"
            disabled={mutation.isPending || !!liveJob}
            onClick={submit}
          >
            {mutation.isPending ? "Submitting…" : "Train & compile baseline"}
          </button>
          {completedPassed && job && (
            <button
              type="button"
              className="btn"
              onClick={() => {
                onInspect(job.version);
                onClose();
              }}
            >
              Open inspector for {job.version}
            </button>
          )}
        </div>
        <div style={{ marginTop: 12 }}>
          <CompileJobCard jobId={job?.id ?? null} version={job?.version ?? null} query={jobQuery} />
        </div>
      </aside>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* P3.3 Bundle inspector                                               */
/* ------------------------------------------------------------------ */

function SplitDiagram({
  spec,
  estimator,
  nBits,
}: {
  spec: Record<string, unknown>;
  estimator: string;
  nBits: unknown;
}) {
  const steps = Array.isArray(spec.client_steps)
    ? spec.client_steps.map((step) => String(step))
    : ["StandardScaler"];
  return (
    <div>
      <div className="split-diagram">
        <div className="split-box client">
          <strong>Client Side (Plaintext)</strong>
          <div className="muted" style={{ fontSize: 12 }}>
            Fitted scikit-learn preprocessor — runs before encryption.
          </div>
          <div className="split-steps">
            {steps.map((step, index) => (
              <span key={`${step}-${index}`}>
                <span className="split-step">{step}</span>
                {index < steps.length - 1 && <span className="muted"> → </span>}
              </span>
            ))}
          </div>
        </div>
        <div className="split-arrow">
          <span>features</span>
          <strong>Encrypt ▸</strong>
          <span>ciphertext only</span>
        </div>
        <div className="split-box server">
          <strong>Server Side (FHE Circuit)</strong>
          <div className="muted" style={{ fontSize: 12 }}>
            Quantized estimator compiled to machine code for the target host.
          </div>
          <div className="split-steps">
            <span className="split-step">Quantized {estimator}</span>
            <span className="split-step">n_bits={formatNBits(nBits)}</span>
            <span className="split-step">server.zip</span>
          </div>
        </div>
      </div>
      <div className="hint">
        Only ciphertexts cross the boundary: plaintext features and the private key remain on the
        client. A compiled server.zip is architecture-specific machine code.
      </div>
    </div>
  );
}

function BundleInspector({
  task,
  version,
  row,
  host,
  onCompile,
}: {
  task: string;
  version: string;
  row: BundleVersionEntry;
  host: Record<string, unknown>;
  onCompile: (version: string) => void;
}) {
  const queryClient = useQueryClient();
  const [downloadError, setDownloadError] = useState<string | null>(null);
  const manifestQ = useQuery({
    queryKey: ["bundle-manifest", task, version],
    queryFn: () => bundleManifest(task, version),
    retry: false,
  });
  const runConfigQ = useQuery({
    queryKey: ["bundle-run-config", task, version],
    queryFn: () => bundleRunConfig(task, version),
    retry: false,
  });
  const reportQ = useQuery({
    queryKey: ["bundle-report", task, version],
    queryFn: () => bundleReportMarkdown(task, version),
    retry: false,
  });
  const verify = useMutation({
    mutationFn: () => verifyBundle(task, version),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["bundles", task] });
    },
  });

  const manifest = manifestQ.data;
  const configuration = asRecord(manifest?.configuration);
  const fhe = asRecord(configuration.fhe);
  const api = asRecord(manifest?.api);
  const spec = asRecord(api.spec);
  const manifestArtifacts = Array.isArray(manifest?.artifacts)
    ? (manifest?.artifacts as Array<Record<string, unknown>>)
    : (row.artifacts ?? []);
  const runConfig: RunConfig | undefined = runConfigQ.data;
  const estimator = String(row.estimator ?? configuration.estimator ?? "—");
  const simulatedScore = asRecord(row.metrics).accuracy_simulated;
  const clearScore = asRecord(row.metrics).accuracy_clear;
  const target = asRecord(fhe.target ?? row.target);

  const triggerDownload = async (artifact: BundleArtifact, filename: string) => {
    setDownloadError(null);
    try {
      const response = await downloadBundleArtifact(task, version, artifact);
      downloadBlob(filename, response.blob);
    } catch (error) {
      setDownloadError(error instanceof Error ? error.message : String(error));
    }
  };

  const verifiedOk = verify.data?.verified === true;

  return (
    <Card
      title={`Bundle inspector — ${version}`}
      sub={`Independent client/server artifacts, checksums and lineage for ${task}/${version}.`}
      actions={
        <div className="row" style={{ gap: 6 }}>
          <button
            type="button"
            className="btn small"
            disabled={verify.isPending}
            onClick={() => verify.mutate()}
          >
            {verify.isPending ? "Verifying…" : "Verify Integrity"}
          </button>
          <button type="button" className="btn small" onClick={() => onCompile(version)}>
            Calibrate &amp; Compile
          </button>
          <button
            type="button"
            className="btn small"
            onClick={() => void triggerDownload("all", `${task}-${version}.zip`)}
          >
            Download all
          </button>
        </div>
      }
    >
      {manifestQ.isLoading && <Loading label="Loading manifest…" />}
      {manifestQ.isError && <ErrorNote error={manifestQ.error} />}
      {runConfigQ.isError && <ErrorNote error={runConfigQ.error} />}
      {downloadError && <ErrorNote error={downloadError} />}
      {verify.isError && <ErrorNote error={verify.error} />}
      {verify.data && (
        <div
          className={verifiedOk ? "ok-text" : "error-note"}
          style={{ marginBottom: 10 }}
          role="status"
        >
          {verifiedOk ? (
            <>
              Integrity verified — manifest digest{" "}
              <span className="hash-cell">{String(verify.data.manifest_digest ?? "—")}</span>
            </>
          ) : (
            <>
              Verification failed: {String(verify.data.error ?? "unknown error")}
              {verify.data.note ? ` — ${String(verify.data.note)}` : ""}
            </>
          )}
        </div>
      )}

      <div className="grid cols-3" style={{ marginBottom: 12 }}>
        <Stat
          label="Compilation status"
          value={
            row.integrity_error ? (
              <Badge tone="err">failed</Badge>
            ) : (
              <Badge tone="ok">compiled</Badge>
            )
          }
          sub={row.integrity_error ? String(row.integrity_error) : "registered bundle directory"}
        />
        <Stat
          label="Target architecture"
          value={<Badge tone="info">{targetText(target)}</Badge>}
          sub={`this host: ${targetText(host)}`}
        />
        <Stat
          label="Simulated score (metrics_mode)"
          value={fmtNum(simulatedScore)}
          sub={`clear ${fmtNum(clearScore)} · mode ${String(asRecord(row.metrics).metrics_mode ?? "—")}`}
        />
      </div>

      <h3 style={{ fontSize: 14 }}>Split pipeline</h3>
      <SplitDiagram spec={spec} estimator={estimator} nBits={fhe.n_bits ?? spec.n_bits} />

      <h3 style={{ fontSize: 14, marginTop: 14 }}>Split artifact manifest</h3>
      <Table<Record<string, unknown>>
        columns={["Artifact", "Role", "Size", "SHA-256", "Download"]}
        rows={manifestArtifacts}
        keyOf={(record, index) => `${String(record.path ?? "artifact")}-${index}`}
        render={(record) => {
          const name = String(record.path ?? "");
          return [
            <td key="path" className="mono-cell">
              {name}
            </td>,
            <td key="role">{String(record.role ?? "—")}</td>,
            <td key="bytes">{fmtBytes(record.bytes)}</td>,
            <td key="sha" className="hash-cell">
              {String(record.sha256 ?? "—")}
            </td>,
            <td key="dl">
              {DIRECT_ARTIFACTS.has(name) ? (
                <button
                  type="button"
                  className="btn small"
                  onClick={() => void triggerDownload(name as BundleArtifact, name)}
                >
                  Download
                </button>
              ) : (
                <span className="muted" style={{ fontSize: 11 }}>
                  in full bundle
                </span>
              )}
            </td>,
          ];
        }}
      />
      {manifestArtifacts.length === 0 && (
        <div className="muted">No artifact records in the manifest response.</div>
      )}
      <div className="hint">
        Digests come from the schema-v2 manifest. <strong>Verify Integrity</strong> re-hashes each
        artifact and is fail-closed. The client package download deliberately excludes server.zip.
      </div>

      <h3 style={{ fontSize: 14, marginTop: 14 }}>Lineage &amp; report downloads</h3>
      {runConfigQ.isLoading ? (
        <Loading label="Loading run-config…" />
      ) : runConfig ? (
        <KeyValues
          rows={[
            [
              "Estimator",
              <span key="e" className="mono-cell">
                {String(runConfig.estimator ?? estimator)}
              </span>,
            ],
            ["Created", String(runConfig.created_at ?? "—")],
            [
              "Schema / digest",
              `${String(runConfig.schema_version ?? "—")} · ${String(runConfig.manifest_digest ?? "—").slice(0, 16)}…`,
            ],
            [
              "Dataset fingerprint",
              <span key="fp" className="hash-cell">
                {String(runConfig.dataset_fingerprint ?? "—")}
              </span>,
            ],
            [
              "Calibration",
              `${String(asRecord(runConfig.calibration).n_rows ?? "—")} rows · ${String(asRecord(runConfig.calibration).partition ?? "—")} · ${String(asRecord(runConfig.calibration).fingerprint ?? "—").slice(0, 16)}…`,
            ],
            [
              "Metrics",
              `mode ${String(asRecord(runConfig.metrics).metrics_mode ?? "—")} · clear ${fmtNum(asRecord(runConfig.metrics).accuracy_clear)} · simulated ${fmtNum(asRecord(runConfig.metrics).accuracy_simulated)} · agreement ${fmtNum(asRecord(runConfig.metrics).label_agreement)}`,
            ],
            [
              "FHE",
              `n_bits ${String(asRecord(runConfig.fhe).n_bits ?? "—")} · format ${String(asRecord(runConfig.fhe).ciphertext_format ?? "—")} · max bit-width ${fmtNum(asRecord(runConfig.fhe).max_integer_bit_width)} · PBS ${fmtNum(asRecord(runConfig.fhe).programmable_bootstrap_count)} · compile ${fmtNum(asRecord(runConfig.fhe).compilation_seconds, 2)} s`,
            ],
            ["Known gaps", (runConfig.known_gaps ?? []).join(" · ") || "none recorded"],
          ]}
        />
      ) : null}
      {runConfigQ.isError && <ErrorNote error={runConfigQ.error} />}

      <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
        <button
          type="button"
          className="btn small"
          onClick={() => void triggerDownload("client", `${task}-${version}-client.zip`)}
        >
          Download client package
        </button>
        <button
          type="button"
          className="btn small"
          disabled={!runConfig}
          onClick={() => {
            if (!runConfig) return;
            downloadBlob(
              `${task}-${version}-run-config.json`,
              new Blob([JSON.stringify(runConfig, null, 2)], { type: "application/json" }),
            );
          }}
        >
          run-config.json
        </button>
        <button
          type="button"
          className="btn small"
          disabled={!reportQ.data}
          onClick={() => {
            if (!reportQ.data) return;
            downloadBlob(
              `${task}-${version}-report.md`,
              new Blob([reportQ.data], { type: "text/markdown" }),
            );
          }}
        >
          report.md
        </button>
      </div>
      {reportQ.isError && <ErrorNote error={reportQ.error} />}
      {reportQ.data && (
        <details className="inspector" style={{ marginTop: 10 }}>
          <summary>Preview report.md (FHE configuration, metrics mode, limitations)</summary>
          <pre className="report-preview">{reportQ.data}</pre>
        </details>
      )}
    </Card>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                               */
/* ------------------------------------------------------------------ */

interface JobRow {
  key: string;
  version: string;
  job: JobRecord;
}

function compileJobStatus(job: JobRecord): "compiling" | "compiled" | "failed" {
  if (job.status === "queued" || job.status === "running") return "compiling";
  if (job.status !== "completed") return "failed";
  const result = asRecord(job.result);
  return result.passed === true ? "compiled" : "failed";
}

export default function Bundles() {
  const { task } = useTask();
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState<string | null>(null);
  const [compileOpen, setCompileOpen] = useState(0);
  const [compileInitial, setCompileInitial] = useState<CompileInitial | null>(null);
  const [baselineOpen, setBaselineOpen] = useState(false);

  const bundlesQ = useQuery({
    queryKey: ["bundles", task],
    queryFn: () => listBundles(task),
    enabled: !!task,
    retry: false,
  });
  const jobsQ = useQuery({
    queryKey: ["jobs", task],
    queryFn: () => listJobs(task),
    enabled: !!task,
    retry: false,
    refetchInterval: (query) => {
      const jobs = (query.state.data as { jobs?: JobRecord[] } | undefined)?.jobs ?? [];
      const active = jobs.some(
        (job) =>
          job.kind === "fhe_compile" &&
          (job.status === "queued" || job.status === "running"),
      );
      return active ? 2000 : false;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const catalogQ = useQuery({
    queryKey: ["experiment-catalog"],
    queryFn: () => catalog(),
    retry: false,
  });

  const partitions = describeQ.data?.partitions ?? [];
  const estimators = catalogQ.data?.estimators ?? [];
  const clientSteps = catalogQ.data?.client_steps ?? [
    "StandardScaler",
    "MinMaxScaler",
    "passthrough",
  ];

  const bundles = bundlesQ.data?.versions ?? [];
  const host = bundlesQ.data?.host ?? {};
  const aliases = bundlesQ.data?.aliases ?? {};
  const namedAliases = bundlesQ.data?.named_aliases ?? {};

  const registeredVersions = new Set(bundles.map((entry) => entry.version));
  const jobRows: JobRow[] = (() => {
    const byVersion = new Map<string, JobRecord>();
    for (const job of jobsQ.data?.jobs ?? []) {
      if (job.kind !== "fhe_compile") continue;
      const version = typeof job.version === "string" ? job.version : null;
      if (!version || registeredVersions.has(version)) continue;
      const previous = byVersion.get(version);
      if (!previous || String(job.created_at) > String(previous.created_at)) {
        byVersion.set(version, job);
      }
    }
    return [...byVersion.entries()].map(([version, job]) => ({
      key: `job-${version}`,
      version,
      job,
    }));
  })();

  const effectiveSelected = selected && registeredVersions.has(selected) ? selected : null;
  const selectedRow =
    effectiveSelected && bundles.find((entry) => entry.version === effectiveSelected);

  const openCompileFromManifest = async (source: string) => {
    try {
      const manifest = await queryClient.fetchQuery({
        queryKey: ["bundle-manifest", task, source],
        queryFn: () => bundleManifest(task, source),
      });
      const api = asRecord(manifest.api);
      const spec = asRecord(api.spec);
      const fhe = asRecord(asRecord(manifest.configuration).fhe);
      const dataset = asRecord(api.dataset);
      const calibration = asRecord(api.calibration);
      const nBitsRaw = Array.isArray(spec.n_bits) ? spec.n_bits[1] : spec.n_bits;
      const errorMode = spec.error_mode === "global_p_error" ? "global_p_error" : "p_error";
      setCompileInitial({
        version: `${source}-recompile`,
        estimator: String(spec.estimator ?? "LogisticRegression"),
        clientStep:
          Array.isArray(spec.client_steps) && spec.client_steps.length
            ? String(spec.client_steps[0])
            : "StandardScaler",
        partition: String(dataset.partition ?? "train"),
        calibrationPartition: String(calibration.partition ?? "calibration"),
        nBits: numericNBits(nBitsRaw ?? fhe.n_bits) ?? 4,
        errorMode,
        errorRate: spec.error_rate != null ? String(spec.error_rate) : "",
        roundingText:
          Array.isArray(spec.rounding_bits) && spec.rounding_bits[0] != null
            ? String(spec.rounding_bits[0])
            : typeof spec.rounding_bits === "number"
              ? String(spec.rounding_bits)
              : "",
        nVerify: 3,
        ciphertextFormat: String(fhe.ciphertext_format ?? "concrete"),
        rustExport: false,
        verifyExecute: false,
        randomState: Number(spec.random_state ?? 0),
        modelParams: asRecord(spec.model_params),
      });
    } catch {
      // Fall back to a blank form if the manifest cannot be fetched (it will error in the drawer).
      setCompileInitial({
        version: `${source}-recompile`,
        estimator: "LogisticRegression",
        clientStep: "StandardScaler",
        partition: "train",
        calibrationPartition: "calibration",
        nBits: 4,
        errorMode: "p_error",
        errorRate: "",
        roundingText: "",
        nVerify: 3,
        ciphertextFormat: "concrete",
        rustExport: false,
        verifyExecute: false,
        randomState: 0,
        modelParams: {},
      });
    }
    setCompileOpen((value) => value + 1);
  };

  const openBlankCompile = () => {
    setCompileInitial({
      version: `compile-${Date.now().toString(36)}`,
      estimator: estimators[0]?.name ?? "LogisticRegression",
      clientStep: clientSteps[0] ?? "StandardScaler",
      partition: "train",
      calibrationPartition: "calibration",
      nBits: 4,
      errorMode: "p_error",
      errorRate: "",
      roundingText: "",
      nVerify: 3,
      ciphertextFormat: "concrete",
      rustExport: false,
      verifyExecute: false,
      randomState: 0,
      modelParams: {},
    });
    setCompileOpen((value) => value + 1);
  };

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Model Bundles</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to inspect or compile bundles."
        />
      </div>
    );
  }

  const compiledCount = bundles.filter((entry) => !entry.integrity_error).length;
  const compilingCount = jobRows.filter(
    (entry) => compileJobStatus(entry.job) === "compiling",
  ).length;
  const failedCount =
    bundles.filter((entry) => entry.integrity_error).length +
    jobRows.filter((entry) => compileJobStatus(entry.job) === "failed").length;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Model Bundles</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Split FHE bundles registered for this task: client-side preprocessor, server-side
          compiled circuit, and a schema-v2 manifest with a SHA-256 per artifact. Predictive
          numbers are simulated (<span className="mono-cell">metrics_mode=simulate</span>).
        </p>
      </div>

      <div className="grid cols-4">
        <Stat
          label="Compiled bundles"
          value={fmtNum(compiledCount)}
          sub={`${bundles.length} registered version(s)`}
        />
        <Stat
          label="Compiling"
          value={fmtNum(compilingCount)}
          sub="live fhe_compile jobs"
          tone={compilingCount ? "warn" : undefined}
        />
        <Stat
          label="Failed"
          value={fmtNum(failedCount)}
          sub="integrity or compile failures"
          tone={failedCount ? "err" : undefined}
        />
        <Stat label="Host target" value={targetText(host)} sub="promotion compatibility reference" />
      </div>

      <Card
        title="Bundles"
        sub="Registered versions merged with live/failed compile jobs. Alias badges come from the architecture-aware registry."
        actions={
          <div className="row" style={{ gap: 6 }}>
            <button
              type="button"
              className="btn primary small"
              onClick={() => setBaselineOpen(true)}
            >
              Train Baseline
            </button>
            <button type="button" className="btn small" onClick={openBlankCompile}>
              New compile
            </button>
          </div>
        }
      >
        {bundlesQ.isLoading && <Loading label="Loading bundles…" />}
        {bundlesQ.isError && <ErrorNote error={bundlesQ.error} />}
        {jobsQ.isError && <ErrorNote error={jobsQ.error} />}

        <Table<string>
          columns={[
            "Model Version",
            "Registry Alias",
            "Compilation Status",
            "Target Architecture",
            "Max Bit-Width",
            "Simulated Score",
            "Actions",
          ]}
          rows={[...bundles.map((entry) => entry.version), ...jobRows.map((entry) => entry.key)]}
          keyOf={(key) => key}
          render={(key) => {
            const jobRow = jobRows.find((entry) => entry.key === key);
            if (jobRow) {
              const status = compileJobStatus(jobRow.job);
              const result = asRecord(jobRow.job.result);
              const message =
                jobRow.job.error ??
                (status === "failed"
                  ? String(result.message ?? "compilation job did not produce a bundle")
                  : "waiting for the compilation job");
              return [
                <td key="version">
                  <span className="mono-cell">{jobRow.version}</span>
                  <div className="muted" style={{ fontSize: 11 }}>
                    from job {jobRow.job.job_id.slice(0, 8)}
                  </div>
                </td>,
                <td key="alias">—</td>,
                <td key="status">
                  <Badge
                    tone={status === "compiling" ? "info" : status === "failed" ? "err" : "ok"}
                  >
                    {status}
                  </Badge>
                </td>,
                <td key="target">{targetText(asRecord(result.target))}</td>,
                <td key="bits">
                  {fmtNum(
                    asRecord(result.metrics).max_integer_bit_width ??
                      asRecord(asRecord(result.stage).circuit).max_integer_bit_width,
                  )}
                </td>,
                <td key="score">{fmtNum(asRecord(result.metrics).accuracy_simulated)}</td>,
                <td key="actions">
                  <Link to="/jobs" className="btn small">
                    {status === "compiling" ? "Track job" : "Job details"}
                  </Link>
                  {status === "failed" && (
                    <div className="muted" style={{ fontSize: 11, marginTop: 4, maxWidth: 320 }}>
                      {message}
                    </div>
                  )}
                </td>,
              ];
            }
            const row = bundles.find((entry) => entry.version === key) as BundleVersionEntry;
            const aliasesFor = [
              ...Object.entries(aliases)
                .filter(([, version]) => version === row.version)
                .map(([alias]) => alias),
              ...Object.entries(namedAliases)
                .filter(([, entry]) => entry.model_version === row.version)
                .map(([alias]) => alias),
            ];
            const uniqueAliases = [...new Set(aliasesFor)];
            const status = row.integrity_error ? "failed" : "compiled";
            const rowTarget = targetText(row.target ?? row.fhe?.target);
            const mismatch = rowTarget !== "—" && rowTarget !== targetText(host);
            return [
              <td key="version">
                <span className="mono-cell">{row.version}</span>
                <div style={{ marginTop: 3 }}>
                  {row.state && (
                    <Badge tone={row.state === "candidate" ? "muted" : "info"}>{row.state}</Badge>
                  )}
                  {row.estimator && (
                    <span className="muted" style={{ fontSize: 11, marginLeft: 6 }}>
                      {String(row.estimator)}
                    </span>
                  )}
                </div>
              </td>,
              <td key="alias">
                {uniqueAliases.length ? (
                  uniqueAliases.map((alias) => (
                    <Badge key={alias} tone={aliasTone(alias)}>
                      {alias}
                    </Badge>
                  ))
                ) : (
                  <span className="muted">—</span>
                )}
              </td>,
              <td key="status">
                <Badge tone={status === "failed" ? "err" : "ok"}>{status}</Badge>
                {row.integrity_error && (
                  <div className="error-note" style={{ marginTop: 4, padding: "4px 6px" }}>
                    {String(row.integrity_error)}
                  </div>
                )}
              </td>,
              <td key="target">
                <Badge tone={mismatch ? "warn" : "info"}>{rowTarget}</Badge>
                {mismatch && (
                  <div className="muted" style={{ fontSize: 11 }}>
                    differs from host {targetText(host)}
                  </div>
                )}
              </td>,
              <td key="bits">{fmtNum(row.fhe?.max_integer_bit_width)}</td>,
              <td key="score">
                {fmtNum(row.metrics?.accuracy_simulated)}
                <div className="muted" style={{ fontSize: 11 }}>
                  {String(row.metrics?.metrics_mode ?? "—")}
                </div>
              </td>,
              <td key="actions">
                <div className="row" style={{ gap: 6, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => setSelected(row.version)}
                  >
                    Inspect
                  </button>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => void openCompileFromManifest(row.version)}
                  >
                    Calibrate &amp; Compile
                  </button>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() =>
                      void downloadBundleArtifact(task, row.version, "client").then(
                        (response) => downloadBlob(`${task}-${row.version}-client.zip`, response.blob),
                        () => undefined,
                      )
                    }
                  >
                    Client zip
                  </button>
                </div>
              </td>,
            ];
          }}
        />
        {bundles.length === 0 && jobRows.length === 0 && !bundlesQ.isLoading && (
          <EmptyState
            title="No bundles yet"
            hint="Train a baseline or run a calibration → compile job from an experiment candidate."
          />
        )}
        <div className="hint">
          A compiled row exists only after calibration, compilation and the simulated verification
          gate passed. Failed or in-flight compile jobs appear as job rows until a bundle is
          registered. Target architecture mismatch is a warning here; promotion enforces it (P5).
        </div>
      </Card>

      {effectiveSelected && selectedRow && (
        <BundleInspector
          key={effectiveSelected}
          task={task}
          version={effectiveSelected}
          row={selectedRow}
          host={host}
          onCompile={(version) => void openCompileFromManifest(version)}
        />
      )}

      {compileInitial && compileOpen > 0 && (
        <CompileDrawer
          key={`compile-${compileOpen}`}
          task={task}
          initial={compileInitial}
          partitions={partitions}
          estimators={estimators}
          clientSteps={clientSteps}
          onClose={() => setCompileOpen(0)}
          onInspect={(version) => setSelected(version)}
        />
      )}

      {baselineOpen && (
        <BaselineDrawer
          task={task}
          partitions={partitions}
          estimators={estimators}
          clientSteps={clientSteps}
          onClose={() => setBaselineOpen(false)}
          onInspect={(version) => setSelected(version)}
        />
      )}
    </div>
  );
}

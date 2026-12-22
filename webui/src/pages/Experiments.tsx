/**
 * P2 — FHE-aware Experiments.
 *
 * P2.1: non-blocking pre-flight advisories above the form.
 * P2.2: estimator catalogue, strategy toggle (EOA / SurrogateRandomCV / Optimize single
 *       pipeline), FHE parameter card and deployment budgets; CV evaluation is locked to
 *       `fhe="simulate"`.
 * P2.3: Pareto scatter (simulated CV score vs max circuit bit-width or latency proxy),
 *       top-pipelines table and Tune / Promote to Bundle actions.
 *
 * Every score displayed is a simulated-circuit number (`fhe="simulate"`) unless the label
 * says plaintext; an encrypted execution claim is only made by the Quality Gates page.
 */

import { useMemo, useRef, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import { Link } from "react-router-dom";
import {
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Scatter,
  ScatterChart,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  catalog,
  compileVersion,
  describeTask,
  getJob,
  leaderboard,
  preflight,
  runExperiment,
} from "../api";
import type {
  CatalogEstimator,
  CompileRequest,
  ExperimentCandidate,
  ExperimentRequest,
  FHESearchSpace,
  LeaderboardResponse,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  StatusBadge,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);

const STRATEGIES: Array<{ value: "surrogate" | "eoa" | "single"; label: string; hint: string }> = [
  {
    value: "surrogate",
    label: "SurrogateRandomCV",
    hint: "FHESurrogateSearch over the FHE parameter space, CV-scored with fhe='simulate'.",
  },
  {
    value: "eoa",
    label: "EOA (Evolutionary)",
    hint: "FHEAML screens pipeline structures in plaintext, then the winner is compiled and re-scored with fhe='simulate'.",
  },
  {
    value: "single",
    label: "Optimize Single Pipeline",
    hint: "One fixed candidate at n_bits_max (no search), CV-scored and refitted.",
  },
];

function optionalNumber(text: string): number | null {
  if (!text.trim()) return null;
  const value = Number(text);
  return Number.isFinite(value) ? value : null;
}

function optionalInt(text: string): number | null {
  const value = optionalNumber(text);
  return value === null ? null : Math.trunc(value);
}

/**
 * A candidate's `n_bits` is an integer for linear/MLP terminals and a dict
 * (`{op_inputs, op_leaves}`) for tree terminals, straight from concrete-ml. The compile
 * request takes integer bounds, so a dict collapses to its widest value.
 */
function candidateNBits(candidate: ExperimentCandidate): number | null {
  const raw = candidate.n_bits as unknown;
  if (typeof raw === "number" && Number.isFinite(raw)) return raw;
  if (raw && typeof raw === "object" && !Array.isArray(raw)) {
    const values = Object.values(raw as Record<string, unknown>).filter(
      (value): value is number => typeof value === "number" && Number.isFinite(value),
    );
    return values.length ? Math.max(...values) : null;
  }
  return null;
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

/* ------------------------------------------------------------------ */
/* P2.1 Pre-flight advisories                                          */
/* ------------------------------------------------------------------ */

function PreflightBanner({
  task,
  partition,
  target,
}: {
  task: string;
  partition: string;
  target: string | null;
}) {
  const query = useQuery({
    queryKey: ["preflight", task, partition, target],
    queryFn: () => preflight(task, { partition }),
    enabled: !!task && !!partition,
    retry: false,
  });
  const report = query.data;
  const messages = report
    ? [...(report.messages ?? []), ...(report.fhe ?? [])].filter(Boolean)
    : [];
  return (
    <Card
      title="FHE pre-flight advisories"
      sub="Non-blocking checks from GET /api/datasets/{task}/preflight — the submission form is never disabled by these."
      actions={
        report ? (
          <Badge tone={report.blocking ? "err" : "info"}>
            {report.blocking ? "blocking" : "advisory · blocking: false"}
          </Badge>
        ) : null
      }
    >
      {query.isLoading && <Loading label="Running pre-flight checks…" />}
      {query.isError && <ErrorNote error={query.error} />}
      {report && messages.length === 0 && (
        <div className="ok-text">No pre-flight advisories for partition “{report.partition}”.</div>
      )}
      {report && messages.length > 0 && (
        <Table
          columns={["Severity", "Code", "Advisory"]}
          rows={messages}
          keyOf={(message, index) => `${message.code}-${index}`}
          render={(message) => [
            <td key="s">
              <Badge
                tone={
                  message.severity === "error"
                    ? "err"
                    : message.severity === "warning" || message.severity === "warn"
                      ? "warn"
                      : "info"
                }
              >
                {message.severity}
              </Badge>
            </td>,
            <td key="c" className="mono-cell">
              {message.code}
            </td>,
            <td key="m">
              {message.message}
              {message.columns && message.columns.length > 0 && (
                <span className="muted"> ({message.columns.join(", ")})</span>
              )}
            </td>,
          ]}
        />
      )}
      <div className="hint">
        FHE advisories flag high-cardinality categoricals (one-hot width widens the circuit
        accumulator), unclipped outliers (quantisation resolution), and a missing or undersized{" "}
        <span className="mono-cell">calibration</span> partition.
      </div>
    </Card>
  );
}

/* ------------------------------------------------------------------ */
/* P2.3 Pareto chart                                                   */
/* ------------------------------------------------------------------ */

type CostKey = "bit_width" | "latency";

function costOf(candidate: ExperimentCandidate, key: CostKey): number | null {
  if (key === "bit_width") {
    return candidate.max_integer_bit_width ?? null;
  }
  return candidate.latency_ms_proxy ?? null;
}

function paretoFlags(points: Array<{ x: number; y: number; candidate: ExperimentCandidate }>) {
  return points.map((point) =>
    !points.some(
      (other) =>
        other !== point &&
        other.y >= point.y &&
        other.x <= point.x &&
        (other.y > point.y || other.x < point.x),
    ),
  );
}

function ParetoChart({
  candidates,
  costKey,
}: {
  candidates: ExperimentCandidate[];
  costKey: CostKey;
}) {
  const points = useMemo(
    () =>
      candidates
        .filter(
          (candidate) =>
            candidate.status === "complete" &&
            typeof candidate.cv_score === "number" &&
            costOf(candidate, costKey) !== null,
        )
        .map((candidate) => ({
          x: costOf(candidate, costKey) as number,
          y: candidate.cv_score as number,
          candidate,
        })),
    [candidates, costKey],
  );
  const flags = useMemo(() => paretoFlags(points), [points]);
  const pareto = points
    .filter((_, index) => flags[index])
    .map((point) => ({ ...point, name: `trial ${String(point.candidate.trial)}` }));
  const dominated = points
    .filter((_, index) => !flags[index])
    .map((point) => ({ ...point, name: `trial ${String(point.candidate.trial)}` }));
  const xLabel = costKey === "bit_width" ? "Max integer bit-width" : "Latency proxy (ms/row)";
  const yLabel = "Simulated CV score (fhe='simulate')";

  if (!points.length) {
    return (
      <div className="muted">
        No candidate carries both a simulated CV score and a {costKey === "bit_width" ? "bit-width" : "latency proxy"}.
        (EOA structure rows are plaintext-screened; only the winner is FHE-scored.)
      </div>
    );
  }
  return (
    <div style={{ width: "100%", height: 320 }}>
      <ResponsiveContainer width="100%" height="100%">
        <ScatterChart margin={{ top: 10, right: 20, bottom: 26, left: 8 }}>
          <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
          <XAxis
            type="number"
            dataKey="x"
            name={xLabel}
            stroke="var(--muted)"
            tick={{ fontSize: 11 }}
            label={{ value: xLabel, position: "insideBottom", offset: -16, fontSize: 11 }}
            domain={["auto", "auto"]}
          />
          <YAxis
            type="number"
            dataKey="y"
            name={yLabel}
            stroke="var(--muted)"
            tick={{ fontSize: 11 }}
            label={{ value: yLabel, angle: -90, position: "insideLeft", fontSize: 11 }}
            domain={["auto", "auto"]}
          />
          <Tooltip
            formatter={(value, name) => [fmtNum(value), String(name)]}
            labelFormatter={() => ""}
            contentStyle={{
              background: "var(--panel)",
              border: "1px solid var(--border)",
              borderRadius: 8,
              fontSize: 12,
            }}
          />
          <Legend wrapperStyle={{ fontSize: 12 }} />
          <Scatter name="Dominated" data={dominated} fill="var(--muted)" />
          <Scatter name="Pareto-optimal" data={pareto} fill="var(--good)" />
        </ScatterChart>
      </ResponsiveContainer>
      <div className="hint">
        Each point is one evaluated candidate: simulated CV score (y) against{" "}
        {costKey === "bit_width" ? "max integer bit-width" : "simulated latency proxy"} (x).
        Pareto-optimal candidates maximise score while minimising cost (dominated ones are grey).
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                               */
/* ------------------------------------------------------------------ */

export default function Experiments() {
  const { task } = useTask();
  const formRef = useRef<HTMLDivElement | null>(null);

  const catalogQ = useQuery({ queryKey: ["experiment-catalog"], queryFn: () => catalog(), retry: false });
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const partitions = describeQ.data?.partitions ?? [];
  const target = (describeQ.data?.config?.target as string | null | undefined) ?? null;
  const estimators = catalogQ.data?.estimators ?? [];

  // ---------------- form state ----------------
  const [estimator, setEstimator] = useState("LogisticRegression");
  const selectedEstimator =
    estimators.find((entry) => entry.name === estimator) ?? estimators[0] ?? null;
  const effectiveEstimator = selectedEstimator?.name ?? estimator;
  const [clientStep, setClientStep] = useState("StandardScaler");
  const [partition, setPartition] = useState("train");
  const [calibrationPartition, setCalibrationPartition] = useState("calibration");
  const [strategy, setStrategy] = useState<"surrogate" | "eoa" | "single">("surrogate");
  const [maxGenerations, setMaxGenerations] = useState(3);
  const [iterations, setIterations] = useState(4);
  const [cv, setCv] = useState(3);
  const [minEvals, setMinEvals] = useState(2);
  const [nBitsMin, setNBitsMin] = useState(2);
  const [nBitsMax, setNBitsMax] = useState(6);
  const [errorMode, setErrorMode] = useState<"p_error" | "global_p_error">("p_error");
  const [pError, setPError] = useState("");
  const [globalPError, setGlobalPError] = useState("");
  const [roundingText, setRoundingText] = useState("");
  const [depthMin, setDepthMin] = useState(1);
  const [depthMax, setDepthMax] = useState(6);
  const [treesMin, setTreesMin] = useState(1);
  const [treesMax, setTreesMax] = useState(16);
  const [maxBitWidth, setMaxBitWidth] = useState("24");
  const [maxLatency, setMaxLatency] = useState("");
  const [randomState, setRandomState] = useState(0);
  const [label, setLabel] = useState("");
  const [clientError, setClientError] = useState<string | null>(null);

  // ---------------- job + results ----------------
  const [jobId, setJobId] = useState<string | null>(null);
  const [costKey, setCostKey] = useState<CostKey>("bit_width");
  const jobQ = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId as string),
    enabled: !!jobId,
    retry: false,
    refetchInterval: (query) => {
      const data = query.state.data as { status?: string } | undefined;
      return data?.status && TERMINAL.has(data.status) ? false : 1500;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
  const job = jobQ.data;
  const completed = job?.status === "completed";
  const boardQ = useQuery({
    queryKey: ["leaderboard", task, jobId],
    queryFn: () => leaderboard(task as string, jobId as string),
    enabled: !!task && !!jobId && completed,
    retry: false,
  });
  const board: LeaderboardResponse | undefined = boardQ.data;
  const candidates = board?.candidates ?? [];
  const leaderboardBlock = (board?.leaderboard ?? {}) as Record<string, unknown>;

  const submit = useMutation({
    mutationFn: (body: ExperimentRequest) => runExperiment(task, body),
    onSuccess: (submission) => setJobId(submission.job_id),
  });

  const promote = useMutation({
    mutationFn: (args: { version: string; body: CompileRequest }) =>
      compileVersion(task, args.version, args.body),
  });

  const effectivePartition =
    partition && partitions.some((entry) => entry.name === partition)
      ? partition
      : partitions.some((entry) => entry.name === "train")
        ? "train"
        : (partitions[0]?.name ?? "");

  const roundingCapable = selectedEstimator?.rounding_capable ?? false;

  const validate = (): string | null => {
    if (!effectivePartition) return "Upload a CSV partition on Datasets first.";
    if (nBitsMin < 2 || nBitsMax > 8 || nBitsMin > nBitsMax) {
      return "n_bits must satisfy 2 <= min <= max <= 8.";
    }
    if (depthMin < 1 || depthMax > 32 || depthMin > depthMax) {
      return "max_depth must satisfy 1 <= min <= max <= 32.";
    }
    if (treesMin < 1 || treesMax > 512 || treesMin > treesMax) {
      return "n_estimators must satisfy 1 <= min <= max <= 512.";
    }
    if (cv < 2 || cv > 5) return "cv must be in [2, 5].";
    if (iterations < 1 || iterations > 50) return "surrogate_itrs must be in [1, 50].";
    if (maxGenerations < 1 || maxGenerations > 50) return "max_generations must be in [1, 50].";
    if (roundingText.trim() && roundingCapable && parseRounding(roundingText) === null) {
      return "rounding_threshold_bits must be integers in [2, 16] (e.g. 6 or 4,6), or blank.";
    }
    return null;
  };

  const submitForm = () => {
    const problem = validate();
    setClientError(problem);
    if (problem) return;
    const rounding = roundingCapable ? parseRounding(roundingText) : null;
    const fheSpace: FHESearchSpace = {
      n_bits_min: nBitsMin,
      n_bits_max: nBitsMax,
      error_mode: errorMode,
      p_error: errorMode === "p_error" ? optionalNumber(pError) : null,
      global_p_error: errorMode === "global_p_error" ? optionalNumber(globalPError) : null,
      rounding_threshold_bits: rounding,
      max_depth: { min: depthMin, max: depthMax },
      n_estimators: { min: treesMin, max: treesMax },
    };
    const body: ExperimentRequest = {
      estimator: effectiveEstimator,
      strategy,
      max_generations: maxGenerations,
      surrogate_itrs: iterations,
      fhe_search_space: fheSpace,
      fhe_budget: {
        max_bit_width: optionalInt(maxBitWidth),
        max_estimated_latency_ms: optionalNumber(maxLatency),
      },
      search: { cv, max_iter: iterations, min_evals: minEvals },
      evaluation_mode: "simulate",
      partition: effectivePartition,
      calibration_partition: calibrationPartition.trim() || "calibration",
      client_steps: [clientStep],
      random_state: randomState,
      label: label.trim() || null,
    };
    setJobId(null);
    submit.mutate(body);
  };

  const scrollToForm = () => {
    const container = document.querySelector("main.content");
    const node = formRef.current;
    if (container && node) {
      const rect = node.getBoundingClientRect();
      container.scrollTop = container.scrollTop + rect.top - 16;
    }
  };

  const tuneFromCandidate = (candidate: ExperimentCandidate) => {
    const spec = (board?.spec ?? {}) as Record<string, unknown>;
    if (typeof spec.estimator === "string") setEstimator(spec.estimator);
    if (typeof spec.partition === "string") setPartition(spec.partition);
    if (Array.isArray(spec.client_steps) && spec.client_steps.length) {
      setClientStep(String(spec.client_steps[0]));
    }
    const params = candidate.params ?? {};
    const bits = candidateNBits(candidate);
    if (bits !== null) {
      setNBitsMin(bits);
      setNBitsMax(bits);
    }
    if (candidate.max_depth !== null && candidate.max_depth !== undefined) {
      setDepthMin(candidate.max_depth);
      setDepthMax(candidate.max_depth);
    }
    if (candidate.n_estimators !== null && candidate.n_estimators !== undefined) {
      setTreesMin(candidate.n_estimators);
      setTreesMax(candidate.n_estimators);
    }
    const rate = params.fhe_error_rate;
    if (typeof rate === "number" && Number.isFinite(rate)) {
      const mode = params.fhe_error_mode === "global_p_error" ? "global_p_error" : "p_error";
      setErrorMode(mode);
      if (mode === "p_error") {
        setPError(String(rate));
        setGlobalPError("");
      } else {
        setGlobalPError(String(rate));
        setPError("");
      }
    }
    setStrategy("single");
    setClientError(null);
    scrollToForm();
  };

  const promoteCandidate = (candidate: ExperimentCandidate) => {
    const bits = candidateNBits(candidate);
    if (!jobId || bits === null) return;
    const spec = (board?.spec ?? {}) as Record<string, unknown>;
    const params = candidate.params ?? {};
    const rate = typeof params.fhe_error_rate === "number" ? params.fhe_error_rate : null;
    const mode =
      params.fhe_error_mode === "global_p_error" ? "global_p_error" : errorMode || "p_error";
    const fheSpace: FHESearchSpace = {
      n_bits_min: bits,
      n_bits_max: bits,
      error_mode: mode,
      p_error: mode === "p_error" ? rate : null,
      global_p_error: mode === "global_p_error" ? rate : null,
      rounding_threshold_bits:
        typeof params.fhe_rounding_bits === "number" ? params.fhe_rounding_bits : null,
      max_depth:
        candidate.max_depth !== null && candidate.max_depth !== undefined
          ? { min: candidate.max_depth, max: candidate.max_depth }
          : undefined,
      n_estimators:
        candidate.n_estimators !== null && candidate.n_estimators !== undefined
          ? { min: candidate.n_estimators, max: candidate.n_estimators }
          : undefined,
    };
    const version = `ui-${jobId.slice(0, 6)}-t${String(candidate.trial)}-b${bits}-${Date.now().toString(36).slice(-4)}`;
    const body: CompileRequest = {
      estimator: String(spec.estimator ?? effectiveEstimator),
      fhe_search_space: fheSpace,
      client_steps: Array.isArray(spec.client_steps)
        ? spec.client_steps.map((step) => String(step))
        : [clientStep],
      partition:
        typeof spec.partition === "string" ? spec.partition : effectivePartition || "train",
      calibration_partition: calibrationPartition.trim() || "calibration",
      evaluation_mode: "simulate",
      random_state: Number(spec.random_state ?? randomState),
      n_verify_samples: 3,
      ciphertext_format: "concrete",
      via_mlir: true,
      register_bundle: true,
      label: `promoted from ${jobId.slice(0, 8)} trial ${String(candidate.trial)}`,
    };
    promote.mutate({ version, body });
  };

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Experiments</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to configure an FHE-aware experiment."
        />
      </div>
    );
  }

  const sortedCandidates = [...candidates].sort((left, right) => {
    if (left.is_best && !right.is_best) return -1;
    if (right.is_best && !left.is_best) return 1;
    const leftScore = left.cv_score ?? -Infinity;
    const rightScore = right.cv_score ?? -Infinity;
    return rightScore - leftScore;
  });

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Experiments</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Search and score FHE-compilable pipelines. Optimization, cross-validation and ranking
          run in plaintext; every candidate score is a <strong>simulated</strong> circuit
          (fhe=&quot;simulate&quot;). Encrypted execution is only claimed by the release gates.
        </p>
      </div>

      {describeQ.isLoading && <Loading />}
      {describeQ.isError && <ErrorNote error={describeQ.error} />}

      <PreflightBanner task={task} partition={effectivePartition} target={target} />

      <div ref={formRef}>
        <Card
          title="Search configuration"
          sub="Estimator from the Concrete ML catalogue; strategy and FHE knobs are validated by the API before any job starts."
        >
          {catalogQ.isLoading && <Loading label="Loading estimator catalogue…" />}
          {catalogQ.isError && <ErrorNote error={catalogQ.error} />}

          <fieldset>
            <legend>Model &amp; data</legend>
            <div className="row">
              <div className="field" style={{ flex: "1 1 260px" }}>
                <label htmlFor="ex-estimator">Estimator</label>
                <select
                  id="ex-estimator"
                  value={effectiveEstimator}
                  onChange={(event) => setEstimator(event.target.value)}
                >
                  {estimators.length === 0 && <option value="LogisticRegression">LogisticRegression</option>}
                  {estimators.map((entry: CatalogEstimator) => (
                    <option key={entry.name} value={entry.name}>
                      {entry.name}
                      {entry.family ? ` — ${entry.family}` : ""}
                      {entry.tasks?.length ? ` (${entry.tasks.join("/")})` : ""}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field" style={{ flex: "0 1 190px" }}>
                <label htmlFor="ex-client-step">Client preprocessor</label>
                <select
                  id="ex-client-step"
                  value={clientStep}
                  onChange={(event) => setClientStep(event.target.value)}
                >
                  {(catalogQ.data?.client_steps ?? ["StandardScaler", "MinMaxScaler", "passthrough"]).map(
                    (step) => (
                      <option key={step} value={step}>
                        {step}
                      </option>
                    ),
                  )}
                </select>
              </div>
              <div className="field" style={{ flex: "0 1 160px" }}>
                <label htmlFor="ex-partition">Training partition</label>
                <select
                  id="ex-partition"
                  value={effectivePartition}
                  onChange={(event) => setPartition(event.target.value)}
                >
                  {partitions.length === 0 && <option value="">— none —</option>}
                  {partitions.map((entry) => (
                    <option key={entry.name} value={entry.name}>
                      {entry.name} ({fmtNum(entry.rows)} rows)
                    </option>
                  ))}
                </select>
              </div>
              <div className="field" style={{ flex: "0 1 160px" }}>
                <label htmlFor="ex-calibration">Calibration partition</label>
                <input
                  id="ex-calibration"
                  value={calibrationPartition}
                  onChange={(event) => setCalibrationPartition(event.target.value)}
                  placeholder="calibration"
                />
              </div>
            </div>
            {selectedEstimator && (
              <div className="hint">
                {selectedEstimator.fhe_notes ?? "No FHE note recorded for this estimator."}
                {selectedEstimator.rounding_capable ? " · accepts rounding_threshold_bits" : " · rounding_threshold_bits not available for this terminal"}
                {target ? ` · target ${target}` : " · no target configured"}
              </div>
            )}
          </fieldset>

          <fieldset>
            <legend>Search strategy</legend>
            <div className="radio-row">
              {STRATEGIES.map((entry) => (
                <label key={entry.value}>
                  <input
                    type="radio"
                    name="ex-strategy"
                    checked={strategy === entry.value}
                    onChange={() => setStrategy(entry.value)}
                  />
                  {entry.label}
                </label>
              ))}
            </div>
            <div className="hint" style={{ marginBottom: 8 }}>
              {STRATEGIES.find((entry) => entry.value === strategy)?.hint}
            </div>
            <div className="row">
              <div className="field" style={{ flex: "0 0 150px" }}>
                <label htmlFor="ex-iters">surrogate_itrs</label>
                <input
                  id="ex-iters"
                  type="number"
                  min={1}
                  max={50}
                  value={iterations}
                  onChange={(event) => setIterations(Number(event.target.value))}
                />
              </div>
              {strategy === "eoa" && (
                <div className="field" style={{ flex: "0 0 160px" }}>
                  <label htmlFor="ex-generations">max_generations</label>
                  <input
                    id="ex-generations"
                    type="number"
                    min={1}
                    max={50}
                    value={maxGenerations}
                    onChange={(event) => setMaxGenerations(Number(event.target.value))}
                  />
                </div>
              )}
              <div className="field" style={{ flex: "0 0 110px" }}>
                <label htmlFor="ex-cv">cv folds</label>
                <input
                  id="ex-cv"
                  type="number"
                  min={2}
                  max={5}
                  value={cv}
                  onChange={(event) => setCv(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 130px" }}>
                <label htmlFor="ex-min-evals">min_evals</label>
                <input
                  id="ex-min-evals"
                  type="number"
                  min={1}
                  max={50}
                  value={minEvals}
                  onChange={(event) => setMinEvals(Number(event.target.value))}
                />
              </div>
            </div>
            <div className="hint">
              {strategy === "single"
                ? "Single-pipeline mode collapses the n_bits range to n_bits_max and runs one CV-scored candidate."
                : strategy === "eoa"
                  ? "EOA searches pipeline structures in plaintext; the winning structure is compiled and FHE-scored."
                  : "SurrogateRandomCV evaluates surrogate_itrs candidates over the FHE parameter space."}
            </div>
          </fieldset>

          <fieldset>
            <legend>FHE parameter controls</legend>
            <div className="row">
              <div className="field" style={{ flex: "0 0 120px" }}>
                <label htmlFor="ex-bits-min">n_bits min</label>
                <input
                  id="ex-bits-min"
                  type="number"
                  min={2}
                  max={8}
                  value={nBitsMin}
                  onChange={(event) => setNBitsMin(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 120px" }}>
                <label htmlFor="ex-bits-max">n_bits max</label>
                <input
                  id="ex-bits-max"
                  type="number"
                  min={2}
                  max={8}
                  value={nBitsMax}
                  onChange={(event) => setNBitsMax(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 190px" }}>
                <label htmlFor="ex-error-mode">Error mode</label>
                <select
                  id="ex-error-mode"
                  value={errorMode}
                  onChange={(event) =>
                    setErrorMode(event.target.value as "p_error" | "global_p_error")
                  }
                >
                  <option value="p_error">p_error</option>
                  <option value="global_p_error">global_p_error</option>
                </select>
              </div>
              {errorMode === "p_error" ? (
                <div className="field" style={{ flex: "0 0 170px" }}>
                  <label htmlFor="ex-p-error">p_error (blank = sample)</label>
                  <input
                    id="ex-p-error"
                    type="text"
                    value={pError}
                    onChange={(event) => setPError(event.target.value)}
                    placeholder="e.g. 0.0001"
                  />
                </div>
              ) : (
                <div className="field" style={{ flex: "0 0 170px" }}>
                  <label htmlFor="ex-gp-error">global_p_error (blank = sample)</label>
                  <input
                    id="ex-gp-error"
                    type="text"
                    value={globalPError}
                    onChange={(event) => setGlobalPError(event.target.value)}
                    placeholder="e.g. 0.01"
                  />
                </div>
              )}
              <div className="field" style={{ flex: "0 1 200px" }}>
                <label htmlFor="ex-rounding">
                  rounding_threshold_bits {roundingCapable ? "" : "(adapter terminals only)"}
                </label>
                <input
                  id="ex-rounding"
                  type="text"
                  value={roundingText}
                  disabled={!roundingCapable}
                  onChange={(event) => setRoundingText(event.target.value)}
                  placeholder={roundingCapable ? "e.g. 6 or 4,6" : "not supported by this terminal"}
                />
              </div>
            </div>
            <div className="row">
              <div className="field" style={{ flex: "0 0 140px" }}>
                <label htmlFor="ex-depth-min">max_depth min</label>
                <input
                  id="ex-depth-min"
                  type="number"
                  min={1}
                  max={32}
                  value={depthMin}
                  onChange={(event) => setDepthMin(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 140px" }}>
                <label htmlFor="ex-depth-max">max_depth max</label>
                <input
                  id="ex-depth-max"
                  type="number"
                  min={1}
                  max={32}
                  value={depthMax}
                  onChange={(event) => setDepthMax(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 150px" }}>
                <label htmlFor="ex-trees-min">n_estimators min</label>
                <input
                  id="ex-trees-min"
                  type="number"
                  min={1}
                  max={512}
                  value={treesMin}
                  onChange={(event) => setTreesMin(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 0 150px" }}>
                <label htmlFor="ex-trees-max">n_estimators max</label>
                <input
                  id="ex-trees-max"
                  type="number"
                  min={1}
                  max={512}
                  value={treesMax}
                  onChange={(event) => setTreesMax(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "0 1 200px" }}>
                <label>evaluation_mode (CV)</label>
                <div style={{ padding: "7px 0" }}>
                  <Badge tone="info">simulate — locked for CV</Badge>
                </div>
              </div>
            </div>
            <div className="hint">
              max_depth / n_estimators bounds are searched only for estimators that declare them
              (trees, XGBoost); other terminals ignore them. p_error and global_p_error are
              mutually exclusive — leave the field blank to sample the FHE default range.
            </div>
          </fieldset>

          <fieldset>
            <legend>FHE budget constraints (optional)</legend>
            <div className="row">
              <div className="field" style={{ flex: "0 1 200px" }}>
                <label htmlFor="ex-bit-budget">max_bit_width</label>
                <input
                  id="ex-bit-budget"
                  type="text"
                  value={maxBitWidth}
                  onChange={(event) => setMaxBitWidth(event.target.value)}
                  placeholder="blank = no limit"
                />
              </div>
              <div className="field" style={{ flex: "0 1 220px" }}>
                <label htmlFor="ex-latency">max_estimated_latency_ms</label>
                <input
                  id="ex-latency"
                  type="text"
                  value={maxLatency}
                  onChange={(event) => setMaxLatency(event.target.value)}
                  placeholder="blank = no proxy budget"
                />
              </div>
              <div className="field" style={{ flex: "0 0 130px" }}>
                <label htmlFor="ex-seed">random_state</label>
                <input
                  id="ex-seed"
                  type="number"
                  value={randomState}
                  onChange={(event) => setRandomState(Number(event.target.value))}
                />
              </div>
              <div className="field" style={{ flex: "1 1 180px" }}>
                <label htmlFor="ex-label">Label (optional)</label>
                <input
                  id="ex-label"
                  value={label}
                  onChange={(event) => setLabel(event.target.value)}
                  placeholder="human-readable job label"
                />
              </div>
            </div>
            <div className="hint">
              max_bit_width caps the compiled accumulator bit-width; a candidate above it is
              rejected by the objective. max_estimated_latency_ms is a simulated proxy
              (milliseconds per row), not a measured encrypted latency.
            </div>
          </fieldset>

          {clientError && <ErrorNote error={clientError} />}
          {submit.isError && <ErrorNote error={submit.error} />}

          <div className="row" style={{ alignItems: "center" }}>
            <button
              type="button"
              className="btn primary"
              disabled={submit.isPending}
              onClick={submitForm}
            >
              {submit.isPending ? "Submitting…" : "Run FHE search"}
            </button>
            <span className="hint" style={{ marginTop: 0 }}>
              Plaintext search; scores are simulated (fhe=&quot;simulate&quot;).
            </span>
          </div>
        </Card>
      </div>

      {jobId && (
        <Card
          title="Experiment job"
          sub="The search runs in a spawned child process (concrete's compiler is main-thread-only)."
        >
          <div className="row" style={{ alignItems: "center" }}>
            <span className="muted">Job</span>
            <span className="mono-cell">{jobId}</span>
            {job && <StatusBadge status={job.status} />}
            {job && job.elapsed_seconds !== undefined && job.elapsed_seconds !== null && (
              <span className="muted">{fmtNum(job.elapsed_seconds, 1)} s elapsed</span>
            )}
            <Link to="/jobs" className="btn small">
              Job tracker
            </Link>
          </div>
          {jobQ.isError && <ErrorNote error={jobQ.error} />}
          {job?.status === "failed" && <ErrorNote error={job.error ?? "experiment failed"} />}
        </Card>
      )}

      {completed && boardQ.isLoading && <Loading label="Reading leaderboard…" />}
      {boardQ.isError && <ErrorNote error={boardQ.error} />}

      {boardQ.data && (
        <>
          <div className="grid cols-4">
            <Stat
              label="Simulated score (refit)"
              value={fmtNum(leaderboardBlock.accuracy_simulated)}
              sub={`mode ${String(leaderboardBlock.mode ?? "—")} · CV ${String(leaderboardBlock.cv_folds ?? "—")} folds`}
            />
            <Stat
              label="Clear-vs-simulated Δ"
              value={fmtNum(leaderboardBlock.clear_vs_simulated_delta)}
              tone={
                typeof leaderboardBlock.clear_vs_simulated_delta === "number" &&
                leaderboardBlock.clear_vs_simulated_delta < 0
                  ? "warn"
                  : undefined
              }
              sub={`clear ${fmtNum(leaderboardBlock.accuracy_clear)}`}
            />
            <Stat
              label="Max bit-width / PBS"
              value={fmtNum(leaderboardBlock.max_integer_bit_width)}
              sub={`PBS ${fmtNum(leaderboardBlock.programmable_bootstrap_count)}`}
            />
            <Stat
              label="Candidates"
              value={fmtNum(candidates.length)}
              sub={`strategy ${String(leaderboardBlock.strategy ?? "surrogate")}`}
            />
          </div>

          <Card
            title="Pareto frontier"
            sub="Simulated CV score (y, fhe='simulate') against circuit cost (x). Pareto-optimal candidates maximise score while minimising cost."
            actions={
              <select
                aria-label="Pareto cost axis"
                value={costKey}
                onChange={(event) => setCostKey(event.target.value as CostKey)}
              >
                <option value="bit_width">Max circuit bit-width</option>
                <option value="latency">Estimated latency (ms/row proxy)</option>
              </select>
            }
          >
            <ParetoChart candidates={candidates} costKey={costKey} />
            {typeof leaderboardBlock.note === "string" && (
              <div className="warn-note" style={{ marginTop: 8 }}>
                {leaderboardBlock.note}
              </div>
            )}
          </Card>

          <Card
            title="Top pipelines"
            sub="Per-candidate rows from the search ledger. Clear / simulated / Δ appear on the refitted best candidate; other rows carry their simulated CV score and circuit counters."
          >
            {promote.isError && <ErrorNote error={promote.error} />}
            {promote.isSuccess && (
              <div className="ok-text" style={{ marginBottom: 8 }}>
                Compilation job {promote.data.job_id} submitted for bundle version{" "}
                <span className="mono-cell">{promote.data.version}</span>.{" "}
                <Link to="/bundles">Model Bundles</Link>
              </div>
            )}
            <Table<ExperimentCandidate>
              columns={[
                "Trial",
                "Pipeline (Client preprocessor | FHE estimator)",
                "CV simulated score",
                "Clear (refit)",
                "Simulated (refit)",
                "Δ clear→sim",
                "Max bit-width",
                "Overflow / failures",
                "Actions",
              ]}
              rows={sortedCandidates}
              keyOf={(candidate, index) => `${String(candidate.trial)}-${index}`}
              render={(candidate) => {
                const isStructureRow = candidate.stage === "structure_screen";
                return [
                  <td key="trial">
                    <span className="mono-cell">{String(candidate.trial)}</span>
                    {candidate.is_best && (
                      <>
                        {" "}
                        <Badge tone="ok">best</Badge>
                      </>
                    )}
                    {candidate.penalised && (
                      <>
                        {" "}
                        <Badge tone="warn">penalised</Badge>
                      </>
                    )}
                  </td>,
                  <td key="pipeline">
                    <div className="mono-cell">{candidate.pipeline_summary ?? "—"}</div>
                    <div className="muted" style={{ fontSize: 11 }}>
                      {isStructureRow
                        ? "structure screen · plaintext CV"
                        : candidate.evaluation_mode === "clear"
                          ? "clear evaluation"
                          : "fhe='simulate'"}
                      {candidate.max_depth !== null && candidate.max_depth !== undefined
                        ? ` · depth ${candidate.max_depth}`
                        : ""}
                      {candidate.n_estimators !== null && candidate.n_estimators !== undefined
                        ? ` · trees ${candidate.n_estimators}`
                        : ""}
                    </div>
                  </td>,
                  <td key="cv">{fmtNum(candidate.cv_score)}</td>,
                  <td key="clear">{fmtNum(candidate.clear_score)}</td>,
                  <td key="sim">{fmtNum(candidate.simulated_refit_score)}</td>,
                  <td key="delta">{fmtNum(candidate.clear_vs_simulated_delta)}</td>,
                  <td key="bits">{fmtNum(candidate.max_integer_bit_width)}</td>,
                  <td key="overflow">
                    {fmtNum(candidate.overflow_count ?? 0)} overflow /{" "}
                    {fmtNum(candidate.folds_rejected ?? 0)} rejected fold(s)
                    {(candidate.compile_failure_count ?? 0) > 0 && (
                      <>
                        {" "}
                        <Badge tone="err">{candidate.compile_failure_count} compile fail</Badge>
                      </>
                    )}
                    {(candidate.violations?.length ?? 0) > 0 && (
                      <div className="muted" style={{ fontSize: 11 }}>
                        {candidate.violations?.slice(0, 2).join("; ")}
                      </div>
                    )}
                  </td>,
                  <td key="actions">
                    <div className="row" style={{ gap: 6 }}>
                      <button
                        type="button"
                        className="btn small"
                        onClick={() => tuneFromCandidate(candidate)}
                      >
                        Tune
                      </button>
                      <button
                        type="button"
                        className="btn small"
                        disabled={
                          promote.isPending ||
                          candidateNBits(candidate) === null ||
                          candidate.penalised
                        }
                        title={
                          candidateNBits(candidate) === null
                            ? "This row is a plaintext structure screen; only the compiled winner can be promoted."
                            : "Compile this candidate into a bundle"
                        }
                        onClick={() => promoteCandidate(candidate)}
                      >
                        {promote.isPending ? "Promoting…" : "Promote to Bundle"}
                      </button>
                    </div>
                  </td>,
                ];
              }}
            />
            {candidates.length === 0 && (
              <div className="muted">
                This job returned no per-candidate rows (an older result shape). The refit
                summary above is still valid.
              </div>
            )}
            <div className="hint">
              <strong>Promote to Bundle</strong> submits{" "}
              <span className="mono-cell">POST /api/bundles/&#123;task&#125;/&#123;version&#125;/compile</span>{" "}
              with the candidate&apos;s sampled FHE parameters; compilation runs as a separate job
              (calibration → compile → verify).
            </div>
          </Card>
        </>
      )}
    </div>
  );
}

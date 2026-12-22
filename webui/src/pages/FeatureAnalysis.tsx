/**
 * P1.4 (a) — Feature Analysis.
 *
 * Plaintext dataset-level analyses: SensAprx Sobol / Morris / delta sensitivity
 * over a stored partition (asynchronous job), Pearson-correlation pruning and a
 * correlation-matrix heatmap. No FHE circuit is compiled or queried here; the
 * sensitivity surrogate is a plaintext regressor fitted on the partition.
 */

import { useEffect, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import {
  correlationMatrix,
  correlationThreshold,
  describeTask,
  getJob,
  runSensitivity,
} from "../api";
import type {
  CorrelationMatrixResponse,
  CorrelationThresholdResponse,
  JobRecord,
  SensitivityResult,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  StatusBadge,
  Stat,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);

function heatColor(value: number | null, diagonal: boolean): string {
  if (diagonal) return "rgba(110, 168, 254, 0.35)";
  if (value === null || !Number.isFinite(value)) return "var(--panel-2)";
  const magnitude = Math.min(Math.abs(value), 1);
  // Blue for positive, warm for negative; opacity tracks |r|.
  if (value >= 0) return `rgba(110, 168, 254, ${(magnitude * 0.7).toFixed(2)})`;
  return `rgba(239, 107, 107, ${(magnitude * 0.7).toFixed(2)})`;
}

function CorrelationMatrix({ matrix }: { matrix: CorrelationMatrixResponse }) {
  const labels = matrix.labels ?? [];
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            <th>Feature</th>
            {labels.map((label) => (
              <th key={label} className="mono-cell">
                {label}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {labels.map((rowLabel, rowIndex) => (
            <tr key={rowLabel}>
              <td className="mono-cell">{rowLabel}</td>
              {(matrix.values?.[rowIndex] ?? []).map((value, columnIndex) => (
                <td
                  key={`${rowLabel}-${labels[columnIndex]}`}
                  className="heat-cell mono-cell"
                  style={{ background: heatColor(value, rowIndex === columnIndex) }}
                  title={`${rowLabel} × ${labels[columnIndex]} = ${fmtNum(value, 3)}`}
                >
                  {value === null || value === undefined ? "—" : value.toFixed(2)}
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export default function FeatureAnalysis() {
  const { task } = useTask();
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const partitions = describeQ.data?.partitions ?? [];
  const config = describeQ.data?.config;
  const target = (config?.target as string | null | undefined) ?? null;

  const [partition, setPartition] = useState("");
  useEffect(() => {
    if (!partitions.length) {
      setPartition("");
      return;
    }
    if (!partitions.some((entry) => entry.name === partition)) {
      setPartition(partitions.some((entry) => entry.name === "train") ? "train" : partitions[0].name);
    }
  }, [partitions, partition, task]);

  const [method, setMethod] = useState<"sobol" | "morris" | "delta-mmnt">("sobol");
  const [topK, setTopK] = useState(10);
  const [numSmpl, setNumSmpl] = useState(512);
  const [jobId, setJobId] = useState<string | null>(null);

  const run = useMutation({
    mutationFn: () =>
      runSensitivity(task, {
        partition,
        method,
        n_features_to_select: Number(topK),
        num_smpl: Number(numSmpl),
      }),
    onSuccess: (submission) => setJobId(submission.job_id),
  });

  const jobQ = useQuery({
    queryKey: ["job", jobId],
    queryFn: () => getJob(jobId as string),
    enabled: !!jobId,
    retry: false,
    refetchInterval: (query) => {
      const data = query.state.data as JobRecord | undefined;
      return data && TERMINAL.has(data.status) ? false : 1500;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
  const job = jobQ.data;
  const result = (job?.result as SensitivityResult | null) ?? null;

  const [threshold, setThreshold] = useState(0.7);
  const prune = useMutation({
    mutationFn: () => correlationThreshold(task, { threshold: Number(threshold), partition }),
  });
  const thresholdResult = prune.data as CorrelationThresholdResponse | undefined;

  const matrixQ = useQuery({
    queryKey: ["correlation-matrix", task, partition],
    queryFn: () => correlationMatrix(task, { partition, max_features: 40 }),
    enabled: !!task && !!partition,
    retry: false,
  });

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Feature Analysis</h1>
        </div>
        <EmptyState title="Select a task" hint="Pick a task in the top bar to analyse its features." />
      </div>
    );
  }

  const sortedWeights = result
    ? result.feature_columns
        .map((feature, index) => ({ feature, weight: result.weights?.[index] ?? null }))
        .sort((a, b) => Math.abs(b.weight ?? 0) - Math.abs(a.weight ?? 0))
    : [];
  const topSet = new Set(result?.top_feature_names ?? []);

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Feature Analysis</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Plaintext, dataset-level analysis. Sensitivity runs a surrogate regressor over
          method-generated input ranges (SALib Sobol / Morris / delta); correlation pruning uses
          Pearson correlation. None of these is a query on an FHE model and none is a causal effect.
        </p>
      </div>

      {describeQ.isLoading && <Loading />}
      {describeQ.isError && <ErrorNote error={describeQ.error} />}

      <Card title="Partition" sub="Numeric feature columns are analysed; non-numeric columns are excluded and reported.">
        <div className="row">
          <div className="field" style={{ flex: "0 1 260px" }}>
            <label htmlFor="fa-partition">Partition</label>
            <select id="fa-partition" value={partition} onChange={(event) => setPartition(event.target.value)}>
              {partitions.length === 0 && <option value="">— none —</option>}
              {partitions.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.name} ({fmtNum(entry.rows)} rows)
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 220px" }}>
            <label>Target</label>
            <div style={{ padding: "7px 0" }}>
              {target ? <Badge tone="ok">{target}</Badge> : <Badge tone="warn">not set</Badge>}
            </div>
          </div>
        </div>
        {!target && (
          <div className="warn-note">
            Set a target column on the Datasets page before running sensitivity or correlation
            pruning. Sensitivity also requires a numeric target — use label encoding if needed.
          </div>
        )}
      </Card>

      <Card
        title="Sensitivity analysis (SensAprx)"
        sub="Runs as a background job; the surrogate regressor is fitted in plaintext on the selected partition."
      >
        <div className="row">
          <div className="field">
            <label>Method</label>
            <div className="radio-row">
              {(["sobol", "morris", "delta-mmnt"] as const).map((entry) => (
                <label key={entry}>
                  <input type="radio" checked={method === entry} onChange={() => setMethod(entry)} />
                  {entry}
                </label>
              ))}
            </div>
          </div>
          <div className="field" style={{ flex: "0 0 150px" }}>
            <label htmlFor="fa-topk">Top features</label>
            <input
              id="fa-topk"
              type="number"
              min={1}
              max={100}
              value={topK}
              onChange={(event) => setTopK(Number(event.target.value))}
            />
          </div>
          <div className="field" style={{ flex: "0 0 150px" }}>
            <label htmlFor="fa-samples">Samples (num_smpl)</label>
            <input
              id="fa-samples"
              type="number"
              min={8}
              max={4096}
              value={numSmpl}
              onChange={(event) => setNumSmpl(Number(event.target.value))}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            disabled={!partition || !target || run.isPending}
            onClick={() => run.mutate()}
          >
            {run.isPending ? "Submitting…" : "Run sensitivity"}
          </button>
        </div>
        {run.isError && <ErrorNote error={run.error} />}
        {jobId && (
          <>
            <hr className="divider" />
            <div className="row" style={{ alignItems: "center" }}>
              <span className="muted">Job</span>
              <span className="mono-cell">{jobId}</span>
              {job && <StatusBadge status={job.status} />}
              {job && job.elapsed_seconds !== undefined && job.elapsed_seconds !== null && (
                <span className="muted">{fmtNum(job.elapsed_seconds, 1)} s elapsed</span>
              )}
            </div>
            {jobQ.isError && <ErrorNote error={jobQ.error} />}
            {job?.status === "failed" && <ErrorNote error={job.error ?? "sensitivity job failed"} />}
            {result && (
              <div className="stack" style={{ marginTop: 10 }}>
                <div className="grid cols-4">
                  <Stat label="Method" value={result.method} />
                  <Stat label="Features analysed" value={fmtNum(result.feature_columns.length)} />
                  <Stat label="Rows used" value={fmtNum(result.row_count)} />
                  <Stat
                    label="Excluded (non-numeric)"
                    value={fmtNum(result.excluded_feature_names.length)}
                  />
                </div>
                {result.estimator && (
                  <div className="hint">Delta estimator: {String(result.estimator)}</div>
                )}
                <Table
                  columns={["Rank", "Feature", "Weight (sensitivity index)", "Top-K"]}
                  rows={sortedWeights.map((entry, index) => ({ ...entry, rank: index + 1 }))}
                  keyOf={(entry) => entry.feature}
                  render={(entry) => [
                    <td key="r">{entry.rank}</td>,
                    <td key="f" className="mono-cell">{entry.feature}</td>,
                    <td key="w">{fmtNum(entry.weight)}</td>,
                    <td key="t">{topSet.has(entry.feature) ? <Badge tone="ok">top</Badge> : "—"}</td>,
                  ]}
                />
                {result.excluded_feature_names.length > 0 && (
                  <div className="hint">
                    Excluded non-numeric (or beyond the 50-feature cap) columns:{" "}
                    {result.excluded_feature_names.join(", ")}
                  </div>
                )}
                <div className="hint">
                  {Array.isArray(result.interpretation?.limitations)
                    ? (result.interpretation?.limitations as string[]).join(" ")
                    : ""}
                </div>
              </div>
            )}
          </>
        )}
      </Card>

      <Card
        title="Correlation pruning"
        sub="Synchronous Pearson-correlation selector (CorrelationThreshold): drops features above the threshold, keeping a minimal set."
      >
        <div className="row">
          <div className="field" style={{ flex: "0 0 160px" }}>
            <label htmlFor="fa-threshold">Threshold |r|</label>
            <input
              id="fa-threshold"
              type="number"
              min={0}
              max={1}
              step={0.05}
              value={threshold}
              onChange={(event) => setThreshold(Number(event.target.value))}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            disabled={!partition || !target || prune.isPending}
            onClick={() => prune.mutate()}
          >
            {prune.isPending ? "Pruning…" : "Run correlation pruning"}
          </button>
        </div>
        {prune.isError && <ErrorNote error={prune.error} />}
        {thresholdResult && (
          <div className="stack" style={{ marginTop: 10 }}>
            <div className="grid cols-4">
              <Stat label="Features" value={fmtNum(thresholdResult.feature_columns.length)} />
              <Stat label="Kept" value={fmtNum(thresholdResult.kept_feature_names.length)} tone="ok" />
              <Stat
                label="Dropped"
                value={fmtNum(thresholdResult.dropped_feature_names.length)}
                tone={thresholdResult.dropped_feature_names.length ? "warn" : undefined}
              />
              <Stat label="Rows" value={fmtNum(thresholdResult.row_count)} />
            </div>
            <KeyValues
              rows={[
                [
                  "Kept",
                  thresholdResult.kept_feature_names.length
                    ? thresholdResult.kept_feature_names.join(", ")
                    : "—",
                ],
                [
                  "Dropped",
                  thresholdResult.dropped_feature_names.length ? (
                    <span className="warn-text">{thresholdResult.dropped_feature_names.join(", ")}</span>
                  ) : (
                    <span className="muted">none</span>
                  ),
                ],
                [
                  "Excluded non-numeric",
                  thresholdResult.excluded_feature_names.length
                    ? thresholdResult.excluded_feature_names.join(", ")
                    : "none",
                ],
              ]}
            />
            <div className="hint">
              A selection is not a weighting: feed kept columns, not dropped ones, into the search
              space; do not double-count pruning as evidence of importance.
            </div>
          </div>
        )}
      </Card>

      <Card
        title="Feature correlation matrix"
        sub="Pearson correlation of numeric feature columns (up to 40 columns); blue positive, red negative."
      >
        {matrixQ.isLoading && <Loading />}
        {matrixQ.isError && <ErrorNote error={matrixQ.error} />}
        {matrixQ.data && (
          <>
            <CorrelationMatrix matrix={matrixQ.data} />
            {matrixQ.data.excluded_feature_names.length > 0 && (
              <div className="hint">
                Excluded: {matrixQ.data.excluded_feature_names.join(", ")}
              </div>
            )}
          </>
        )}
      </Card>
    </div>
  );
}

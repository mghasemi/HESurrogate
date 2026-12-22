/**
 * P4.1 — Simulation-backed evaluation.
 *
 * Every predictive number on this page is a simulated circuit number (`fhe="simulate"`):
 * the bundle's recorded quantised model is recompiled in a child process and replayed in
 * the Virtual Library. Encrypted execution claims belong to the release gates.
 *
 * Sections: metric comparison across bundle versions, repeated nested CV with fold-level
 * uncertainty, the Clear-vs-FHE fidelity card (float reference vs simulated circuit), and
 * paired comparison of two versions including circuit complexity.
 */

import { useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";

import {
  catalog,
  compareVersions,
  describeTask,
  fidelityReport,
  listBundles,
  nestedCv,
} from "../api";
import type {
  BundleVersionEntry,
  CatalogEstimator,
  FHESearchSpace,
  NestedCVRequest,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
  Tabs,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function fmtPct(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

function metricValue(version: BundleVersionEntry, metric: string): number | null {
  const metrics = asRecord(version.metrics);
  const fhe = asRecord(version.fhe);
  if (metric === "simulated") {
    const value = metrics.accuracy_simulated;
    return typeof value === "number" ? value : null;
  }
  if (metric === "clear") {
    const value = metrics.accuracy_clear;
    return typeof value === "number" ? value : null;
  }
  if (metric === "delta") {
    const sim = metrics.accuracy_simulated;
    const clear = metrics.accuracy_clear;
    return typeof sim === "number" && typeof clear === "number" ? sim - clear : null;
  }
  if (metric === "bit_width") {
    const value = fhe.max_integer_bit_width;
    return typeof value === "number" ? value : null;
  }
  const pbs = fhe.programmable_bootstrap_count;
  return typeof pbs === "number" ? pbs : null;
}

const METRIC_TABS = [
  { id: "simulated", label: "Simulated score" },
  { id: "clear", label: "Clear score" },
  { id: "delta", label: "Clear → simulated Δ" },
  { id: "bit_width", label: "Max bit-width" },
  { id: "pbs", label: "PBS count" },
];

function SummarizeNestedCv({ nested }: { nested: Record<string, unknown> }) {
  const folds = Array.isArray(nested.folds)
    ? (nested.folds as Array<Record<string, unknown>>)
    : [];
  const scores = folds
    .map((fold) => fold.score)
    .filter((score): score is number => typeof score === "number" && Number.isFinite(score));
  const count = scores.length;
  const mean = typeof nested.mean_score === "number" ? nested.mean_score : null;
  const std = typeof nested.std_score === "number" ? nested.std_score : null;
  const sem = count > 1 && std !== null ? std / Math.sqrt(count) : null;
  const ciLow = mean !== null && sem !== null ? mean - 1.96 * sem : null;
  const ciHigh = mean !== null && sem !== null ? mean + 1.96 * sem : null;
  const chartData = folds.map((fold, index) => ({
    fold: String(fold.fold ?? index + 1),
    score: typeof fold.score === "number" ? fold.score : null,
  }));

  return (
    <div>
      <div className="grid cols-4" style={{ marginBottom: 10 }}>
        <Stat
          label="Mean outer score"
          value={fmtNum(mean)}
          sub={`${String(nested.scoring ?? "—")} · mode ${String(nested.mode ?? "—")}`}
        />
        <Stat
          label="Std across folds"
          value={fmtNum(std)}
          sub={`${String(nested.outer_splits ?? "—")} outer × ${String(nested.inner_splits ?? "—")} inner`}
        />
        <Stat
          label="95% CI (normal approx)"
          value={ciLow !== null && ciHigh !== null ? `[${fmtNum(ciLow)}, ${fmtNum(ciHigh)}]` : "—"}
          sub={`n=${count} folds; ±1.96·SEM`}
        />
        <Stat
          label="Compilations"
          value={fmtNum(nested.n_compilations)}
          sub={`${fmtNum(nested.n_candidates)} candidate(s)/inner fold · ${fmtNum(nested.elapsed_seconds, 1)} s`}
        />
      </div>

      {chartData.length > 0 && (
        <div style={{ width: "100%", height: 240 }}>
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={chartData} margin={{ top: 8, right: 18, bottom: 18, left: 4 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
              <XAxis dataKey="fold" stroke="var(--muted)" tick={{ fontSize: 11 }} />
              <YAxis stroke="var(--muted)" tick={{ fontSize: 11 }} domain={["auto", "auto"]} />
              <Tooltip
                contentStyle={{
                  background: "var(--panel)",
                  border: "1px solid var(--border)",
                  borderRadius: 8,
                  fontSize: 12,
                }}
              />
              <Line type="monotone" dataKey="score" stroke="var(--accent)" strokeWidth={2} />
            </LineChart>
          </ResponsiveContainer>
        </div>
      )}

      <Table<Record<string, unknown>>
        columns={["Outer fold", "Best params", "Inner scores (per candidate)", "Outer score", "Rows train/test", "Failed trials"]}
        rows={folds}
        keyOf={(fold, index) => `${String(fold.fold ?? index)}-${index}`}
        render={(fold) => {
          const params = asRecord(fold.best_params);
          const inner = asRecord(fold.inner_scores);
          const failures = Array.isArray(fold.failures) ? fold.failures : [];
          return [
            <td key="f" className="mono-cell">
              {String(fold.fold ?? "—")}
            </td>,
            <td key="p" className="mono-cell">
              {Object.entries(params)
                .map(([key, value]) => `${key}=${String(value)}`)
                .join(", ") || "default"}
            </td>,
            <td key="i">
              {Object.entries(inner).length ? (
                Object.entries(inner).map(([label, scores]) => (
                  <div key={label} className="mono-cell" style={{ fontSize: 11 }}>
                    {label}:{" "}
                    {Array.isArray(scores)
                      ? scores.map((score) => fmtNum(score, 3)).join(", ")
                      : String(scores)}
                  </div>
                ))
              ) : (
                <span className="muted">—</span>
              )}
            </td>,
            <td key="s">{fmtNum(fold.score)}</td>,
            <td key="r">
              {String(fold.n_train ?? "—")} / {String(fold.n_test ?? "—")}
            </td>,
            <td key="x">{fmtNum(failures.length)}</td>,
          ];
        }}
      />
      <div className="hint">
        Each outer fold selects hyperparameters inside its own inner folds, compiles circuits
        for both selection and the refit, then scores the held-out fold with fhe=&quot;simulate&quot;.
        The interval above treats the outer-fold scores as the sample; this pin has no repeated
        CV endpoint, so it is an across-fold normal-approximation interval, not a bootstrap over
        repeats. A one-point difference between two candidates is not a ranking (circuits are
        recompiled per fold and approximately-rounded circuits are not reproducible across
        compiles).
      </div>
    </div>
  );
}

function FidelityCard({ task, versions }: { task: string; versions: BundleVersionEntry[] }) {
  const [version, setVersion] = useState("");
  const [partition, setPartition] = useState("test");
  const [nBins, setNBins] = useState(10);
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    retry: false,
  });
  const partitions = describeQ.data?.partitions ?? [];
  const effectivePartition =
    partition && partitions.some((entry) => entry.name === partition)
      ? partition
      : partitions.some((entry) => entry.name === "test")
        ? "test"
        : partitions.some((entry) => entry.name === "train")
          ? "train"
          : (partitions[0]?.name ?? "test");
  const effectiveVersion =
    version && versions.some((entry) => entry.version === version)
      ? version
      : (versions[0]?.version ?? "");

  const mutation = useMutation({
    mutationFn: () =>
      fidelityReport(task, effectiveVersion, { partition: effectivePartition, n_bins: nBins }),
  });

  const data = mutation.data;
  const report = asRecord(data?.fidelity);
  const predictions = asRecord(report.predictions);
  const classification = asRecord(report.classification);
  const regression = asRecord(report.regression);
  const fhe = asRecord(report.fhe);
  const circuit = asRecord(fhe.circuit);
  const calibration = asRecord(report.calibration_inputset);
  const provenance = asRecord(data?.circuit_provenance);
  const isClassifier = report.task === "classifier";

  return (
    <Card
      title="Clear-vs-FHE Fidelity"
      sub="Genuine float reference (predict_float) compared with the fhe='simulate' circuit on the same rows: quantisation and PBS noise folded into one reported gap."
    >
      <div className="row" style={{ alignItems: "flex-end" }}>
        <div className="field" style={{ flex: "1 1 220px" }}>
          <label htmlFor="fi-version">Bundle version</label>
          <select
            id="fi-version"
            value={effectiveVersion}
            onChange={(event) => setVersion(event.target.value)}
          >
            {versions.length === 0 && <option value="">— no bundles —</option>}
            {versions.map((entry) => (
              <option key={entry.version} value={entry.version}>
                {entry.version}
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "0 1 170px" }}>
          <label htmlFor="fi-partition">Partition</label>
          <select
            id="fi-partition"
            value={effectivePartition}
            onChange={(event) => setPartition(event.target.value)}
          >
            {partitions.length === 0 && (
              <option value={effectivePartition}>{effectivePartition}</option>
            )}
            {partitions.map((entry) => (
              <option key={entry.name} value={entry.name}>
                {entry.name} ({fmtNum(entry.rows)} rows)
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="fi-bins">ECE bins</label>
          <input
            id="fi-bins"
            type="number"
            min={3}
            max={50}
            value={nBins}
            onChange={(event) => setNBins(Number(event.target.value))}
          />
        </div>
        <button
          type="button"
          className="btn primary"
          disabled={mutation.isPending || !effectiveVersion}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Recompiling & comparing…" : "Run fidelity report"}
        </button>
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && (
        <Loading label="Recompiling the recorded quantised model and replaying fhe='simulate'…" />
      )}

      {data && (
        <div style={{ marginTop: 12 }}>
          {Object.keys(provenance).length > 0 && (
            <div className="warn-note" style={{ marginBottom: 10 }}>
              Circuit provenance: recompiled = {String(provenance.recompiled ?? "—")}
              {provenance.partition
                ? ` on partition ${String(provenance.partition)}`
                : ""}
              . This is a new compile of the recorded model, not the shipped machine code.
            </div>
          )}
          <div className="hint" style={{ marginBottom: 8 }}>
            Mode <strong>{String(report.mode ?? "simulate")}</strong> · task{" "}
            {String(report.task ?? "—")} · estimator {String(report.estimator ?? "—")} ·{" "}
            {String(report.n_rows ?? "—")} rows · reference: {String(report.reference ?? "—")}
          </div>
          <div className="grid cols-4">
            {isClassifier ? (
              <Stat
                label="Prediction agreement"
                value={fmtPct(predictions.agreement)}
                sub={`${fmtNum(predictions.n_disagreements)} disagreements of ${String(report.n_rows ?? "—")}`}
                tone={
                  typeof predictions.agreement === "number" && predictions.agreement < 0.95
                    ? "warn"
                    : undefined
                }
              />
            ) : (
              <Stat
                label="Relative MAE (vs spread)"
                value={fmtNum(predictions.relative_mae)}
                sub={`relative max |Δ| ${fmtNum(predictions.relative_max_abs)}`}
              />
            )}
            <Stat
              label="Mean |Δ| / RMSE / max |Δ|"
              value={`${fmtNum(predictions.mae)} / ${fmtNum(predictions.rmse)}`}
              sub={`max ${fmtNum(predictions.max_abs)} · signed ${fmtNum(predictions.mean_signed_delta)}`}
            />
            {isClassifier ? (
              <Stat
                label="Calibration drift (ECE)"
                value={fmtNum(classification.calibration_drift)}
                sub={`reference ${fmtNum(classification.ece_reference)} → simulated ${fmtNum(classification.ece_simulated)}`}
              />
            ) : (
              <Stat
                label="R² / MAE shift"
                value={fmtNum(regression.r2_simulated)}
                sub={`R² ref ${fmtNum(regression.r2_reference)} · ΔR² ${fmtNum(regression.r2_shift)} · ΔMAE ${fmtNum(regression.mae_shift)}`}
              />
            )}
            <Stat
              label="Max bit-width / PBS"
              value={`${fmtNum(circuit.maximum_integer_bit_width)} / ${fmtNum(circuit.programmable_bootstrap_count)}`}
              sub={`key switches ${fmtNum(circuit.key_switch_count)} · complexity ${fmtNum(circuit.complexity)}`}
            />
          </div>

          {isClassifier && (
            <div className="grid cols-3" style={{ marginTop: 10 }}>
              <Stat
                label="Accuracy reference → simulated"
                value={`${fmtNum(classification.accuracy_reference)} → ${fmtNum(classification.accuracy_simulated)}`}
                sub={`accuracy drop (sim − ref) ${fmtNum(classification.accuracy_drop)}`}
              />
              <Stat
                label="Probability Δ mean / max"
                value={`${fmtNum(classification.mean_abs_probability_delta)} / ${fmtNum(classification.max_abs_probability_delta)}`}
                sub={`label distribution TV ${fmtNum(classification.label_distribution_tv)}`}
              />
              <Stat
                label="Calibration inputset"
                value={fmtNum(calibration.n_rows)}
                sub={`rows · fingerprint ${String(calibration.fingerprint ?? "—").slice(0, 16)}…`}
              />
            </div>
          )}

          <div
            className="row"
            style={{ marginTop: 12, alignItems: "flex-start", flexWrap: "wrap" }}
          >
            <div style={{ flex: "1 1 320px" }}>
              <strong>Limitations that travel with these numbers</strong>
              <ul className="step-list" style={{ marginTop: 4 }}>
                {(Array.isArray(report.limitations) ? report.limitations : []).map(
                  (item, index) => (
                    <li key={index}>{String(item)}</li>
                  ),
                )}
              </ul>
            </div>
            <div style={{ flex: "1 1 280px" }}>
              <strong>Not applicable by design</strong>
              <ul className="step-list" style={{ marginTop: 4 }}>
                {(Array.isArray(report.not_applicable) ? report.not_applicable : []).length ? (
                  (report.not_applicable as unknown[]).map((item, index) => (
                    <li key={index}>{String(item)}</li>
                  ))
                ) : (
                  <li>none</li>
                )}
              </ul>
            </div>
          </div>
        </div>
      )}
    </Card>
  );
}

function CompareCard({ task, versions }: { task: string; versions: BundleVersionEntry[] }) {
  const [versionA, setVersionA] = useState("");
  const [versionB, setVersionB] = useState("");
  const [partition, setPartition] = useState("test");
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    retry: false,
  });
  const partitions = describeQ.data?.partitions ?? [];
  const effectivePartition =
    partition && partitions.some((entry) => entry.name === partition)
      ? partition
      : partitions.some((entry) => entry.name === "test")
        ? "test"
        : partitions.some((entry) => entry.name === "train")
          ? "train"
          : (partitions[0]?.name ?? "test");
  const effectiveA =
    versionA && versions.some((entry) => entry.version === versionA)
      ? versionA
      : (versions[0]?.version ?? "");
  const effectiveB =
    versionB && versions.some((entry) => entry.version === versionB)
      ? versionB
      : (versions.find((entry) => entry.version !== effectiveA)?.version ?? effectiveA);

  const mutation = useMutation({
    mutationFn: () =>
      compareVersions(task, {
        version_a: effectiveA,
        version_b: effectiveB,
        partition: effectivePartition,
      }),
  });
  const data = mutation.data;
  const perVersion = asRecord(data?.versions);
  const a = asRecord(perVersion[effectiveA]);
  const b = asRecord(perVersion[effectiveB]);
  const metricsA = asRecord(a.metrics);
  const metricsB = asRecord(b.metrics);
  const circuitA = asRecord(a.circuit);
  const circuitB = asRecord(b.circuit);

  const rows: Array<[string, unknown, unknown]> = [
    ["accuracy_clear", metricsA.accuracy_clear, metricsB.accuracy_clear],
    ["accuracy_simulated", metricsA.accuracy_simulated, metricsB.accuracy_simulated],
    [
      "clear_vs_simulated_delta",
      metricsA.clear_vs_simulated_delta,
      metricsB.clear_vs_simulated_delta,
    ],
    ["label_agreement", metricsA.label_agreement, metricsB.label_agreement],
    ["max_integer_bit_width", circuitA.max_integer_bit_width, circuitB.max_integer_bit_width],
    [
      "programmable_bootstrap_count",
      circuitA.programmable_bootstrap_count,
      circuitB.programmable_bootstrap_count,
    ],
    ["n_bits", JSON.stringify(circuitA.n_bits), JSON.stringify(circuitB.n_bits)],
    ["ciphertext_format", circuitA.ciphertext_format, circuitB.ciphertext_format],
  ];

  return (
    <Card
      title="Paired model comparison"
      sub="Two registered versions on the same rows in the same order: predictive metrics and FHE circuit complexity side by side."
    >
      <div className="row" style={{ alignItems: "flex-end" }}>
        <div className="field" style={{ flex: "1 1 190px" }}>
          <label htmlFor="cp-a">Version A</label>
          <select
            id="cp-a"
            value={effectiveA}
            onChange={(event) => setVersionA(event.target.value)}
          >
            {versions.length === 0 && <option value="">— no bundles —</option>}
            {versions.map((entry) => (
              <option key={entry.version} value={entry.version}>
                {entry.version}
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "1 1 190px" }}>
          <label htmlFor="cp-b">Version B</label>
          <select
            id="cp-b"
            value={effectiveB}
            onChange={(event) => setVersionB(event.target.value)}
          >
            {versions.map((entry) => (
              <option key={entry.version} value={entry.version}>
                {entry.version}
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "0 1 160px" }}>
          <label htmlFor="cp-partition">Partition</label>
          <select
            id="cp-partition"
            value={effectivePartition}
            onChange={(event) => setPartition(event.target.value)}
          >
            {partitions.length === 0 && (
              <option value={effectivePartition}>{effectivePartition}</option>
            )}
            {partitions.map((entry) => (
              <option key={entry.name} value={entry.name}>
                {entry.name} ({fmtNum(entry.rows)} rows)
              </option>
            ))}
          </select>
        </div>
        <button
          type="button"
          className="btn primary"
          disabled={mutation.isPending || !effectiveA || !effectiveB}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Comparing (recompiles both)…" : "Compare versions"}
        </button>
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && (
        <Loading label="Recompiling both bundles and scoring identical rows…" />
      )}

      {data && (
        <div style={{ marginTop: 12 }}>
          <div className="grid cols-3" style={{ marginBottom: 10 }}>
            <Stat
              label="Rows compared"
              value={fmtNum(data.rows)}
              sub={`partition ${String(data.partition ?? "—")}`}
            />
            <Stat
              label="Decision agreement A↔B"
              value={fmtPct(data.decision_agreement_between_versions)}
              sub="clear predictions identical on these rows"
            />
            <Stat
              label="Simulated accuracy Δ (B − A)"
              value={fmtNum(data.accuracy_delta_b)}
              sub="positive means B scored higher in simulation"
            />
          </div>
          <Table<Array<[string, unknown, unknown]>[number]>
            columns={["Metric", `A · ${effectiveA}`, `B · ${effectiveB}`]}
            rows={rows}
            keyOf={(row) => row[0]}
            render={(row) => [
              <td key="m" className="mono-cell">
                {row[0]}
              </td>,
              <td key="a">{row[1] === null || row[1] === undefined ? "—" : String(row[1])}</td>,
              <td key="b">{row[2] === null || row[2] === undefined ? "—" : String(row[2])}</td>,
            ]}
          />
          <div className="hint">{String(data.note ?? "")}</div>
          {data.circuit_provenance ? (
            <details className="inspector" style={{ marginTop: 8 }}>
              <summary>Circuit provenance (recompiled per request)</summary>
              <pre className="report-preview">
                {JSON.stringify(data.circuit_provenance, null, 2)}
              </pre>
            </details>
          ) : null}
        </div>
      )}
    </Card>
  );
}

function NestedCvCard({ task }: { task: string }) {
  const [estimator, setEstimator] = useState("LogisticRegression");
  const [partition, setPartition] = useState("train");
  const [outer, setOuter] = useState(3);
  const [inner, setInner] = useState(3);
  const [nBitsMin, setNBitsMin] = useState(2);
  const [nBitsMax, setNBitsMax] = useState(4);
  const [calibrationFraction, setCalibrationFraction] = useState(0.25);
  const [seed, setSeed] = useState(0);
  const [scoring, setScoring] = useState("");

  const catalogQ = useQuery({
    queryKey: ["experiment-catalog"],
    queryFn: () => catalog(),
    retry: false,
  });
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    retry: false,
  });
  const estimators = catalogQ.data?.estimators ?? [];
  const partitions = describeQ.data?.partitions ?? [];
  const effectiveEstimator =
    estimator && estimators.some((entry) => entry.name === estimator)
      ? estimator
      : (estimators[0]?.name ?? "LogisticRegression");
  const effectivePartition =
    partition && partitions.some((entry) => entry.name === partition)
      ? partition
      : partitions.some((entry) => entry.name === "train")
        ? "train"
        : (partitions[0]?.name ?? "train");

  const mutation = useMutation({
    mutationFn: () => {
      const fheSearchSpace: FHESearchSpace = { n_bits_min: nBitsMin, n_bits_max: nBitsMax };
      const body: NestedCVRequest = {
        estimator: effectiveEstimator,
        fhe_search_space: fheSearchSpace,
        outer_splits: outer,
        inner_splits: inner,
        scoring: scoring.trim() || null,
        partition: effectivePartition,
        calibration_fraction: calibrationFraction,
        random_state: seed,
      };
      return nestedCv(task, body);
    },
  });
  const result = mutation.data;
  const nested = asRecord(result?.nested_cv);

  return (
    <Card
      title="Nested cross-validation"
      sub="Outer score of the whole procedure — fit, compile, simulate — with hyperparameter selection inside each outer fold."
    >
      <div className="row">
        <div className="field" style={{ flex: "1 1 200px" }}>
          <label htmlFor="nc-estimator">Estimator</label>
          <select
            id="nc-estimator"
            value={effectiveEstimator}
            onChange={(event) => setEstimator(event.target.value)}
          >
            {estimators.length === 0 && (
              <option value="LogisticRegression">LogisticRegression</option>
            )}
            {estimators.map((entry: CatalogEstimator) => (
              <option key={entry.name} value={entry.name}>
                {entry.name}
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "0 1 160px" }}>
          <label htmlFor="nc-partition">Partition</label>
          <select
            id="nc-partition"
            value={effectivePartition}
            onChange={(event) => setPartition(event.target.value)}
          >
            {partitions.length === 0 && (
              <option value={effectivePartition}>{effectivePartition}</option>
            )}
            {partitions.map((entry) => (
              <option key={entry.name} value={entry.name}>
                {entry.name} ({fmtNum(entry.rows)} rows)
              </option>
            ))}
          </select>
        </div>
        <div className="field" style={{ flex: "0 0 110px" }}>
          <label htmlFor="nc-outer">outer_splits</label>
          <input
            id="nc-outer"
            type="number"
            min={2}
            max={10}
            value={outer}
            onChange={(event) => setOuter(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 110px" }}>
          <label htmlFor="nc-inner">inner_splits</label>
          <input
            id="nc-inner"
            type="number"
            min={2}
            max={10}
            value={inner}
            onChange={(event) => setInner(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 100px" }}>
          <label htmlFor="nc-bits-min">n_bits min</label>
          <input
            id="nc-bits-min"
            type="number"
            min={2}
            max={8}
            value={nBitsMin}
            onChange={(event) => setNBitsMin(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 100px" }}>
          <label htmlFor="nc-bits-max">n_bits max</label>
          <input
            id="nc-bits-max"
            type="number"
            min={2}
            max={8}
            value={nBitsMax}
            onChange={(event) => setNBitsMax(Number(event.target.value))}
          />
        </div>
      </div>
      <div className="row">
        <div className="field" style={{ flex: "0 0 150px" }}>
          <label htmlFor="nc-cal">calibration_fraction</label>
          <input
            id="nc-cal"
            type="number"
            min={0.05}
            max={0.95}
            step={0.05}
            value={calibrationFraction}
            onChange={(event) => setCalibrationFraction(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 130px" }}>
          <label htmlFor="nc-seed">random_state</label>
          <input
            id="nc-seed"
            type="number"
            value={seed}
            onChange={(event) => setSeed(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 1 190px" }}>
          <label htmlFor="nc-scoring">scoring (blank = accuracy/r2)</label>
          <input
            id="nc-scoring"
            value={scoring}
            onChange={(event) => setScoring(event.target.value)}
            placeholder="e.g. f1 or neg_mean_squared_error"
          />
        </div>
        <button
          type="button"
          className="btn primary"
          style={{ alignSelf: "flex-end" }}
          disabled={mutation.isPending}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Compiling folds (may take minutes)…" : "Run nested CV"}
        </button>
      </div>
      <div className="hint">
        Synchronous endpoint POST /api/evaluation/&#123;task&#125;/nested-cv runs in a child
        process; every inner candidate, inner refit and outer refit compiles a circuit. Start
        with 2×2 and one n_bits value before raising the budget.
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && <Loading label="Running nested cross-validation…" />}
      {result && (
        <div style={{ marginTop: 10 }}>
          {result.note ? (
            <div className="warn-note" style={{ marginBottom: 8 }}>
              {String(result.note)}
            </div>
          ) : null}
          <SummarizeNestedCv nested={nested} />
        </div>
      )}
    </Card>
  );
}

export default function Evaluation() {
  const { task } = useTask();
  const [metric, setMetric] = useState("simulated");

  const bundlesQ = useQuery({
    queryKey: ["bundles", task],
    queryFn: () => listBundles(task),
    enabled: !!task,
    retry: false,
  });
  const versions = bundlesQ.data?.versions ?? [];
  const chartData = versions
    .map((entry) => ({
      name: entry.version,
      value: metricValue(entry, metric),
    }))
    .filter((row): row is { name: string; value: number } => row.value !== null);

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Evaluation</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to evaluate its bundles in simulation."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Evaluation</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Diagnostics for registered FHE bundles. Every diagnostic recompiles the recorded
          quantised model in a child process (a compiled circuit cannot be pickled) and reports{" "}
          <span className="mono-cell">circuit_provenance.recompiled: true</span>.
        </p>
      </div>

      <div className="warn-note" role="note">
        <strong>
          Evaluations execute via Concrete ML Simulation (fhe=&quot;simulate&quot;) to reflect
          quantization and PBS noise.
        </strong>{" "}
        Nothing here is an encrypted-execution claim; encrypted verification belongs to the
        release gates.
      </div>

      <Card
        title="Metric comparison across bundle versions"
        sub="Manifest metrics recorded at compile time for each registered version (mode labelled per row); switch metric with the tabs."
      >
        {bundlesQ.isLoading && <Loading label="Loading bundles…" />}
        {bundlesQ.isError && <ErrorNote error={bundlesQ.error} />}
        <Tabs tabs={METRIC_TABS} active={metric} onChange={setMetric} />
        {chartData.length === 0 ? (
          <div className="muted">
            No registered bundle carries this metric yet. Compile a bundle on Model Bundles
            first.
          </div>
        ) : (
          <>
            <div style={{ width: "100%", height: 260 }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart data={chartData} margin={{ top: 10, right: 20, bottom: 56, left: 8 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis
                    dataKey="name"
                    stroke="var(--muted)"
                    tick={{ fontSize: 10 }}
                    angle={-18}
                    textAnchor="end"
                    height={52}
                    interval={0}
                  />
                  <YAxis stroke="var(--muted)" tick={{ fontSize: 11 }} />
                  <Tooltip
                    contentStyle={{
                      background: "var(--panel)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="value" fill="var(--accent)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
            <Table<BundleVersionEntry>
              columns={[
                "Version",
                "State",
                "Metrics mode",
                "Clear",
                "Simulated",
                "Δ clear→sim",
                "Max bit-width",
                "PBS",
              ]}
              rows={[...versions].sort(
                (left, right) =>
                  (metricValue(right, metric) ?? -Infinity) -
                  (metricValue(left, metric) ?? -Infinity),
              )}
              keyOf={(entry) => entry.version}
              render={(entry) => [
                <td key="v" className="mono-cell">
                  {entry.version}
                </td>,
                <td key="s">{String(entry.state ?? "—")}</td>,
                <td key="m">{String(asRecord(entry.metrics).metrics_mode ?? "—")}</td>,
                <td key="c">{fmtNum(asRecord(entry.metrics).accuracy_clear)}</td>,
                <td key="sim">{fmtNum(asRecord(entry.metrics).accuracy_simulated)}</td>,
                <td key="d">
                  {fmtNum(
                    typeof asRecord(entry.metrics).accuracy_simulated === "number" &&
                      typeof asRecord(entry.metrics).accuracy_clear === "number"
                      ? (asRecord(entry.metrics).accuracy_simulated as number) -
                          (asRecord(entry.metrics).accuracy_clear as number)
                      : null,
                  )}
                </td>,
                <td key="b">{fmtNum(asRecord(entry.fhe).max_integer_bit_width)}</td>,
                <td key="p">{fmtNum(asRecord(entry.fhe).programmable_bootstrap_count)}</td>,
              ]}
            />
          </>
        )}
        <div className="hint">
          These are the manifest&apos;s recorded numbers, not a fresh evaluation. Use the fidelity
          or paired cards below to re-score on a partition now.
        </div>
      </Card>

      <FidelityCard task={task} versions={versions} />
      <CompareCard task={task} versions={versions} />
      <NestedCvCard task={task} />
    </div>
  );
}

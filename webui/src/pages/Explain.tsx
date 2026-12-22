/**
 * P4.2 — Explainability over the simulated circuit.
 *
 * Every chart and table on this page is computed against
 * `SplitFHEPipeline.predict_simulate()` (fhe="simulate"), never the unquantised float model.
 * Each diagnostic endpoint recompiles the recorded quantised model in a child process and
 * reports `circuit_provenance.recompiled: true`; live row-level explanations are excluded
 * from the serving runtime by design.
 *
 * Sections: global permutation importance + PDP + ALE, SALib sensitivity (Sobol / Morris /
 * local δ), and the asynchronous explainability report generator (Markdown / JSON / LaTeX /
 * PDF / ZIP).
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
  createExplainReport,
  describeTask,
  downloadReportFile,
  globalExplanations,
  listBundles,
  reportStatus,
  sensitivity,
} from "../api";
import type {
  BundleVersionEntry,
  ExplainReportRequest,
  GlobalExplainRequest,
  ReportFilename,
  SensitivityRequest,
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
  downloadBlob,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function splitFeatures(text: string): string[] | null {
  const parts = text
    .split(/[,\s]+/)
    .map((part) => part.trim())
    .filter(Boolean);
  return parts.length ? parts : null;
}

function ProvenanceNote({ provenance }: { provenance: unknown }) {
  const record = asRecord(provenance);
  if (Object.keys(record).length === 0) return null;
  return (
    <div className="warn-note" style={{ marginBottom: 10 }}>
      Circuit provenance: recompiled = {String(record.recompiled ?? "—")}
      {record.partition ? ` on partition ${String(record.partition)}` : ""}. This is a new compile
      of the recorded quantised model, not the shipped machine code.
    </div>
  );
}

function CurvesGrid({
  curves,
  kind,
}: {
  curves: Record<string, unknown>;
  kind: "pdp" | "ale";
}) {
  const entries = Object.entries(curves);
  if (!entries.length) return <div className="muted">No {kind.toUpperCase()} curves returned.</div>;
  return (
    <div className="grid cols-2" style={{ alignItems: "start" }}>
      {entries.map(([name, raw]) => {
        const curve = asRecord(raw);
        const grid = Array.isArray(curve.grid) ? curve.grid : [];
        const values = Array.isArray(kind === "pdp" ? curve.average : curve.ale)
          ? ((kind === "pdp" ? curve.average : curve.ale) as unknown[])
          : [];
        const data = grid.map((x, index) => ({
          x: Number(x),
          y: Number(values[index]),
        }));
        return (
          <Card
            key={`${kind}-${name}`}
            title={`${kind === "pdp" ? "PDP" : "ALE"} — ${String(curve.feature ?? name)}`}
            sub={`${String(curve.response ?? "—")} · mode ${String(curve.mode ?? "—")}`}
          >
            {data.length > 0 ? (
              <div style={{ width: "100%", height: 210 }}>
                <ResponsiveContainer width="100%" height="100%">
                  <LineChart data={data} margin={{ top: 8, right: 16, bottom: 18, left: 4 }}>
                    <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                    <XAxis
                      dataKey="x"
                      type="number"
                      domain={["auto", "auto"]}
                      stroke="var(--muted)"
                      tick={{ fontSize: 10 }}
                    />
                    <YAxis stroke="var(--muted)" tick={{ fontSize: 10 }} domain={["auto", "auto"]} />
                    <Tooltip
                      contentStyle={{
                        background: "var(--panel)",
                        border: "1px solid var(--border)",
                        borderRadius: 8,
                        fontSize: 12,
                      }}
                    />
                    <Line
                      type="monotone"
                      dataKey="y"
                      stroke={kind === "pdp" ? "var(--good)" : "var(--accent)"}
                      strokeWidth={2}
                      dot={false}
                    />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            ) : (
              <div className="muted">No populated grid points.</div>
            )}
            {kind === "ale" && Array.isArray(curve.counts) ? (
              <div className="hint">
                {curve.counts.length} bin counts · min {fmtNum(Math.min(...(curve.counts as number[])))} ·
                max {fmtNum(Math.max(...(curve.counts as number[])))}
              </div>
            ) : null}
          </Card>
        );
      })}
    </div>
  );
}

function GlobalCard({
  task,
  version,
  partition,
}: {
  task: string;
  version: string;
  partition: string;
}) {
  const [nRepeats, setNRepeats] = useState(5);
  const [maxRows, setMaxRows] = useState(300);
  const [gridResolution, setGridResolution] = useState(25);
  const [bins, setBins] = useState(20);
  const [pdpText, setPdpText] = useState("");
  const [aleText, setAleText] = useState("");

  const mutation = useMutation({
    mutationFn: () => {
      const body: GlobalExplainRequest = {
        partition,
        n_repeats: nRepeats,
        features: null,
        pdp_features: splitFeatures(pdpText),
        ale_features: splitFeatures(aleText),
        grid_resolution: gridResolution,
        bins,
        max_rows: maxRows,
      };
      return globalExplanations(task, version, body);
    },
  });
  const data = mutation.data;
  const importance = asRecord(data?.importance);
  const rows = Array.isArray(importance.rows)
    ? (importance.rows as Array<Record<string, unknown>>)
    : [];
  const chartData = rows.map((row) => ({
    feature: String(row.feature ?? "—"),
    importance: Number(row.importance_mean ?? 0),
    std: Number(row.importance_std ?? 0),
  }));
  const pdp = asRecord(data?.partial_dependence);
  const ale = asRecord(data?.ale);

  return (
    <Card
      title="Global explanations"
      sub="Permutation importance, partial dependence and accumulated local effects computed against SplitFHEPipeline.predict_simulate()."
    >
      <div className="row">
        <div className="field" style={{ flex: "0 0 110px" }}>
          <label htmlFor="g-repeats">n_repeats</label>
          <input
            id="g-repeats"
            type="number"
            min={1}
            max={30}
            value={nRepeats}
            onChange={(event) => setNRepeats(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="g-rows">max_rows</label>
          <input
            id="g-rows"
            type="number"
            min={10}
            max={5000}
            value={maxRows}
            onChange={(event) => setMaxRows(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 130px" }}>
          <label htmlFor="g-grid">PDP grid_resolution</label>
          <input
            id="g-grid"
            type="number"
            min={2}
            max={100}
            value={gridResolution}
            onChange={(event) => setGridResolution(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 100px" }}>
          <label htmlFor="g-bins">ALE bins</label>
          <input
            id="g-bins"
            type="number"
            min={2}
            max={100}
            value={bins}
            onChange={(event) => setBins(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "1 1 140px" }}>
          <label htmlFor="g-pdp-features">PDP features (blank = top 2)</label>
          <input
            id="g-pdp-features"
            value={pdpText}
            onChange={(event) => setPdpText(event.target.value)}
            placeholder="e.g. f0, f1"
          />
        </div>
        <div className="field" style={{ flex: "1 1 140px" }}>
          <label htmlFor="g-ale-features">ALE features (blank = same)</label>
          <input
            id="g-ale-features"
            value={aleText}
            onChange={(event) => setAleText(event.target.value)}
            placeholder="e.g. f0"
          />
        </div>
        <button
          type="button"
          className="btn primary"
          style={{ alignSelf: "flex-end" }}
          disabled={mutation.isPending || !version}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Replaying circuit…" : "Run global explanations"}
        </button>
      </div>
      <div className="hint">
        Expense is driven by the number of simulated calls, not model size (e.g. a 25-point PDP
        over 120 rows was measured at ~11 s on this stack). Each request recompiles the bundle in
        a child process.
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && (
        <Loading label="Running permutation importance, PDP and ALE over fhe='simulate'…" />
      )}

      {data && (
        <div style={{ marginTop: 12 }}>
          <ProvenanceNote provenance={data.circuit_provenance} />
          <div className="grid cols-4" style={{ marginBottom: 10 }}>
            <Stat
              label="Baseline score"
              value={fmtNum(importance.baseline_score)}
              sub={`${String(importance.scoring ?? "—")} · mode ${String(importance.mode ?? "—")}`}
            />
            <Stat
              label="Reference rows"
              value={fmtNum(importance.n_rows)}
              sub={`${fmtNum(importance.n_repeats)} repeats · partition ${String(data.partition ?? "—")}`}
            />
            <Stat
              label="Features ranked"
              value={fmtNum(rows.length)}
              sub={`task ${String(importance.task ?? "—")}`}
            />
            <Stat
              label="Output mode"
              value={String(data.mode ?? "simulate")}
              sub="every number is fhe='simulate'"
            />
          </div>

          <h3 style={{ fontSize: 14 }}>Permutation importance</h3>
          {chartData.length > 0 ? (
            <div style={{ width: "100%", height: Math.max(160, chartData.length * 34 + 40) }}>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, bottom: 4, left: 10 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis type="number" stroke="var(--muted)" tick={{ fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="feature"
                    stroke="var(--muted)"
                    tick={{ fontSize: 11 }}
                    width={70}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--panel)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="importance" fill="var(--accent)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : (
            <div className="muted">No importance rows returned.</div>
          )}
          <Table<Record<string, unknown>>
            columns={["Feature", "Importance (mean)", "Std", "Samples"]}
            rows={rows}
            keyOf={(row) => String(row.feature ?? "—")}
            render={(row) => [
              <td key="f" className="mono-cell">
                {String(row.feature ?? "—")}
              </td>,
              <td key="m">{fmtNum(row.importance_mean)}</td>,
              <td key="s">{fmtNum(row.importance_std)}</td>,
              <td key="n">
                {Array.isArray(row.importance_samples)
                  ? (row.importance_samples as unknown[]).map((value, index) => (
                      <span key={index} className="mono-cell" style={{ marginRight: 5 }}>
                        {fmtNum(value, 3)}
                      </span>
                    ))
                  : "—"}
              </td>,
            ]}
          />

          <h3 style={{ fontSize: 14, marginTop: 12 }}>Partial dependence (PDP)</h3>
          <CurvesGrid curves={pdp} kind="pdp" />

          <h3 style={{ fontSize: 14, marginTop: 12 }}>Accumulated local effects (ALE)</h3>
          <CurvesGrid curves={ale} kind="ale" />

          {data.note ? <div className="hint">{String(data.note)}</div> : null}
        </div>
      )}
    </Card>
  );
}

function SensitivityCard({
  task,
  version,
  partition,
}: {
  task: string;
  version: string;
  partition: string;
}) {
  const [method, setMethod] = useState<"sobol" | "morris" | "delta">("sobol");
  const [samples, setSamples] = useState(64);
  const [maxRows, setMaxRows] = useState(300);
  const [featuresText, setFeaturesText] = useState("");

  const mutation = useMutation({
    mutationFn: () => {
      const body: SensitivityRequest = {
        partition,
        method,
        samples,
        max_rows: maxRows,
        features: splitFeatures(featuresText),
      };
      return sensitivity(task, version, body);
    },
  });
  const data = mutation.data;
  const result = asRecord(data?.sensitivity);
  const indices = asRecord(result.indices);
  const names = Array.isArray(result.names) ? result.names.map((name) => String(name)) : [];
  const columns = Object.keys(indices);
  const firstKey = columns[0];
  const firstValues = firstKey && Array.isArray(indices[firstKey])
    ? (indices[firstKey] as unknown[])
    : [];
  const chartData = names.map((name, index) => ({
    name,
    value: Number(firstValues[index] ?? 0),
  }));

  return (
    <Card
      title="Global sensitivity (SALib / local δ)"
      sub="Sobol, Morris and moment-independent δ indices of the simulated circuit response; sampling stays inside the observed feature range so quantised inputs do not overflow."
    >
      <div className="row">
        <div className="field" style={{ flex: "0 1 150px" }}>
          <label htmlFor="se-method">method</label>
          <select
            id="se-method"
            value={method}
            onChange={(event) => setMethod(event.target.value as "sobol" | "morris" | "delta")}
          >
            <option value="sobol">sobol</option>
            <option value="morris">morris</option>
            <option value="delta">delta</option>
          </select>
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="se-samples">samples</label>
          <input
            id="se-samples"
            type="number"
            min={8}
            max={2048}
            value={samples}
            onChange={(event) => setSamples(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="se-rows">max_rows</label>
          <input
            id="se-rows"
            type="number"
            min={10}
            max={5000}
            value={maxRows}
            onChange={(event) => setMaxRows(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "1 1 160px" }}>
          <label htmlFor="se-features">features (blank = all)</label>
          <input
            id="se-features"
            value={featuresText}
            onChange={(event) => setFeaturesText(event.target.value)}
            placeholder="e.g. f0,f1"
          />
        </div>
        <button
          type="button"
          className="btn primary"
          style={{ alignSelf: "flex-end" }}
          disabled={mutation.isPending || !version}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Sampling circuit…" : "Run sensitivity"}
        </button>
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && <Loading label="Evaluating SALib samples on fhe='simulate'…" />}

      {data && (
        <div style={{ marginTop: 12 }}>
          <ProvenanceNote provenance={data.circuit_provenance} />
          <div className="grid cols-4" style={{ marginBottom: 10 }}>
            <Stat label="Method" value={String(result.method ?? "—")} sub={`mode ${String(result.mode ?? "—")}`} />
            <Stat
              label="Response"
              value={String(result.response ?? "—")}
              sub={`${fmtNum(result.n_evaluations)} simulated evaluations`}
            />
            <Stat label="Features" value={fmtNum(names.length)} sub={`partition ${String(data.partition ?? "—")}`} />
            <Stat
              label="Index columns"
              value={columns.join(", ") || "—"}
              sub="per-feature values below"
            />
          </div>

          {chartData.length > 0 && firstKey ? (
            <div
              style={{ width: "100%", height: Math.max(160, chartData.length * 38 + 60) }}
            >
              <div className="hint" style={{ marginBottom: 4 }}>
                Bar chart shows <span className="mono-cell">{firstKey}</span> for each feature.
              </div>
              <ResponsiveContainer width="100%" height="100%">
                <BarChart
                  data={chartData}
                  layout="vertical"
                  margin={{ top: 4, right: 20, bottom: 4, left: 10 }}
                >
                  <CartesianGrid strokeDasharray="3 3" stroke="var(--border)" />
                  <XAxis type="number" stroke="var(--muted)" tick={{ fontSize: 10 }} />
                  <YAxis
                    type="category"
                    dataKey="name"
                    stroke="var(--muted)"
                    tick={{ fontSize: 11 }}
                    width={70}
                  />
                  <Tooltip
                    contentStyle={{
                      background: "var(--panel)",
                      border: "1px solid var(--border)",
                      borderRadius: 8,
                      fontSize: 12,
                    }}
                  />
                  <Bar dataKey="value" fill="var(--good)" />
                </BarChart>
              </ResponsiveContainer>
            </div>
          ) : null}

          <Table<{ name: string; values: unknown[] }>
            columns={["Feature", ...columns]}
            rows={names.map((name, index) => ({
              name,
              values: columns.map((key) =>
                Array.isArray(indices[key]) ? (indices[key] as unknown[])[index] : null,
              ),
            }))}
            keyOf={(row) => row.name}
            render={(row) => [
              <td key="n" className="mono-cell">
                {row.name}
              </td>,
              ...row.values.map((value, index) => (
                <td key={columns[index]}>{fmtNum(value)}</td>
              )),
            ]}
          />
          {Array.isArray(result.notes) && (result.notes as unknown[]).length > 0 && (
            <ul className="step-list" style={{ marginTop: 8 }}>
              {(result.notes as unknown[]).map((note, index) => (
                <li key={index}>{String(note)}</li>
              ))}
            </ul>
          )}
        </div>
      )}
    </Card>
  );
}

function ReportCard({
  task,
  version,
  partition,
}: {
  task: string;
  version: string;
  partition: string;
}) {
  const [title, setTitle] = useState("HESurrogate explainability report");
  const [importance, setImportance] = useState(true);
  const [sensitivityMethod, setSensitivityMethod] = useState<
    "off" | "sobol" | "morris" | "delta"
  >("off");
  const [pdpText, setPdpText] = useState("");
  const [aleText, setAleText] = useState("");
  const [pdpGrid, setPdpGrid] = useState(25);
  const [bins, setBins] = useState(20);
  const [localRows, setLocalRows] = useState(1);
  const [sensitivitySamples, setSensitivitySamples] = useState(128);
  const [maxRows, setMaxRows] = useState(300);
  const [pdf, setPdf] = useState(false);
  const [jobId, setJobId] = useState<string | null>(null);
  const [downloadError, setDownloadError] = useState<string | null>(null);

  const mutation = useMutation({
    mutationFn: () => {
      const body: ExplainReportRequest = {
        version,
        partition,
        title,
        importance,
        pdp_features: splitFeatures(pdpText),
        ale_features: splitFeatures(aleText),
        pdp_grid: pdpGrid,
        bins,
        local_rows: localRows,
        sensitivity: sensitivityMethod,
        sensitivity_samples: sensitivitySamples,
        max_rows: maxRows,
        pdf,
      };
      return createExplainReport(task, body);
    },
    onSuccess: (submission) => {
      setJobId(submission.job_id);
      setDownloadError(null);
    },
  });

  const statusQ = useQuery({
    queryKey: ["report-status", task, jobId],
    queryFn: () => reportStatus(task, jobId as string),
    enabled: !!jobId,
    retry: false,
    refetchInterval: (query) => {
      const status = (query.state.data as { status?: string } | undefined)?.status;
      return status && TERMINAL.has(status) ? false : 1500;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
  const status = statusQ.data;
  const completed = status?.status === "completed";
  const result = asRecord(status?.result);

  const previewQ = useQuery({
    queryKey: ["report-preview", task, jobId],
    queryFn: async () => {
      const response = await downloadReportFile(task, jobId as string, "report.md");
      return response.blob.text();
    },
    enabled: !!jobId && completed,
    retry: false,
  });

  const download = async (filename: ReportFilename) => {
    if (!jobId) return;
    setDownloadError(null);
    try {
      const response = await downloadReportFile(task, jobId, filename);
      downloadBlob(filename, response.blob);
    } catch (error) {
      setDownloadError(error instanceof Error ? error.message : String(error));
    }
  };

  const files: ReportFilename[] = pdf
    ? ["report.md", "results.json", "report.tex", "report.zip", "report.pdf"]
    : ["report.md", "results.json", "report.tex", "report.zip"];

  return (
    <Card
      title="Explainability report generator"
      sub="Asynchronous report job over the simulated circuit. The report carries an FHE configuration section (n_bits, p_error) and states its simulation scope and limitations."
    >
      <div className="row">
        <div className="field" style={{ flex: "1 1 240px" }}>
          <label htmlFor="rp-title">Title</label>
          <input id="rp-title" value={title} onChange={(event) => setTitle(event.target.value)} />
        </div>
        <div className="field" style={{ flex: "0 1 160px" }}>
          <label htmlFor="rp-sensitivity">sensitivity</label>
          <select
            id="rp-sensitivity"
            value={sensitivityMethod}
            onChange={(event) =>
              setSensitivityMethod(
                event.target.value as "off" | "sobol" | "morris" | "delta",
              )
            }
          >
            <option value="off">off</option>
            <option value="sobol">sobol</option>
            <option value="morris">morris</option>
            <option value="delta">delta</option>
          </select>
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="rp-pdp-grid">pdp_grid</label>
          <input
            id="rp-pdp-grid"
            type="number"
            min={2}
            max={100}
            value={pdpGrid}
            onChange={(event) => setPdpGrid(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 100px" }}>
          <label htmlFor="rp-bins">bins</label>
          <input
            id="rp-bins"
            type="number"
            min={2}
            max={100}
            value={bins}
            onChange={(event) => setBins(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 110px" }}>
          <label htmlFor="rp-local">local_rows</label>
          <input
            id="rp-local"
            type="number"
            min={0}
            max={20}
            value={localRows}
            onChange={(event) => setLocalRows(Number(event.target.value))}
          />
        </div>
      </div>
      <div className="row">
        <div className="field" style={{ flex: "0 0 150px" }}>
          <label htmlFor="rp-sens-samples">sensitivity_samples</label>
          <input
            id="rp-sens-samples"
            type="number"
            min={8}
            max={2048}
            value={sensitivitySamples}
            onChange={(event) => setSensitivitySamples(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "0 0 120px" }}>
          <label htmlFor="rp-max-rows">max_rows</label>
          <input
            id="rp-max-rows"
            type="number"
            min={10}
            max={5000}
            value={maxRows}
            onChange={(event) => setMaxRows(Number(event.target.value))}
          />
        </div>
        <div className="field" style={{ flex: "1 1 140px" }}>
          <label htmlFor="rp-pdp-features">pdp_features</label>
          <input
            id="rp-pdp-features"
            value={pdpText}
            onChange={(event) => setPdpText(event.target.value)}
            placeholder="blank = auto"
          />
        </div>
        <div className="field" style={{ flex: "1 1 140px" }}>
          <label htmlFor="rp-ale-features">ale_features</label>
          <input
            id="rp-ale-features"
            value={aleText}
            onChange={(event) => setAleText(event.target.value)}
            placeholder="blank = auto"
          />
        </div>
        <label className="radio-row" style={{ margin: 0, alignSelf: "flex-end" }}>
          <input
            type="checkbox"
            checked={importance}
            onChange={(event) => setImportance(event.target.checked)}
          />
          importance
        </label>
        <label className="radio-row" style={{ margin: 0, alignSelf: "flex-end" }}>
          <input type="checkbox" checked={pdf} onChange={(event) => setPdf(event.target.checked)} />
          PDF (LuaLaTeX; may be unavailable in the image)
        </label>
        <button
          type="button"
          className="btn primary"
          style={{ alignSelf: "flex-end" }}
          disabled={mutation.isPending || !version}
          onClick={() => mutation.mutate()}
        >
          {mutation.isPending ? "Submitting report…" : "Generate report"}
        </button>
      </div>
      {mutation.isError && <ErrorNote error={mutation.error} />}
      {jobId && statusQ.data && (
        <div className="card" style={{ padding: 12, marginTop: 10 }}>
          <div className="row" style={{ alignItems: "center" }}>
            <span className="muted">Report job</span>
            <span className="mono-cell">{jobId}</span>
            <StatusBadge status={status?.status ?? "queued"} />
            {status?.error && <span className="badge err">{status.error}</span>}
          </div>
          {!completed && !TERMINAL.has(status?.status ?? "") && (
            <Loading label="Generating report (dominated by simulated calls)…" />
          )}
          {completed && (
            <>
              <div className="ok-text" style={{ marginTop: 8 }}>
                Report generated · mode {String(result.mode ?? "simulate")} · version{" "}
                {String(result.version ?? version)} · {String(result.partition ?? partition)}
              </div>
              {Array.isArray(result.limitations) && (result.limitations as unknown[]).length > 0 && (
                <details className="inspector" style={{ marginTop: 6 }}>
                  <summary>Limitations recorded in the report</summary>
                  <ul className="step-list">
                    {(result.limitations as unknown[]).map((item, index) => (
                      <li key={index}>{String(item)}</li>
                    ))}
                  </ul>
                </details>
              )}
              <div className="row" style={{ marginTop: 8, flexWrap: "wrap" }}>
                {files.map((filename) => (
                  <button
                    key={filename}
                    type="button"
                    className="btn small"
                    onClick={() => void download(filename)}
                  >
                    Download {filename}
                  </button>
                ))}
              </div>
              {downloadError && <ErrorNote error={downloadError} />}
              {previewQ.isError && (
                <div className="hint">Report preview unavailable: {String(previewQ.error)}</div>
              )}
              {previewQ.data && (
                <details className="inspector" style={{ marginTop: 10 }}>
                  <summary>Preview report.md</summary>
                  <pre className="report-preview">{previewQ.data}</pre>
                </details>
              )}
            </>
          )}
        </div>
      )}
    </Card>
  );
}

export default function Explain() {
  const { task } = useTask();
  const [version, setVersion] = useState("");
  const [partition, setPartition] = useState("test");

  const bundlesQ = useQuery({
    queryKey: ["bundles", task],
    queryFn: () => listBundles(task),
    enabled: !!task,
    retry: false,
  });
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const versions: BundleVersionEntry[] = bundlesQ.data?.versions ?? [];
  const partitions = describeQ.data?.partitions ?? [];
  const effectiveVersion =
    version && versions.some((entry) => entry.version === version)
      ? version
      : (versions[0]?.version ?? "");
  const effectivePartition =
    partition && partitions.some((entry) => entry.name === partition)
      ? partition
      : partitions.some((entry) => entry.name === "test")
        ? "test"
        : partitions.some((entry) => entry.name === "train")
          ? "train"
          : (partitions[0]?.name ?? "test");

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Explain</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to explain its simulated FHE bundles."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Explain</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Global explanations, sensitivity indices and report generation computed against{" "}
          <span className="mono-cell">SplitFHEPipeline.predict_simulate()</span>. Every request
          recompiles the bundle&apos;s recorded quantised model in a child process and reports{" "}
          <span className="mono-cell">circuit_provenance.recompiled: true</span>.
        </p>
      </div>

      <div className="warn-note" role="note">
        All charts describe the <strong>simulated</strong> circuit (fhe=&quot;simulate&quot;) on
        raw client features, not the unquantised float model and not an encrypted execution.
        Importance is a property of this circuit on this reference set, not a causal effect.
      </div>

      <Card title="Working set" sub="Bundle version and partition used by every card below.">
        {bundlesQ.isLoading && <Loading label="Loading bundles…" />}
        {bundlesQ.isError && <ErrorNote error={bundlesQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 260px" }}>
            <label htmlFor="ex-version">Bundle version</label>
            <select
              id="ex-version"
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
          <div className="field" style={{ flex: "0 1 200px" }}>
            <label htmlFor="ex-partition">Partition</label>
            <select
              id="ex-partition"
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
        </div>
        {versions.length === 0 && !bundlesQ.isLoading && (
          <div className="muted">
            No registered bundles yet: compile one on Model Bundles before running explanations.
          </div>
        )}
      </Card>

      <GlobalCard task={task} version={effectiveVersion} partition={effectivePartition} />
      <SensitivityCard task={task} version={effectiveVersion} partition={effectivePartition} />
      <ReportCard task={task} version={effectiveVersion} partition={effectivePartition} />
    </div>
  );
}

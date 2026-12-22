/**
 * P1.3 — Data Preprocessing.
 *
 * Six URL-synced tabs (`?tab=overview|distributions|relationships|quality|stability|transform`),
 * mounting only the active tab. EDA, drift and transforms are plaintext client-side work:
 * transforms materialise new immutable partitions and never rewrite their source.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { useSearchParams } from "react-router-dom";

import {
  clipOutliers,
  deduplicatePartition,
  describeTask,
  duplicateAnalysis,
  edaReportArchive,
  edaReportMarkdown,
  encodingPreview,
  imputePartition,
  partitionDrift,
  taskEDA,
} from "../api";
import type { PartitionInfo, TransformRequest } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  Stat,
  Table,
  Tabs,
  downloadBlob,
  fmtNum,
  fmtSci,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TABS = [
  { id: "overview", label: "Overview" },
  { id: "distributions", label: "Distributions" },
  { id: "relationships", label: "Relationships" },
  { id: "quality", label: "Quality & missingness" },
  { id: "stability", label: "Stability & drift" },
  { id: "transform", label: "Transform" },
];

const TAB_TIER: Record<string, 1 | 2 | 3> = {
  overview: 1,
  distributions: 1,
  relationships: 1,
  quality: 2,
  stability: 3,
  transform: 1,
};

type Dict = Record<string, unknown>;
const asArray = <T,>(value: unknown): T[] => (Array.isArray(value) ? (value as T[]) : []);
const asDict = (value: unknown): Dict =>
  value && typeof value === "object" && !Array.isArray(value) ? (value as Dict) : {};

/* ------------------------------------------------------------------ */
/* Reports                                                            */
/* ------------------------------------------------------------------ */

function ReportDownloads({
  task,
  partition,
  tier,
}: {
  task: string;
  partition: string;
  tier: 1 | 2 | 3;
}) {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);

  const run = async (format: "md" | "pdf" | "zip") => {
    setBusy(format);
    setError(null);
    try {
      if (format === "md") {
        const text = await edaReportMarkdown(task, partition, { tier });
        downloadBlob(`eda-${task}-${partition}.md`, new Blob([text], { type: "text/markdown" }));
      } else {
        const { blob } = await edaReportArchive(task, partition, format, { tier });
        downloadBlob(`eda-${task}-${partition}.${format}`, blob);
      }
    } catch (caught) {
      setError(caught);
    } finally {
      setBusy(null);
    }
  };

  return (
    <div className="stack">
      <div className="row" style={{ alignItems: "center", gap: 8 }}>
        <span className="muted">EDA reports (tier {tier}):</span>
        <button type="button" className="btn small" disabled={busy !== null} onClick={() => void run("md")}>
          {busy === "md" ? "Building…" : "Markdown"}
        </button>
        <button type="button" className="btn small" disabled={busy !== null} onClick={() => void run("pdf")}>
          {busy === "pdf" ? "Compiling…" : "LuaLaTeX PDF"}
        </button>
        <button type="button" className="btn small" disabled={busy !== null} onClick={() => void run("zip")}>
          {busy === "zip" ? "Zipping…" : "LaTeX source ZIP"}
        </button>
      </div>
      {error !== null && <ErrorNote error={error} />}
      <div className="hint">
        PDF export requires LuaLaTeX on the server; when it is missing the error names it and the
        Markdown / LaTeX source exports remain available.
      </div>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Overview                                                           */
/* ------------------------------------------------------------------ */

function TargetComposition({ composition }: { composition: Dict }) {
  const kind = String(composition.kind ?? "");
  if (kind === "categorical") {
    const classes = asArray<Dict>(composition.classes);
    return (
      <>
        <div className="grid cols-4" style={{ marginBottom: 10 }}>
          <Stat label="Classes" value={fmtNum(composition.distinct_classes)} />
          <Stat label="Minority share" value={fmtNum(Number(composition.minority_share ?? 0), 4)} />
          <Stat label="Imbalance ratio" value={fmtNum(composition.imbalance_ratio)} />
          <Stat
            label="Recommended folds"
            value={fmtNum(composition.recommended_folds)}
            tone={composition.stratification_feasible ? "ok" : "warn"}
          />
        </div>
        <Table
          columns={["Label", "Count", "Share"]}
          rows={classes}
          keyOf={(row) => String(row.label)}
          render={(row) => [
            <td key="l" className="mono-cell">{String(row.label)}</td>,
            <td key="c">{fmtNum(row.count)}</td>,
            <td key="s">{fmtNum(Number(row.share ?? 0), 4)}</td>,
          ]}
        />
      </>
    );
  }
  if (kind === "numeric") {
    return (
      <KeyValues
        rows={[
          ["Kind", "numeric"],
          ["Rows", fmtNum(composition.rows)],
          ["Missing", fmtNum(composition.missing)],
          ["Distinct values", fmtNum(composition.distinct_values)],
          ["Binary-like", composition.binary_like ? "yes (0/1 shaped)" : "no"],
        ]}
      />
    );
  }
  return <div className="muted">{String(composition.reason ?? "No target composition available.")}</div>;
}

function OverviewTab({ payload }: { payload: Dict }) {
  const missing = asDict(payload.missing);
  const columns = asArray<Dict>(missing.columns);
  return (
    <div className="stack">
      <div className="grid cols-4">
        <Stat label="Rows" value={fmtNum(payload.rows)} />
        <Stat label="Columns" value={fmtNum(asArray(payload.columns).length)} />
        <Stat label="Missing cells" value={fmtNum(missing.missing_pct ? `${(Number(missing.missing_pct) * 100).toFixed(2)}%` : "0%")} sub={`${fmtNum(missing.missing_cells)} of ${fmtNum(missing.total_cells)}`} />
        <Stat label="Complete rows" value={fmtNum(missing.complete_pct ? `${(Number(missing.complete_pct) * 100).toFixed(1)}%` : "0%")} />
      </div>

      <Card title="Target composition" sub={`Target: ${String(payload.target ?? "none")} · ${String(asDict(payload.target_composition).scope ?? "")}`}>
        <TargetComposition composition={asDict(payload.target_composition)} />
      </Card>

      <Card title="Missingness by column" sub={`Tiers run: ${asArray(payload.tiers_run).join(", ")} · sampling: ${asDict(payload.row_sampling).method ?? "full"}`}>
        <Table
          columns={["Column", "Dtype", "Deduced type", "Missing", "Missing %", "Unique", "Flags"]}
          rows={columns}
          keyOf={(row) => String(row.column)}
          render={(row) => [
            <td key="c" className="mono-cell">
              {String(row.column)}
              {row.is_target ? " · target" : ""}
              {row.ignored ? " · ignored" : ""}
            </td>,
            <td key="d" className="mono-cell">{String(row.dtype)}</td>,
            <td key="t">{String(row.deduced_type ?? "—")}</td>,
            <td key="m">{fmtNum(row.missing)}</td>,
            <td key="p">{fmtNum(Number(row.missing_pct ?? 0) * 100, 2)}%</td>,
            <td key="u">{fmtNum(row.unique)}</td>,
            <td key="f">
              {Boolean(row.constant) && <Badge tone="warn">constant</Badge>}{" "}
              {Boolean(row.all_missing) && <Badge tone="err">all missing</Badge>}
            </td>,
          ]}
        />
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Distributions                                                      */
/* ------------------------------------------------------------------ */

function DistributionsTab({ payload }: { payload: Dict }) {
  const columns = asArray<Dict>(asDict(payload.missing).columns);
  return (
    <Card title="Column distributions" sub="Numeric summaries and top values from the missingness block (sampled tier-1 profile).">
      <Table
        columns={["Column", "Type", "Missing %", "Summary", "Top values"]}
        rows={columns}
        keyOf={(row) => String(row.column)}
        render={(row) => {
          const summary = row.numeric_summary as Dict | null;
          const top = asArray<Dict>(row.top_values);
          return [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="t">{String(row.deduced_type ?? row.dtype)}</td>,
            <td key="m">{fmtNum(Number(row.missing_pct ?? 0) * 100, 2)}%</td>,
            <td key="s">
              {summary ? (
                <span className="mono-cell">
                  min {fmtNum(summary.min)} · q50 {fmtNum(summary.q50)} · max {fmtNum(summary.max)} · σ {fmtNum(summary.std)}
                </span>
              ) : (
                <span className="muted">—</span>
              )}
            </td>,
            <td key="v">
              {top.length ? (
                <span className="mono-cell">
                  {top.map((entry) => `${String(entry.value)} (${Number(entry.count)})`).join(", ")}
                </span>
              ) : (
                <span className="muted">—</span>
              )}
            </td>,
          ];
        }}
      />
    </Card>
  );
}

/* ------------------------------------------------------------------ */
/* Relationships                                                      */
/* ------------------------------------------------------------------ */

function RelationshipsTab({ payload }: { payload: Dict }) {
  const associations = asDict(payload.associations);
  const pairs = asArray<Dict>(associations.numeric_pairs);
  const targets = asArray<Dict>(associations.target);
  const categorical = asArray<Dict>(associations.categorical);
  return (
    <div className="stack">
      <div className="muted" style={{ fontSize: 12 }}>
        {String(associations.scope ?? "descriptive only")} · {fmtNum(associations.rows)} row(s)
        {associations.sampled ? " (sampled)" : ""}
      </div>
      <Card title="Target associations" sub="Pearson for numeric targets; eta-squared for categorical targets.">
        <Table
          columns={["Column", "Measure", "Value", "Rows"]}
          rows={targets}
          keyOf={(row) => String(row.column)}
          render={(row) => [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="m">{String(row.measure)}</td>,
            <td key="v">{fmtNum(row.value)}</td>,
            <td key="r">{fmtNum(row.rows)}</td>,
          ]}
          empty={<span className="muted">No numeric target association computed (requires a target).</span>}
        />
      </Card>
      <Card title="Feature–feature correlations" sub={`Top ${pairs.length} numeric pair(s) by |Pearson|${associations.numeric_pairs_truncated ? ", truncated" : ""}.`}>
        <Table
          columns={["Left", "Right", "Pearson", "Spearman"]}
          rows={pairs}
          keyOf={(row) => `${String(row.left)}|${String(row.right)}`}
          render={(row) => [
            <td key="l" className="mono-cell">{String(row.left)}</td>,
            <td key="r" className="mono-cell">{String(row.right)}</td>,
            <td key="p">{fmtNum(row.pearson)}</td>,
            <td key="s">{fmtNum(row.spearman)}</td>,
          ]}
        />
      </Card>
      <Card title="Categorical columns" sub="Cardinality and missingness; correlations are not defined on label encodings.">
        <Table
          columns={["Column", "Unique levels", "Missing %"]}
          rows={categorical}
          keyOf={(row) => String(row.column)}
          render={(row) => [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="u">{fmtNum(row.unique)}</td>,
            <td key="m">{fmtNum(Number(row.missing_pct ?? 0) * 100, 2)}%</td>,
          ]}
        />
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Quality                                                            */
/* ------------------------------------------------------------------ */

function QualityTab({ payload }: { payload: Dict }) {
  const quality = asDict(payload.quality_flags);
  const flags = asArray<Dict>(quality.flags);
  const duplicates = asDict(quality.duplicates);
  const mechanism = asDict(payload.missing_mechanism);
  const mcar = asDict(mechanism.mcar);
  const formalColumns = asArray<Dict>(asDict(payload.formal_tests).columns);
  const issues = asArray<Dict>(asDict(payload.type_audit).issues);
  const shifts = asArray<Dict>(mechanism.shifts);

  return (
    <div className="stack">
      <Card title="Quality flags" sub={String(quality.interpretation ?? "Advisory review flags — none is an automatic exclusion.")}>
        <Table
          columns={["Severity", "Kind", "Column", "Detail"]}
          rows={flags}
          keyOf={(row, index) => `${String(row.kind)}-${String(row.column)}-${index}`}
          render={(row) => [
            <td key="s">
              <Badge tone={String(row.severity) === "err" ? "err" : String(row.severity) === "warn" ? "warn" : "info"}>
                {String(row.severity)}
              </Badge>
            </td>,
            <td key="k">{String(row.kind)}</td>,
            <td key="c" className="mono-cell">{String(row.column ?? "—")}</td>,
            <td key="d">{String(row.detail)}</td>,
          ]}
          empty={<span className="muted">No quality flags raised.</span>}
        />
      </Card>

      <div className="grid cols-2">
        <Card title="Duplicate rows" sub="Exact and feature-level duplicates plus label conflicts.">
          <KeyValues
            rows={[
              ["Exact duplicate rows", fmtNum(duplicates.exact_rows)],
              ["Feature duplicates", fmtNum(duplicates.feature_duplicates)],
              ["Conflicting label groups", fmtNum(duplicates.conflicting_label_groups)],
              ["Conflicting label rows", fmtNum(duplicates.conflicting_label_rows)],
            ]}
          />
        </Card>
        <Card title="Missingness mechanism" sub="Little's MCAR test and mean shifts on numeric columns.">
          <KeyValues
            rows={[
              ["Rows compared", fmtNum(mechanism.rows)],
              ["Complete rows", fmtNum(mechanism.complete_rows)],
              [
                "Little's MCAR",
                mcar && Object.keys(mcar).length
                  ? `${String(mcar.reason ?? "")} ${mcar.chi_square !== undefined ? `χ² ${fmtNum(mcar.chi_square)}` : ""} ${mcar.p_value !== undefined ? `p ${fmtSci(mcar.p_value)}` : ""}`.trim() || JSON.stringify(mcar)
                  : "not computed",
              ],
              ["Mean shifts reported", fmtNum(shifts.length)],
            ]}
          />
        </Card>
      </div>

      <Card title="Anderson–Darling normality tests" sub={String(asDict(payload.formal_tests).caveat ?? "")}>
        <Table
          columns={["Column", "n", "Statistic", "Critical value", "Rejects normality", "Reason"]}
          rows={formalColumns}
          keyOf={(row) => String(row.column)}
          render={(row) => [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="n">{fmtNum(row.n)}</td>,
            <td key="s">{fmtNum(row.statistic)}</td>,
            <td key="cv">{fmtNum(row.critical_value)}</td>,
            <td key="r">
              {row.rejects_normality === true ? (
                <Badge tone="warn">rejects</Badge>
              ) : row.rejects_normality === false ? (
                <Badge tone="ok">not rejected</Badge>
              ) : (
                "—"
              )}
            </td>,
            <td key="x">{String(row.reason ?? "—")}</td>,
          ]}
        />
      </Card>

      <Card title="Type audit" sub="Dtype/value mismatches: parsing text as numbers or dates changes what a model sees.">
        <Table
          columns={["Column", "Issue", "Detail"]}
          rows={issues}
          keyOf={(row, index) => `${String(row.column)}-${index}`}
          render={(row) => [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="i">{String(row.issue ?? row.kind ?? "issue")}</td>,
            <td key="d">{String(row.detail ?? row.reason ?? JSON.stringify(row))}</td>,
          ]}
          empty={<span className="muted">No type issues reported.</span>}
        />
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Stability & drift                                                  */
/* ------------------------------------------------------------------ */

function StabilityTab({ payload, task, partition, partitions }: { payload: Dict; task: string; partition: string; partitions: PartitionInfo[] }) {
  const [reference, setReference] = useState(
    partitions.some((entry) => entry.name === "train") && partition !== "train" ? "train" : "",
  );
  const driftQ = useQuery({
    queryKey: ["partition-drift", task, partition, reference],
    queryFn: () => partitionDrift(task, partition, reference),
    enabled: !!reference && reference !== partition,
    retry: false,
  });
  const stability = asDict(payload.stability);
  const stabilityColumns = asArray<Dict>(stability.columns);
  const effect = asDict(payload.effect_sizes);
  const comparisons = asArray<Dict>(effect.comparisons);
  const drift = driftQ.data ?? {};

  return (
    <div className="stack">
      <Card title="Half-sample stability" sub={String(stability.interpretation ?? "Relative summary differences between two disjoint random halves of a sample.")}>
        <KeyValues
          rows={[
            ["Max relative difference", fmtNum(stability.max_relative_difference)],
            ["Rows", fmtNum(stability.rows)],
            ["Sampled", stability.sampled ? "yes" : "no"],
          ]}
        />
        <Table
          columns={["Column", "Kind", "Max relative difference", "Details"]}
          rows={stabilityColumns}
          keyOf={(row) => String(row.column)}
          render={(row) => [
            <td key="c" className="mono-cell">{String(row.column)}</td>,
            <td key="k">{String(row.kind)}</td>,
            <td key="m">{fmtNum(row.max_relative_difference)}</td>,
            <td key="d" className="mono-cell">
              {row.relative_differences
                ? Object.entries(asDict(row.relative_differences))
                    .map(([name, value]) => `${name}: ${fmtNum(value)}`)
                    .join(" · ")
                : row.max_share_difference !== undefined
                  ? `share diff ${fmtNum(row.max_share_difference)}`
                  : "—"}
            </td>,
          ]}
          empty={<span className="muted">{String(stability.reason ?? "No stability columns.")}</span>}
        />
      </Card>

      <Card
        title="Partition drift"
        sub="Offline development-time check (KS + PSI for numeric, chi-square + Cramér's V for categorical). Not server-side monitoring."
      >
        <div className="row">
          <div className="field">
            <label htmlFor="drift-ref">Reference partition</label>
            <select
              id="drift-ref"
              value={reference}
              onChange={(event) => setReference(event.target.value)}
            >
              <option value="">— choose —</option>
              {partitions
                .filter((entry) => entry.name !== partition)
                .map((entry) => (
                  <option key={entry.name} value={entry.name}>
                    {entry.name}
                  </option>
                ))}
            </select>
          </div>
        </div>
        {reference === partition && <div className="hint">Choose a different reference partition.</div>}
        {driftQ.isLoading && <Loading />}
        {driftQ.isError && <ErrorNote error={driftQ.error} />}
        {driftQ.data && (
          <>
            <div className="grid cols-2" style={{ marginTop: 10 }}>
              <Card title="Numeric features" sub={`${fmtNum(drift.reference_rows)} reference rows vs ${fmtNum(drift.current_rows)} current rows`}>
                <Table
                  columns={["Column", "KS", "KS p", "PSI", "Mean ref → cur"]}
                  rows={asArray<Dict>(drift.numeric)}
                  keyOf={(row) => String(row.column)}
                  render={(row) => [
                    <td key="c" className="mono-cell">{String(row.column)}</td>,
                    <td key="k">{fmtNum(row.ks_statistic)}</td>,
                    <td key="p">{fmtSci(row.ks_p_value)}</td>,
                    <td key="s">
                      {row.psi !== undefined ? (
                        <span className={Number(row.psi) >= 0.2 ? "warn-text" : undefined}>
                          {fmtNum(row.psi)}
                        </span>
                      ) : (
                        "—"
                      )}
                    </td>,
                    <td key="m" className="mono-cell">
                      {row.mean_reference !== undefined
                        ? `${fmtNum(row.mean_reference)} → ${fmtNum(row.mean_current)}`
                        : String(row.reason ?? "—")}
                    </td>,
                  ]}
                />
              </Card>
              <Card title="Categorical features" sub="Chi-square on the marginal count table.">
                <Table
                  columns={["Column", "Cramér's V", "TV distance", "χ² p", "Levels"]}
                  rows={asArray<Dict>(drift.categorical)}
                  keyOf={(row) => String(row.column)}
                  render={(row) => [
                    <td key="c" className="mono-cell">{String(row.column)}</td>,
                    <td key="v">{fmtNum(row.cramers_v)}</td>,
                    <td key="t">{fmtNum(row.total_variation)}</td>,
                    <td key="p">{fmtSci(row.p_value)}</td>,
                    <td key="l">{fmtNum(row.levels)}</td>,
                  ]}
                />
              </Card>
            </div>
            <div className="hint">
              {asArray(drift.caveats).map((caveat) => String(caveat)).join(" ")}
            </div>
          </>
        )}
      </Card>

      <Card title="Effect sizes" sub={String(effect.interpretation ?? "Group differences for a categorical target (bootstrap intervals, uncorrected).")}>
        <Table
          columns={["Feature", "Comparison", "Measure", "Value", "Interval"]}
          rows={comparisons}
          keyOf={(row, index) => `${String(row.feature ?? row.column ?? index)}-${index}`}
          render={(row) => [
            <td key="f" className="mono-cell">{String(row.feature ?? row.column ?? "—")}</td>,
            <td key="c">{String(row.comparison ?? row.pair ?? "—")}</td>,
            <td key="m">{String(row.measure ?? row.method ?? "—")}</td>,
            <td key="v">{fmtNum(row.value ?? row.estimate)}</td>,
            <td key="i" className="mono-cell">
              {Array.isArray(row.interval) ? `[${(row.interval as unknown[]).map((v) => fmtNum(v)).join(", ")}]` : "—"}
            </td>,
          ]}
          empty={<span className="muted">{String(effect.grouping ? "No comparisons computed." : "Effect sizes require a categorical target.")}</span>}
        />
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Transform                                                          */
/* ------------------------------------------------------------------ */

const IMPUTE_METHODS = [
  { name: "drop_rows", label: "Drop rows with missing values" },
  { name: "mean", label: "Mean (numeric)" },
  { name: "median", label: "Median (numeric)" },
  { name: "most_frequent", label: "Most frequent value" },
  { name: "constant", label: "Constant fill value" },
  { name: "knn", label: "KNN (numeric)" },
  { name: "iterative", label: "Iterative / MICE (numeric)" },
];

const CLIP_METHODS = [
  { name: "iqr", label: "IQR fences" },
  { name: "quantile", label: "Quantile clip" },
  { name: "zscore", label: "Z-score threshold" },
];

function TransformTab({ task, partition, partitions }: { task: string; partition: string; partitions: PartitionInfo[] }) {
  const qc = useQueryClient();
  const [source, setSource] = useState(partition);
  const [newName, setNewName] = useState(`${partition}-imputed`);

  // Imputation
  const [imputeMethod, setImputeMethod] = useState("median");
  const [constantValue, setConstantValue] = useState("0");
  const [nNeighbors, setNNeighbors] = useState(5);
  const [maxIter, setMaxIter] = useState(10);

  // Clipping
  const [clipMethod, setClipMethod] = useState("iqr");
  const [clipFactor, setClipFactor] = useState(1.5);
  const [clipLower, setClipLower] = useState(0.01);
  const [clipUpper, setClipUpper] = useState(0.99);
  const [clipThreshold, setClipThreshold] = useState(3);

  // Dedup
  const [keep, setKeep] = useState("first");

  const [previewEnabled, setPreviewEnabled] = useState(false);
  const [duplicatesEnabled, setDuplicatesEnabled] = useState(false);

  const invalidate = () => {
    void qc.invalidateQueries({ queryKey: ["task-description", task] });
    void qc.invalidateQueries({ queryKey: ["dataset-preview", task] });
    void qc.invalidateQueries({ queryKey: ["dataset-eda", task] });
    void qc.invalidateQueries({ queryKey: ["tasks"] });
  };

  const impute = useMutation({
    mutationFn: () => {
      const params: Record<string, unknown> = {};
      if (imputeMethod === "constant") params.constant_value = constantValue;
      if (imputeMethod === "knn") params.n_neighbors = Number(nNeighbors);
      if (imputeMethod === "iterative") params.max_iter = Number(maxIter);
      const body: TransformRequest = {
        partition: source,
        new_partition: newName.trim(),
        method: imputeMethod,
        params,
      };
      return imputePartition(task, body);
    },
    onSuccess: invalidate,
  });

  const clip = useMutation({
    mutationFn: () => {
      const params: Record<string, unknown> = {};
      if (clipMethod === "iqr") params.factor = Number(clipFactor);
      if (clipMethod === "quantile") {
        params.lower = Number(clipLower);
        params.upper = Number(clipUpper);
      }
      if (clipMethod === "zscore") params.threshold = Number(clipThreshold);
      return clipOutliers(task, {
        partition: source,
        new_partition: newName.trim(),
        method: clipMethod,
        params,
      });
    },
    onSuccess: invalidate,
  });

  const dedup = useMutation({
    mutationFn: () =>
      deduplicatePartition(task, {
        partition: source,
        new_partition: newName.trim(),
        method: "drop_duplicate_rows",
        params: { keep },
      }),
    onSuccess: invalidate,
  });

  const encodingQ = useQuery({
    queryKey: ["encoding-preview", task, source],
    queryFn: () => encodingPreview(task, source),
    enabled: previewEnabled,
    retry: false,
  });
  const duplicatesQ = useQuery({
    queryKey: ["duplicate-analysis", task, source],
    queryFn: () => duplicateAnalysis(task, source),
    enabled: duplicatesEnabled,
    retry: false,
  });

  const encoding = encodingQ.data;
  const wideColumns = encoding?.per_column?.filter((column) => column.high_cardinality) ?? [];

  return (
    <div className="stack">
      <Card title="Transform source" sub="Transforms never rewrite their input: every operation materialises a new immutable partition with lineage.">
        <div className="row">
          <div className="field">
            <label htmlFor="tr-source">Source partition</label>
            <select
              id="tr-source"
              value={source}
              onChange={(event) => {
                setSource(event.target.value);
                setNewName(`${event.target.value}-imputed`);
                setPreviewEnabled(false);
                setDuplicatesEnabled(false);
              }}
            >
              {partitions.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.name} ({fmtNum(entry.rows)} rows)
                </option>
              ))}
            </select>
          </div>
          <div className="field">
            <label htmlFor="tr-new">New partition name</label>
            <input id="tr-new" value={newName} onChange={(event) => setNewName(event.target.value)} />
          </div>
        </div>
      </Card>

      <Card title="Imputation" sub="Fill or drop missing values; numeric-only methods refuse text columns.">
        <div className="row">
          <div className="field">
            <label htmlFor="tr-impute-method">Method</label>
            <select id="tr-impute-method" value={imputeMethod} onChange={(event) => setImputeMethod(event.target.value)}>
              {IMPUTE_METHODS.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.label}
                </option>
              ))}
            </select>
          </div>
          {imputeMethod === "constant" && (
            <div className="field">
              <label htmlFor="tr-const">Constant value</label>
              <input id="tr-const" value={constantValue} onChange={(event) => setConstantValue(event.target.value)} />
            </div>
          )}
          {imputeMethod === "knn" && (
            <div className="field">
              <label htmlFor="tr-knn">Neighbours</label>
              <input id="tr-knn" type="number" min={1} max={50} value={nNeighbors} onChange={(event) => setNNeighbors(Number(event.target.value))} />
            </div>
          )}
          {imputeMethod === "iterative" && (
            <div className="field">
              <label htmlFor="tr-mice">Max iterations</label>
              <input id="tr-mice" type="number" min={1} max={100} value={maxIter} onChange={(event) => setMaxIter(Number(event.target.value))} />
            </div>
          )}
          <button type="button" className="btn primary" disabled={!newName.trim() || impute.isPending} onClick={() => impute.mutate()}>
            {impute.isPending ? "Imputing…" : "Materialise imputed partition"}
          </button>
        </div>
        {impute.isError && <ErrorNote error={impute.error} />}
        {impute.isSuccess && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Created {impute.data.name} ({fmtNum(impute.data.rows)} rows). Rows affected:{" "}
            {fmtNum(asDict(impute.data.transform).rows_affected ?? asDict(impute.data.transform).rows_dropped ?? "—")}.
          </div>
        )}
        <div className="hint">The target is never imputed; missing values in the target are refused.</div>
      </Card>

      <Card title="Outlier clipping / winsorising" sub="Recommended before uniform quantisation: extreme tails stretch a column's range and collapse 4-bit resolution.">
        <div className="row">
          <div className="field">
            <label htmlFor="tr-clip-method">Method</label>
            <select id="tr-clip-method" value={clipMethod} onChange={(event) => setClipMethod(event.target.value)}>
              {CLIP_METHODS.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.label}
                </option>
              ))}
            </select>
          </div>
          {clipMethod === "iqr" && (
            <div className="field">
              <label htmlFor="tr-factor">IQR factor k</label>
              <input id="tr-factor" type="number" step={0.1} min={0.1} max={10} value={clipFactor} onChange={(event) => setClipFactor(Number(event.target.value))} />
            </div>
          )}
          {clipMethod === "quantile" && (
            <>
              <div className="field">
                <label htmlFor="tr-lower">Lower quantile</label>
                <input id="tr-lower" type="number" step={0.01} min={0} max={0.5} value={clipLower} onChange={(event) => setClipLower(Number(event.target.value))} />
              </div>
              <div className="field">
                <label htmlFor="tr-upper">Upper quantile</label>
                <input id="tr-upper" type="number" step={0.01} min={0.5} max={1} value={clipUpper} onChange={(event) => setClipUpper(Number(event.target.value))} />
              </div>
            </>
          )}
          {clipMethod === "zscore" && (
            <div className="field">
              <label htmlFor="tr-z">Z threshold</label>
              <input id="tr-z" type="number" step={0.5} min={0.5} max={10} value={clipThreshold} onChange={(event) => setClipThreshold(Number(event.target.value))} />
            </div>
          )}
          <button type="button" className="btn primary" disabled={!newName.trim() || clip.isPending} onClick={() => clip.mutate()}>
            {clip.isPending ? "Clipping…" : "Materialise clipped partition"}
          </button>
        </div>
        {clip.isError && <ErrorNote error={clip.error} />}
        {clip.isSuccess && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Created {clip.data.name} ({fmtNum(clip.data.rows)} rows).
          </div>
        )}
        <div className="hint">Methods: iqr (Tukey fences), quantile (winsorise at lower/upper quantiles), zscore (mean ± k·σ). Non-numeric, target and ignored columns are refused.</div>
      </Card>

      <Card title="Categorical encoding preview" sub="Uses the real FoldLocalDataPreprocessor fitted on a bounded sample; expanded width drives FHE circuit input and accumulator width.">
        <div className="row" style={{ alignItems: "center" }}>
          <button type="button" className="btn" onClick={() => setPreviewEnabled(true)} disabled={encodingQ.isFetching}>
            {encodingQ.isFetching ? "Running…" : "Preview encoding"}
          </button>
          {encoding && (
            <span className="muted">
              {encoding.input_feature_count} input features → <strong>{encoding.output_feature_count}</strong> model features
              {encoding.sampled ? ` (sampled ${encoding.sample_rows} rows)` : ""}
            </span>
          )}
        </div>
        {encodingQ.isError && <ErrorNote error={encodingQ.error} />}
        {encoding && (
          <>
            <div className="warn-note" style={{ marginTop: 10 }}>
              <strong>FHE width advisory:</strong> the model consumes {encoding.output_feature_count} input
              features after encoding. Every output feature widens the circuit input vector and the
              accumulator bit-width a tree/MLP circuit needs.
              {wideColumns.length > 0 && (
                <>
                  {" "}High-cardinality columns:{" "}
                  {wideColumns.map((column) => `${column.column} (${column.cardinality} levels → ${column.output_feature_count} outputs)`).join(", ")}.
                </>
              )}
            </div>
            <Table
              columns={["Column", "Kind", "Encoding", "Cardinality", "Missing", "Output features", "High cardinality"]}
              rows={encoding.per_column}
              keyOf={(row) => row.column}
              render={(row) => [
                <td key="c" className="mono-cell">{row.column}</td>,
                <td key="k">{row.kind}</td>,
                <td key="e">{row.encoding}</td>,
                <td key="n">{fmtNum(row.cardinality)}</td>,
                <td key="m">{fmtNum(row.missing)}</td>,
                <td key="o">
                  {fmtNum(row.output_feature_count)}
                  {row.output_columns_truncated > 0 ? ` (+${row.output_columns_truncated} more)` : ""}
                </td>,
                <td key="h">{row.high_cardinality ? <Badge tone="warn">wide</Badge> : "—"}</td>,
              ]}
            />
            <div className="hint">{encoding.notes.join(" ")}</div>
          </>
        )}
      </Card>

      <Card title="Deduplication" sub="Feature-level duplicates are the leakage hazard: identical features with different labels.">
        <div className="row" style={{ alignItems: "center" }}>
          <div className="field">
            <label htmlFor="tr-keep">Keep</label>
            <select id="tr-keep" value={keep} onChange={(event) => setKeep(event.target.value)}>
              <option value="first">first occurrence</option>
              <option value="last">last occurrence</option>
            </select>
          </div>
          <button type="button" className="btn" onClick={() => setDuplicatesEnabled(true)} disabled={duplicatesQ.isFetching}>
            {duplicatesQ.isFetching ? "Analysing…" : "Analyse duplicates"}
          </button>
          <button type="button" className="btn primary" disabled={!newName.trim() || dedup.isPending} onClick={() => dedup.mutate()}>
            {dedup.isPending ? "Deduplicating…" : "Materialise deduplicated partition"}
          </button>
        </div>
        {duplicatesQ.isError && <ErrorNote error={duplicatesQ.error} />}
        {duplicatesQ.data && (
          <div style={{ marginTop: 10 }}>
            <KeyValues
              rows={[
                ["Rows before → after", `${fmtNum(asDict(duplicatesQ.data).rows_before)} → ${fmtNum(asDict(duplicatesQ.data).rows_after)}`],
                ["Removable duplicate rows", fmtNum(asDict(duplicatesQ.data).removable_rows)],
                ["Feature duplicates", fmtNum(asDict(duplicatesQ.data).duplicate_rows)],
                ["Full duplicate rows", fmtNum(asDict(duplicatesQ.data).full_duplicate_rows)],
                ["Conflicting label groups", fmtNum(asDict(duplicatesQ.data).conflicting_label_groups)],
                ["Conflicting label rows", fmtNum(asDict(duplicatesQ.data).conflicting_label_rows)],
              ]}
            />
            {asArray(duplicatesQ.data.warnings).length > 0 && (
              <div className="warn-note" style={{ marginTop: 8 }}>
                {asArray(duplicatesQ.data.warnings).map((warning) => String(warning)).join(" ")}
              </div>
            )}
            <details className="inspector">
              <summary>Full duplicate report JSON</summary>
              <pre className="prewrap mono-cell">{JSON.stringify(duplicatesQ.data, null, 2)}</pre>
            </details>
          </div>
        )}
        {dedup.isError && <ErrorNote error={dedup.error} />}
        {dedup.isSuccess && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Created {dedup.data.name} ({fmtNum(dedup.data.rows)} rows).
          </div>
        )}
        <div className="hint">Deduplication keys on feature columns (not the target) and reports target-balance / mean shifts as warnings.</div>
      </Card>
    </div>
  );
}

/* ------------------------------------------------------------------ */
/* Page                                                               */
/* ------------------------------------------------------------------ */

export default function Preprocessing() {
  const { task } = useTask();
  const [params, setParams] = useSearchParams();
  const rawTab = params.get("tab") ?? "overview";
  const tab = TABS.some((entry) => entry.id === rawTab) ? rawTab : "overview";
  const setTab = (next: string) => {
    const updated = new URLSearchParams(params);
    updated.set("tab", next);
    setParams(updated, { replace: true });
  };

  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const partitions = describeQ.data?.partitions ?? [];
  const [selected, setSelected] = useState("");

  // Choose a default / valid partition whenever the task or list changes.
  const effective =
    selected && partitions.some((entry) => entry.name === selected)
      ? selected
      : partitions.some((entry) => entry.name === "train")
        ? "train"
        : (partitions[0]?.name ?? "");

  const tier = TAB_TIER[tab] ?? 1;
  const edaQ = useQuery({
    queryKey: ["dataset-eda", task, effective, tier],
    queryFn: () => taskEDA(task, effective, { tier, max_rows: 5000 }),
    enabled: !!task && !!effective && tab !== "transform",
    retry: false,
  });

  const payload = useMemo(() => asDict(edaQ.data), [edaQ.data]);

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Data Preprocessing</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to explore its partitions."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Data Preprocessing</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Plaintext, client-side EDA and immutable transform materialisation. Tier 1 is cheap;
          tier 2 adds quality flags, type audit, missingness mechanism and Anderson–Darling;
          tier 3 adds effect sizes and half-sample stability.
        </p>
      </div>

      {describeQ.isLoading && <Loading />}
      {describeQ.isError && <ErrorNote error={describeQ.error} />}

      <Card
        title="Partition"
        sub={partitions.length ? `${partitions.length} registered partition(s)` : "No partitions registered yet — upload one on Datasets."}
      >
        <div className="row">
          <div className="field" style={{ flex: "0 1 280px" }}>
            <label htmlFor="pp-partition">Partition</label>
            <select
              id="pp-partition"
              value={effective}
              onChange={(event) => {
                setSelected(event.target.value);
                setTab("overview");
              }}
              disabled={!partitions.length}
            >
              {partitions.length === 0 && <option value="">— none —</option>}
              {partitions.map((entry) => (
                <option key={entry.name} value={entry.name}>
                  {entry.name} ({fmtNum(entry.rows)} rows)
                </option>
              ))}
            </select>
          </div>
        </div>
        {effective && (
          <>
            <hr className="divider" />
            <ReportDownloads task={task} partition={effective} tier={tier} />
          </>
        )}
      </Card>

      <Tabs tabs={TABS} active={tab} onChange={setTab} />

      {tab !== "transform" && edaQ.isLoading && <Loading label="Computing EDA…" />}
      {tab !== "transform" && edaQ.isError && <ErrorNote error={edaQ.error} />}
      {tab !== "transform" && edaQ.isSuccess && (
        <>
          {tab === "overview" && <OverviewTab payload={payload} />}
          {tab === "distributions" && <DistributionsTab payload={payload} />}
          {tab === "relationships" && <RelationshipsTab payload={payload} />}
          {tab === "quality" && <QualityTab payload={payload} />}
          {tab === "stability" && (
            <StabilityTab payload={payload} task={task} partition={effective} partitions={partitions} />
          )}
        </>
      )}
      {tab === "transform" && effective && (
        <TransformTab task={task} partition={effective} partitions={partitions} />
      )}
      {tab === "transform" && !effective && (
        <EmptyState title="No partition to transform" hint="Upload data on the Datasets page first." />
      )}
    </div>
  );
}

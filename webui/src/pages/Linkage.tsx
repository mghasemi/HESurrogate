/**
 * Dataset Linkage page: plaintext key discovery and exact-join diagnostics over
 * `POST /api/datasets/{task}/linkage`. Fuzzy/probabilistic linkage is not
 * offered (deferred by design).
 */

import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";

import { linkageAnalysis } from "../api";
import type {
  CohortKeyStatsRow,
  CohortLinkageKeys,
  CohortSelectionBiasSide,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  Stat,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";
import {
  asRecord,
  cells,
  fmtP,
  fmtShare,
  parseKeyValue,
  scalarText,
  useCohortPartitions,
} from "./cohortHelpers";
import { FlagBadges, PlaintextBanner } from "./cohortShared";

const TOP_ROWS = 25;

function keyTable(rows: CohortKeyStatsRow[]) {
  return (
    <Table
      columns={["Column", "Nulls", "Distinct", "Unique rate", "Max rows/key", "Exact", "Candidate"]}
      rows={rows.slice(0, TOP_ROWS)}
      keyOf={(row) => row.column}
      render={(row) => cells(
        <code>{row.column}</code>,
        <span>{fmtNum(row.null_count)}</span>,
        <span>{fmtNum(row.n_unique)}</span>,
        <span>{fmtShare(row.uniqueness_rate)}</span>,
        <span>{fmtNum(row.max_rows_per_key)}</span>,
        <Badge tone={row.exact_key ? "ok" : "muted"}>{row.exact_key ? "exact" : "no"}</Badge>,
        <Badge tone={row.candidate ? "warn" : "muted"}>{row.candidate ? "candidate" : "no"}</Badge>,
      )}
      empty="No single-column key statistics."
    />
  );
}

function keysSection(keys: CohortLinkageKeys, left: string, right: string) {
  const dependencies = keys.inclusion_dependencies ?? [];
  const renamed = keys.renamed_columns ?? [];
  const composite = keys.composite_keys ?? { left: [], right: [] };
  const columns = keys.columns;

  return (
    <Card title="Key discovery" sub={`Left: ${left} · right: ${right}`}>
      {columns && (
        <KeyValues
          rows={[
            ["Shared columns", columns.common.join(", ") || "none"],
            ["Only left", columns.only_left.join(", ") || "none"],
            ["Only right", columns.only_right.join(", ") || "none"],
          ]}
        />
      )}

      <div className="grid cols-2" style={{ marginTop: 10 }}>
        <div>
          <h4 style={{ fontSize: 13 }}>Left primary keys — {left}</h4>
          {keyTable(keys.primary_keys.left ?? [])}
        </div>
        <div>
          <h4 style={{ fontSize: 13 }}>Right primary keys — {right}</h4>
          {keyTable(keys.primary_keys.right ?? [])}
        </div>
      </div>

      {(composite.left.length > 0 || composite.right.length > 0) && (
        <>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Two-column composite keys</h4>
          <Table
            columns={["Side", "Columns", "Rows", "Distinct", "Exact key"]}
            rows={[
              ...composite.left.map((row) => ({ side: "left", ...row })),
              ...composite.right.map((row) => ({ side: "right", ...row })),
            ]}
            keyOf={(row) => `${row.side}:${row.columns.join(",")}`}
            render={(row) => cells(
              <span>{row.side}</span>,
              <code>{row.columns.join(", ")}</code>,
              <span>{fmtNum(row.rows)}</span>,
              <span>{fmtNum(row.n_unique)}</span>,
              <Badge tone={row.exact_key ? "ok" : "muted"}>
                {row.exact_key ? "exact" : "not unique"}
              </Badge>,
            )}
          />
        </>
      )}

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Inclusion dependencies</h4>
      <Table
        columns={[
          "Child",
          "Parent",
          "Coverage",
          "Orphans",
          "Cardinality",
          "Jaccard",
          "Overlap distinct",
        ]}
        rows={dependencies.slice(0, TOP_ROWS)}
        keyOf={(row, index) => `${row.child_side}.${row.child_column}->${row.parent_side}.${row.parent_column}:${index}`}
        render={(row) => cells(
          <code>
            {row.child_side}.{row.child_column}
          </code>,
          <code>
            {row.parent_side}.{row.parent_column}
          </code>,
          <span>{fmtShare(row.coverage)}</span>,
          <span>{fmtNum(row.orphan_rows)}</span>,
          <span>{row.cardinality}</span>,
          <span>{fmtNum(row.jaccard)}</span>,
          <span>{fmtNum(row.overlap_distinct)}</span>,
        )}
        empty="No inclusion dependencies were found."
      />
      {dependencies.length > TOP_ROWS && (
        <div className="hint">Showing the first {TOP_ROWS} of {dependencies.length} dependencies.</div>
      )}

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Renamed-column proposals</h4>
      <Table
        columns={["Left column", "Right column", "Name similarity", "Value overlap", "Jaccard", "Reason"]}
        rows={renamed.slice(0, TOP_ROWS)}
        keyOf={(row) => `${row.left_column}:${row.right_column}`}
        render={(row) => cells(
          <code>{row.left_column}</code>,
          <code>{row.right_column}</code>,
          <span>{fmtNum(row.name_similarity)}</span>,
          <span>{fmtShare(row.value_overlap)}</span>,
          <span>{fmtNum(row.jaccard)}</span>,
          <span>{row.reason}</span>,
        )}
        empty="No renamed-column proposals."
      />
      <div className="hint" style={{ marginTop: 8 }}>
        Heuristics flag candidates for review; fuzzy/probabilistic record linkage (blocking,
        comparators, Fellegi–Sunter) is not included.
      </div>
    </Card>
  );
}

function biasCard(title: string, side: CohortSelectionBiasSide | undefined) {
  if (!side) {
    return (
      <div>
        <h4 style={{ fontSize: 13 }}>{title}</h4>
        <div className="muted">No selection-bias block.</div>
      </div>
    );
  }
  const ordered = side.features ?? [];
  return (
    <div>
      <h4 style={{ fontSize: 13 }}>
        {title} · matched {fmtNum(side.matched_rows)} · unmatched {fmtNum(side.unmatched_rows)}
      </h4>
      {side.flagged_features?.length ? (
        <div style={{ display: "flex", gap: 4, flexWrap: "wrap", marginBottom: 6 }}>
          {side.flagged_features.map((feature) => (
            <Badge key={feature} tone="warn">
              {feature}
            </Badge>
          ))}
        </div>
      ) : (
        <div className="muted">No flagged features (matched vs unmatched).</div>
      )}
      <Table
        columns={["Feature", "Kind", "Significant", "q", "Flags", "Reason"]}
        rows={ordered.slice(0, 10)}
        keyOf={(row) => row.column}
        render={(row) => cells(
          <code>{row.column}</code>,
          <span>{row.kind ?? "—"}</span>,
          <Badge tone={row.significant ? "ok" : "muted"}>{row.significant ? "yes" : "no"}</Badge>,
          <span>{fmtP(row.q_value)}</span>,
          <FlagBadges flags={row.flags} />,
          <span>{row.reason ?? "—"}</span>,
        )}
        empty="No feature comparison rows."
      />
      {side.reason && <div className="hint">Selection-bias note: {side.reason}</div>}
    </div>
  );
}

export default function LinkagePage() {
  const { task } = useTask();
  const { query: describeQuery, partitions, target: configTarget } = useCohortPartitions();

  const [leftState, setLeftState] = useState("");
  const [rightState, setRightState] = useState("");
  const names = useMemo(() => partitions.map((partition) => partition.name), [partitions]);
  const left = names.includes(leftState) ? leftState : (names[0] ?? "");
  const right = names.includes(rightState) && rightState !== left
    ? rightState
    : (names.find((name) => name !== left) ?? "");

  const [mode, setMode] = useState<"discover" | "exact">("discover");
  const [selectedColumns, setSelectedColumns] = useState<string[]>([]);
  const [leftKey, setLeftKey] = useState("");
  const [rightKey, setRightKey] = useState("");
  const [targetOverride, setTargetOverride] = useState("");
  const [numericTolerance, setNumericTolerance] = useState("0");
  const [maxExamples, setMaxExamples] = useState("5");
  const [biasBootstrap, setBiasBootstrap] = useState("50");
  const [biasMaxColumns, setBiasMaxColumns] = useState("10");
  const [seed, setSeed] = useState("0");

  const columnOptions = useMemo(() => {
    const leftInfo = partitions.find((partition) => partition.name === left);
    const rightInfo = partitions.find((partition) => partition.name === right);
    if (!leftInfo || !rightInfo) return [];
    const rightSet = new Set(rightInfo.columns ?? []);
    return (leftInfo.columns ?? []).filter((column) => rightSet.has(column));
  }, [partitions, left, right]);
  const effectiveColumns = selectedColumns.filter((column) => columnOptions.includes(column));

  const mutation = useMutation({
    mutationFn: () =>
      linkageAnalysis(task, {
        left,
        right,
        mode,
        columns: effectiveColumns.length ? effectiveColumns : null,
        left_key: mode === "exact" ? parseKeyValue(leftKey) : undefined,
        right_key: mode === "exact" ? parseKeyValue(rightKey) : undefined,
        target: targetOverride.trim() || undefined,
        numeric_tolerance: Number(numericTolerance),
        max_examples: Number(maxExamples),
        selection_bias_bootstrap: Number(biasBootstrap),
        max_bias_columns: Number(biasMaxColumns),
        seed: Number(seed),
      }),
  });

  const validationIssue =
    !left || !right
      ? "Select two partitions."
      : mode === "exact" && (!leftKey.trim() || !rightKey.trim())
        ? "Exact mode needs both key columns (comma-separate composite keys)."
        : !Number.isFinite(Number(numericTolerance)) || Number(numericTolerance) < 0
          ? "Numeric tolerance must be non-negative."
          : !Number.isFinite(Number(maxExamples)) || Number(maxExamples) < 1
            ? "Max examples must be at least 1."
            : !Number.isFinite(Number(biasBootstrap)) || Number(biasBootstrap) < 1
              ? "Bootstrap reps must be at least 1."
              : !Number.isFinite(Number(biasMaxColumns)) || Number(biasMaxColumns) < 1
                ? "Max bias columns must be at least 1."
                : null;

  const data = mutation.data;

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Dataset Linkage</h1>
        </div>
        <EmptyState
          title="No task selected"
          hint="Pick a task in the top bar to discover keys and diagnose an exact join."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Dataset Linkage</h1>
        <Badge tone="info">{task}</Badge>
        <div className="page-desc">
          Plaintext key discovery (primary keys, inclusion dependencies, renamed-column
          proposals) and exact-join diagnostics, including conflicts, fan-out, selection bias and
          leakage flags.
        </div>
      </div>

      <PlaintextBanner>
        Join keys and bounded conflict examples stay client-side; record linkage is deterministic
        and exact (no fuzzy matching).
      </PlaintextBanner>

      {describeQuery.isLoading && <Loading label="Loading partitions…" />}
      {describeQuery.isError && <ErrorNote error={describeQuery.error} />}

      <Card title="Linkage setup" sub="Partitions, mode and exact-join options">
        {partitions.length < 2 ? (
          <div className="warn-note">
            This task has fewer than two partitions. Upload a second partition on the Datasets page
            first.
          </div>
        ) : (
          <>
            <div className="row">
              <div className="field">
                <label htmlFor="linkage-left">Left partition</label>
                <select
                  id="linkage-left"
                  value={left}
                  onChange={(event) => setLeftState(event.target.value)}
                >
                  {partitions.map((partition) => (
                    <option key={partition.name} value={partition.name}>
                      {partition.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="linkage-right">Right partition</label>
                <select
                  id="linkage-right"
                  value={right}
                  onChange={(event) => setRightState(event.target.value)}
                >
                  {partitions.map((partition) => (
                    <option key={partition.name} value={partition.name}>
                      {partition.name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="linkage-mode">Mode</label>
                <select
                  id="linkage-mode"
                  value={mode}
                  onChange={(event) => setMode(event.target.value as "discover" | "exact")}
                >
                  <option value="discover">discover</option>
                  <option value="exact">exact</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="linkage-target">Target override</label>
                <input
                  id="linkage-target"
                  value={targetOverride}
                  placeholder={configTarget || "task target"}
                  onChange={(event) => setTargetOverride(event.target.value)}
                />
              </div>
            </div>

            <div className="field">
              <label>Limit candidate columns (empty = all)</label>
              <div className="check-list" role="group" aria-label="Linkage candidate columns">
                {columnOptions.length === 0 ? (
                  <span className="muted">No shared columns between the selected partitions.</span>
                ) : (
                  columnOptions.map((column) => (
                    <label key={column}>
                      <input
                        type="checkbox"
                        checked={effectiveColumns.includes(column)}
                        onChange={(event) => {
                          const wanted = new Set(effectiveColumns);
                          if (event.target.checked) wanted.add(column);
                          else wanted.delete(column);
                          setSelectedColumns(
                            columnOptions.filter((entry) => wanted.has(entry)),
                          );
                        }}
                        aria-label={column}
                      />
                      <span>{column}</span>
                    </label>
                  ))
                )}
              </div>
            </div>

            {mode === "exact" && (
              <div className="row">
                <div className="field">
                  <label htmlFor="linkage-left-key">Left key column(s)</label>
                  <input
                    id="linkage-left-key"
                    value={leftKey}
                    placeholder="id or region,code"
                    onChange={(event) => setLeftKey(event.target.value)}
                  />
                </div>
                <div className="field">
                  <label htmlFor="linkage-right-key">Right key column(s)</label>
                  <input
                    id="linkage-right-key"
                    value={rightKey}
                    placeholder="id or region,code"
                    onChange={(event) => setRightKey(event.target.value)}
                  />
                </div>
              </div>
            )}

            <div className="row">
              <div className="field">
                <label htmlFor="linkage-tolerance">Numeric tolerance</label>
                <input
                  id="linkage-tolerance"
                  value={numericTolerance}
                  onChange={(event) => setNumericTolerance(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="linkage-max-examples">Max examples</label>
                <input
                  id="linkage-max-examples"
                  value={maxExamples}
                  onChange={(event) => setMaxExamples(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="linkage-bias-bootstrap">Bias bootstrap reps</label>
                <input
                  id="linkage-bias-bootstrap"
                  value={biasBootstrap}
                  onChange={(event) => setBiasBootstrap(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="linkage-bias-columns">Max bias columns</label>
                <input
                  id="linkage-bias-columns"
                  value={biasMaxColumns}
                  onChange={(event) => setBiasMaxColumns(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="linkage-seed">Seed</label>
                <input
                  id="linkage-seed"
                  value={seed}
                  onChange={(event) => setSeed(event.target.value)}
                />
              </div>
            </div>

            <div className="row" style={{ marginTop: 8, alignItems: "center" }}>
              <button
                type="button"
                className="btn primary"
                disabled={Boolean(validationIssue) || mutation.isPending}
                onClick={() => mutation.mutate()}
              >
                {mutation.isPending
                  ? "Analysing…"
                  : mode === "exact"
                    ? "Discover keys and diagnose join"
                    : "Discover keys"}
              </button>
              {validationIssue && <span className="hint">{validationIssue}</span>}
            </div>
          </>
        )}
        {mutation.isError && <ErrorNote error={mutation.error} />}
      </Card>

      {data && (
        <>
          {keysSection(data.keys, data.left, data.right)}
          {data.join && (
            <Card
              title="Exact join diagnostics"
              sub={`Left key ${data.join.left_key.join(", ")} → right key ${data.join.right_key.join(", ")}`}
            >
              <div className="grid cols-4">
                <Stat
                  label={`${data.left} matched`}
                  value={fmtNum(data.join.left.matched_rows)}
                  sub={`${fmtShare(data.join.left.matched_rate)} of ${fmtNum(data.join.left.rows)}`}
                />
                <Stat
                  label={`${data.left} unmatched`}
                  value={fmtNum(data.join.left.unmatched_rows)}
                  sub={`null keys ${fmtNum(data.join.left.null_key_rows)}`}
                  tone={data.join.left.unmatched_rows > 0 ? "warn" : undefined}
                />
                <Stat
                  label={`${data.right} matched`}
                  value={fmtNum(data.join.right.matched_rows)}
                  sub={`${fmtShare(data.join.right.matched_rate)} of ${fmtNum(data.join.right.rows)}`}
                />
                <Stat
                  label={`${data.right} unmatched`}
                  value={fmtNum(data.join.right.unmatched_rows)}
                  sub={`null keys ${fmtNum(data.join.right.null_key_rows)}`}
                  tone={data.join.right.unmatched_rows > 0 ? "warn" : undefined}
                />
              </div>
              <KeyValues
                rows={[
                  ["Joined rows", fmtNum(data.join.joined_rows)],
                  ["Cardinality", data.join.cardinality],
                  ["Shared columns", (data.join.shared_columns ?? []).join(", ") || "none"],
                  [
                    "Fan-out",
                    `max right per left ${fmtNum(data.join.fan_out.max_right_rows_per_left_row)} · max left per right ${fmtNum(
                      data.join.fan_out.max_left_rows_per_right_row,
                    )}`,
                  ],
                  [
                    "One-to-one",
                    <Badge key="one-to-one" tone={data.join.fan_out.one_to_one ? "ok" : "warn"}>
                      {data.join.fan_out.one_to_one ? "yes" : "no"}
                    </Badge>,
                  ],
                ]}
              />

              <h4 style={{ fontSize: 13, marginTop: 14 }}>Conflict matrix</h4>
              <Table
                columns={["Column", "Comparable", "Agree", "Conflict", "Agreement rate", "Null mismatch"]}
                rows={data.join.conflict_matrix}
                keyOf={(row) => row.column}
                render={(row) => cells(
                  <code>{row.column}</code>,
                  <span>{fmtNum(row.comparable_rows)}</span>,
                  <span>{fmtNum(row.agree_rows)}</span>,
                  <span>{fmtNum(row.conflict_rows)}</span>,
                  <span>{fmtShare(row.agree_rate)}</span>,
                  <span>{fmtNum(row.null_mismatch_rows)}</span>,
                )}
                empty="No shared comparable columns."
              />

              {(data.join.conflict_matrix ?? []).some((row) => (row.examples ?? []).length > 0) && (
                <>
                  <h4 style={{ fontSize: 13, marginTop: 14 }}>Conflict examples</h4>
                  {data.join.conflict_matrix
                    .filter((row) => (row.examples ?? []).length > 0)
                    .map((row) => (
                      <div key={row.column} style={{ marginBottom: 10 }}>
                        <div style={{ fontSize: 12 }} className="muted">
                          {row.column} — {row.examples.length} example(s)
                        </div>
                        <Table
                          columns={["Left key", "Right key", "Left value", "Right value"]}
                          rows={row.examples}
                          keyOf={(_, index) => `${row.column}:${index}`}
                          render={(example) => cells(
                            <code>{JSON.stringify(example.left_key)}</code>,
                            <code>{JSON.stringify(example.right_key)}</code>,
                            <code>{scalarText(example.left_value)}</code>,
                            <code>{scalarText(example.right_value)}</code>,
                          )}
                        />
                      </div>
                    ))}
                </>
              )}

              <h4 style={{ fontSize: 13, marginTop: 14 }}>Selection bias (matched vs unmatched)</h4>
              <div className="grid cols-2">
                {biasCard(`Left — ${data.left}`, data.join.selection_bias?.left)}
                {biasCard(`Right — ${data.right}`, data.join.selection_bias?.right)}
              </div>

              <h4 style={{ fontSize: 13, marginTop: 14 }}>Leakage flags</h4>
              <KeyValues
                rows={[
                  [
                    "Status",
                    <Badge key="leakage-status" tone={data.join.leakage?.flagged ? "warn" : "ok"}>
                      {data.join.leakage?.flagged ? "flagged" : "none"}
                    </Badge>,
                  ],
                  ["Target", data.join.leakage?.target ?? "—"],
                  [
                    "Join-key flags",
                    (data.join.leakage?.join_keys ?? []).length
                      ? data.join.leakage.join_keys
                          .map((entry) => `${entry.side}.${entry.column}: ${entry.reason}`)
                          .join(" · ")
                      : "none",
                  ],
                ]}
              />
              <Table
                columns={["Side", "Column", "Reason"]}
                rows={data.join.leakage?.flagged_columns ?? []}
                keyOf={(row) => `${row.side}:${row.column}`}
                render={(row) => cells(
                  <span>{row.side}</span>,
                  <code>{row.column}</code>,
                  <span>{row.reason}</span>,
                )}
                empty="No flagged leakage columns."
              />
              {data.join.provenance && (
                <div className="hint" style={{ marginTop: 8 }}>
                  Seed {fmtNum(asRecord(data.join.provenance).seed)} · examples cap{" "}
                  {fmtNum(asRecord(data.join.provenance).max_examples)} · bootstrap{" "}
                  {fmtNum(asRecord(data.join.provenance).selection_bias_bootstrap)}.
                </div>
              )}
            </Card>
          )}
          {!data.join && (
            <div className="hint">
              Discover mode reports keys only. Switch to exact mode and supply both key columns to
              compute join coverage, conflicts, selection bias and leakage flags.
            </div>
          )}
        </>
      )}
    </div>
  );
}

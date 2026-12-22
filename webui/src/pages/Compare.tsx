/**
 * Dataset Compare page: plaintext multi-partition cohort EDA over
 * `POST /api/datasets/{task}/compare`. Renders schema, marginal tests and the
 * K×K summary matrix, plus optional joint-structure and support blocks.
 */

import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";

import { compareCohort } from "../api";
import type { CohortJointBlock, CohortMarginalBlock, CohortSchemaBlock } from "../api";
import { Badge, Card, EmptyState, ErrorNote, KeyValues, Loading, Table, fmtNum } from "../components/ui";
import { useTask } from "../layout/tasks";
import {
  asRecord,
  cells,
  defaultCohortSelection,
  fmtP,
  fmtShare,
  hasMajorFlag,
  shortHash,
  useCohortPartitions,
} from "./cohortHelpers";
import { FlagBadges, PartitionMultiSelect, PlaintextBanner } from "./cohortShared";

const TOP_FEATURES = 25;

function positive(value: string): boolean {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0;
}

function nonNegativeInt(value: string): boolean {
  const parsed = Number(value);
  return Number.isFinite(parsed) && Number.isInteger(parsed) && parsed >= 0;
}

function schemaSection(schema: CohortSchemaBlock, datasets: string[]) {
  const common = schema.columns?.common ?? [];
  const union = schema.columns?.union ?? [];
  const only = schema.columns?.only ?? {};
  const mismatches = schema.type_mismatches ?? [];
  const missingness = schema.missingness ?? [];
  const target = schema.target ?? {};
  const composition = target.composition ?? {};
  const ranges = schema.numeric_ranges ?? [];

  const missingColumns = ["Column", "Role", ...datasets.map((name) => `Missing ${name}`)];
  const missingRows = missingness.slice(0, TOP_FEATURES).map((row) => ({
    column: row.column,
    role: row.role ?? "—",
    rates: row.datasets ?? {},
  }));

  return (
    <Card title="Schema" sub="Columns, types, missingness, target composition and numeric brackets">
      <KeyValues
        rows={[
          ["Common columns", common.length],
          ["Union columns", union.length],
          [
            "Columns only in one dataset",
            datasets
              .map((name) => `${name}: ${(only[name] ?? []).join(", ") || "none"}`)
              .join(" · "),
          ],
        ]}
      />

      {mismatches.length > 0 && (
        <>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Type mismatches</h4>
          <Table
            columns={["Column", ...datasets.map((name) => `Kind in ${name}`), "Reason"]}
            rows={mismatches.slice(0, TOP_FEATURES)}
            keyOf={(row) => row.column}
            render={(row) => cells(
              <code>{row.column}</code>,
              ...datasets.map((name) => (
                <span key={`type:${name}`}>{row.types?.[name] ?? "—"}</span>
              )),
              <span>{row.reason}</span>,
            )}
          />
        </>
      )}

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Missingness</h4>
      <Table
        columns={missingColumns}
        rows={missingRows}
        keyOf={(row) => row.column}
        render={(row) => cells(
          <code>{row.column}</code>,
          <span>{row.role}</span>,
          ...datasets.map((name) => (
            <span key={`missing:${name}`}>{fmtShare(row.rates[name])}</span>
          )),
        )}
        empty="No missingness rows."
      />

      {target.column && (
        <>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Target composition ({target.column})</h4>
          <Table
            columns={["Dataset", "Rows", "Classes", "Class shares", "Total variation vs reference"]}
            rows={datasets}
            keyOf={(name) => name}
            render={(name) => {
              const block = composition[name];
              const shares = block
                ? Object.entries(block.shares ?? {})
                    .map(([label, share]) => `${label}: ${fmtShare(share)}`)
                    .join(", ")
                : "—";
              return cells(
                <code>{name}</code>,
                <span>{block ? fmtNum(block.n) : "—"}</span>,
                <span>{block ? fmtNum(block.n_unique) : "—"}</span>,
                <span>{shares}</span>,
                <span>{fmtNum(target.total_variation?.[name])}</span>,
              );
            }}
          />
        </>
      )}

      {ranges.length > 0 && (
        <>
          <h4 style={{ fontSize: 13, marginTop: 14 }}>Numeric ranges (FHE input brackets)</h4>
          <Table
            columns={["Column", "Dataset", "Finite n", "Min", "Max", "Outside reference bracket"]}
            rows={ranges.slice(0, TOP_FEATURES).flatMap((entry) =>
              datasets.map((name) => ({
                column: entry.column,
                dataset: name,
                summary: entry.datasets?.[name],
                outside: entry.outside_reference_share?.[name],
              })),
            )}
            keyOf={(row) => `${row.column}:${row.dataset}`}
            render={(row) => cells(
              <code>{row.column}</code>,
              <span>{row.dataset}</span>,
              <span>{row.summary ? fmtNum(row.summary.count) : "—"}</span>,
              <span>{fmtNum(row.summary?.min)}</span>,
              <span>{fmtNum(row.summary?.max)}</span>,
              <span>{fmtShare(row.outside)}</span>,
            )}
          />
        </>
      )}
    </Card>
  );
}

function marginalSection(marginal: CohortMarginalBlock, datasets: string[]) {
  const features = marginal.features ?? [];
  const flags = marginal.flags ?? [];
  const omnibus = marginal.omnibus ?? [];
  const matrix = marginal.pairwise?.matrix ?? [];
  const featureRows = features.slice(0, TOP_FEATURES);

  const cellStyle = (flagged: number, significant: number) => {
    if (flagged > 0) return { background: "rgba(232, 160, 90, 0.22)" };
    if (significant > 0) return { background: "rgba(232, 193, 90, 0.12)" };
    return undefined;
  };

  return (
    <Card
      title="Marginal comparison"
      sub={`Correction: ${marginal.correction} at alpha ${fmtNum(marginal.alpha)} · pairwise family ${marginal.family_size} · omnibus family ${marginal.omnibus_family_size}`}
    >
      <h4 style={{ fontSize: 13 }}>Omnibus tests</h4>
      <Table
        columns={["Column", "Kind", "Test", "Statistic", "df", "p", "q", "Effect", "Significant", "Reason"]}
        rows={omnibus.slice(0, TOP_FEATURES)}
        keyOf={(row) => row.column}
        render={(row) => cells(
          <code>{row.column}</code>,
          <span>{row.kind ?? "—"}</span>,
          <span>{row.test ?? "—"}</span>,
          <span>{fmtNum(row.statistic)}</span>,
          <span>{fmtNum(row.df)}</span>,
          <span>{fmtP(row.raw_p)}</span>,
          <span>{fmtP(row.q_value)}</span>,
          <span>
            {fmtNum(row.effect)} {row.effect_measure ? `(${row.effect_measure})` : ""}
          </span>,
          <Badge tone={row.significant ? "ok" : "muted"}>{row.significant ? "yes" : "no"}</Badge>,
          <span>{row.reason ?? "—"}</span>,
        )}
        empty="No omnibus tests were run."
      />

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Pairwise summary matrix</h4>
      <div className="hint" style={{ marginBottom: 6 }}>
        Cells show flagged / significant features for the pair; the diagonal is self.
      </div>
      <div className="table-wrap">
        <table className="data-table">
          <thead>
            <tr>
              <th>Dataset</th>
              {matrix.map((row) => (
                <th key={row.dataset}>{row.dataset}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {matrix.map((row) => (
              <tr key={row.dataset}>
                <td>
                  <code>{row.dataset}</code>
                </td>
                {row.cells.map((cell) => (
                  <td key={`${row.dataset}:${cell.dataset}`} style={cellStyle(cell.flagged_features, cell.significant_features)}>
                    {cell.flagged_features} / {cell.significant_features}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Features across pairs</h4>
      <Table
        columns={["Column", "Kind", "Flagged pairs", "Max effect", "Measure", "Omnibus q", "Flags", "Reason"]}
        rows={featureRows}
        keyOf={(row) => row.column}
        render={(row) => cells(
          <code>{row.column}</code>,
          <span>{row.kind ?? "—"}</span>,
          <span>{fmtNum(row.flagged_pairs)}</span>,
          <span>{fmtNum(row.max_effect)}</span>,
          <span>{row.max_effect_measure ?? "—"}</span>,
          <span>{fmtP(row.omnibus_q_value)}</span>,
          <FlagBadges flags={row.flags} />,
          <span>{row.reason ?? "—"}</span>,
        )}
        empty="No feature rows were produced."
      />
      {features.length > TOP_FEATURES && (
        <div className="hint">Showing the first {TOP_FEATURES} of {features.length} features.</div>
      )}

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Flagged pairs</h4>
      {flags.length === 0 ? (
        <div className="muted">No effect-size flags were raised.</div>
      ) : (
        <Table
          columns={["Column", "Reference", "Current", "Flags"]}
          rows={flags.slice(0, TOP_FEATURES)}
          keyOf={(row, index) => `${row.column}:${row.reference}:${row.current}:${index}`}
          render={(row) => cells(
            <code>{row.column}</code>,
            <span>{row.reference}</span>,
            <span>{row.current}</span>,
            <FlagBadges flags={row.flags} />,
          )}
        />
      )}
      <div className="hint" style={{ marginTop: 8 }}>
        Datasets in the comparison: {datasets.join(", ")}. A non-significant test is not evidence of
        equality.
      </div>
    </Card>
  );
}

function jointSection(joint: CohortJointBlock) {
  const correlations = joint.correlations ?? [];
  const distances = joint.distance ?? [];
  const permanova = joint.permanova ?? {};
  const pca = joint.pca ?? {};

  return (
    <Card title="Joint structure" sub="Correlation, energy/MMD, PERMANOVA and joint PCA (permutation tests)">
      <h4 style={{ fontSize: 13 }}>Correlation-structure tests</h4>
      <Table
        columns={["Reference", "Current", "n (ref/cur)", "Frobenius", "Max abs diff", "p", "Reason"]}
        rows={correlations}
        keyOf={(row, index) => `${row.reference}:${row.current}:${index}`}
        render={(row) => cells(
          <span>{row.reference}</span>,
          <span>{row.current}</span>,
          <span>{row.n_reference} / {row.n_current}</span>,
          <span>{fmtNum(row.frobenius)}</span>,
          <span>{fmtNum(row.max_abs_difference)}</span>,
          <span>{fmtP(row.raw_p)}</span>,
          <span>{row.reason ?? "—"}</span>,
        )}
        empty="No correlation tests."
      />

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Energy distance and RBF-MMD</h4>
      <Table
        columns={["Reference", "Current", "Energy", "Energy p", "MMD2", "Bandwidth", "MMD p", "Reason"]}
        rows={distances}
        keyOf={(row, index) => `${row.reference}:${row.current}:${index}`}
        render={(row) => cells(
          <span>{row.reference}</span>,
          <span>{row.current}</span>,
          <span>{fmtNum(row.energy?.statistic)}</span>,
          <span>{fmtP(row.energy?.raw_p)}</span>,
          <span>{fmtNum(row.mmd?.statistic)}</span>,
          <span>{fmtNum(row.mmd?.bandwidth)}</span>,
          <span>{fmtP(row.mmd?.raw_p)}</span>,
          <span>{row.reason ?? "—"}</span>,
        )}
        empty="No distance tests."
      />

      <h4 style={{ fontSize: 13, marginTop: 14 }}>PERMANOVA</h4>
      <KeyValues
        rows={[
          ["Distance", permanova.distance ?? "—"],
          ["Datasets / rows", `${fmtNum(permanova.n_datasets)} / ${fmtNum(permanova.n_total)}`],
          ["Statistic", fmtNum(permanova.statistic)],
          ["df between / within", `${fmtNum(permanova.df_between)} / ${fmtNum(permanova.df_within)}`],
          ["p", fmtP(permanova.raw_p)],
          ["Permutations", fmtNum(permanova.n_permutations)],
          ["Features", (permanova.features ?? []).join(", ") || "—"],
          ["Reason", permanova.reason ?? "—"],
        ]}
      />
      <div className="hint">
        PERMANOVA tests distance-geometry centroid differences and is not a pure covariance test.
      </div>

      <h4 style={{ fontSize: 13, marginTop: 14 }}>Joint PCA</h4>
      {pca.reason ? (
        <div className="muted">Not available: {pca.reason}</div>
      ) : (
        <KeyValues
          rows={[
            ["Components", fmtNum(pca.n_components)],
            [
              "Explained variance ratio",
              (pca.explained_variance_ratio ?? []).map((value) => fmtNum(value)).join(", ") || "—",
            ],
            ["Features", (pca.features ?? []).join(", ") || "—"],
            [
              "Rows per dataset",
              Object.entries(pca.n_per_dataset ?? {})
                .map(([name, count]) => `${name}: ${fmtNum(count)}`)
                .join(" · ") || "—",
            ],
          ]}
        />
      )}
    </Card>
  );
}

export default function ComparePage() {
  const { task } = useTask();
  const { query: describeQuery, partitions, target: configTarget } = useCohortPartitions();

  const [selectedState, setSelectedState] = useState<string[] | null>(null);
  const selected = useMemo(() => {
    const existing = new Set(partitions.map((partition) => partition.name));
    const base = selectedState === null ? defaultCohortSelection(partitions) : selectedState;
    return base.filter((name) => existing.has(name));
  }, [partitions, selectedState]);

  const [reference, setReference] = useState("");
  const effectiveReference =
    reference && selected.includes(reference) ? reference : (selected[0] ?? "");
  const [targetOverride, setTargetOverride] = useState("");
  const [correction, setCorrection] = useState<"bh" | "holm" | "none">("bh");
  const [alpha, setAlpha] = useState("0.05");
  const [seed, setSeed] = useState("0");
  const [maxRows, setMaxRows] = useState("5000");
  const [maxColumns, setMaxColumns] = useState("50");
  const [includeJoint, setIncludeJoint] = useState(false);
  const [includeSupport, setIncludeSupport] = useState(false);
  const [nPermutations, setNPermutations] = useState("200");

  const compare = useMutation({
    mutationFn: () =>
      compareCohort(task, {
        datasets: selected,
        reference: effectiveReference || null,
        target: targetOverride.trim() || null,
        correction,
        alpha: Number(alpha),
        seed: Number(seed),
        max_rows: maxRows.trim() === "" ? null : Number(maxRows),
        max_columns: Number(maxColumns),
        include_joint: includeJoint,
        include_support: includeSupport,
        n_permutations: Number(nPermutations),
      }),
  });

  const validationIssue =
    selected.length < 2
      ? "Select at least two partitions."
      : !positive(alpha)
        ? "Alpha must be a number in (0, 1)."
        : !nonNegativeInt(seed)
          ? "Seed must be a non-negative integer."
          : !positive(maxColumns)
            ? "Max columns must be positive."
            : maxRows.trim() !== "" && !positive(maxRows)
              ? "Max rows must be positive or empty."
              : !positive(nPermutations)
                ? "Permutations must be positive."
                : null;

  const data = compare.data;

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Dataset Compare</h1>
        </div>
        <EmptyState
          title="No task selected"
          hint="Pick a task in the top bar to compare its partitions in plaintext."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Dataset Compare</h1>
        <Badge tone="info">{task}</Badge>
        <div className="page-desc">
          Plaintext comparison of two or more partitions: schema, marginal tests with one
          family-wide correction, and optional joint-structure and support diagnostics.
        </div>
      </div>

      <PlaintextBanner>
        This page calls the client-side EDA API; no model is trained, compiled or executed.
      </PlaintextBanner>

      {describeQuery.isLoading && <Loading label="Loading partitions…" />}
      {describeQuery.isError && <ErrorNote error={describeQuery.error} />}

      <Card title="Analysis setup" sub="Partitions, reference baseline and multiplicity options">
        {partitions.length < 2 ? (
          <div className="warn-note">
            This task has fewer than two partitions. Upload a second partition on the Datasets page
            first.
          </div>
        ) : (
          <>
            <PartitionMultiSelect
              partitions={partitions}
              selected={selected}
              onChange={setSelectedState}
              label="Datasets to compare"
            />
            <div className="row">
              <div className="field">
                <label htmlFor="compare-reference">Reference baseline</label>
                <select
                  id="compare-reference"
                  value={effectiveReference}
                  onChange={(event) => setReference(event.target.value)}
                >
                  {selected.map((name) => (
                    <option key={name} value={name}>
                      {name}
                    </option>
                  ))}
                </select>
              </div>
              <div className="field">
                <label htmlFor="compare-target">Target override</label>
                <input
                  id="compare-target"
                  value={targetOverride}
                  placeholder={configTarget || "task target"}
                  onChange={(event) => setTargetOverride(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="compare-correction">Correction</label>
                <select
                  id="compare-correction"
                  value={correction}
                  onChange={(event) =>
                    setCorrection(event.target.value as "bh" | "holm" | "none")
                  }
                >
                  <option value="bh">BH</option>
                  <option value="holm">Holm</option>
                  <option value="none">none</option>
                </select>
              </div>
              <div className="field">
                <label htmlFor="compare-alpha">Alpha</label>
                <input
                  id="compare-alpha"
                  value={alpha}
                  onChange={(event) => setAlpha(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="compare-seed">Seed</label>
                <input
                  id="compare-seed"
                  value={seed}
                  onChange={(event) => setSeed(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="compare-max-rows">Max rows</label>
                <input
                  id="compare-max-rows"
                  value={maxRows}
                  onChange={(event) => setMaxRows(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="compare-max-columns">Max columns</label>
                <input
                  id="compare-max-columns"
                  value={maxColumns}
                  onChange={(event) => setMaxColumns(event.target.value)}
                />
              </div>
            </div>
            <div className="row" style={{ alignItems: "center" }}>
              <label className="check-list">
                <input
                  type="checkbox"
                  checked={includeJoint}
                  onChange={(event) => setIncludeJoint(event.target.checked)}
                />
                include joint structure
              </label>
              <label className="check-list">
                <input
                  type="checkbox"
                  checked={includeSupport}
                  onChange={(event) => setIncludeSupport(event.target.checked)}
                />
                include support and novelty
              </label>
              <div className="field" style={{ marginBottom: 0, width: 140 }}>
                <label htmlFor="compare-permutations">Permutations</label>
                <input
                  id="compare-permutations"
                  value={nPermutations}
                  disabled={!includeJoint && !includeSupport}
                  onChange={(event) => setNPermutations(event.target.value)}
                />
              </div>
            </div>
            <div className="row" style={{ marginTop: 12, alignItems: "center" }}>
              <button
                type="button"
                className="btn primary"
                disabled={Boolean(validationIssue) || compare.isPending}
                onClick={() => compare.mutate()}
              >
                {compare.isPending ? "Comparing…" : "Compare datasets"}
              </button>
              {validationIssue && <span className="hint">{validationIssue}</span>}
            </div>
          </>
        )}
        {compare.isError && <ErrorNote error={compare.error} />}
      </Card>

      {data && (
        <>
          <Card title="Overview" sub={`Generated ${data.generated_at ?? "—"} · reference ${data.reference}`}>
            <KeyValues
              rows={[
                ["Reference baseline", data.reference],
                ["Target", data.target ?? "—"],
                ["Correction / alpha", `${data.marginal.correction} / ${fmtNum(data.marginal.alpha)}`],
                ["Pairwise family size", fmtNum(data.marginal.family_size)],
                ["Omnibus family size", fmtNum(data.marginal.omnibus_family_size)],
                [
                  "Flagged pairs",
                  `${data.marginal.flags.length} (major/medium: ${
                    data.marginal.flags.filter((row) => hasMajorFlag(row.flags)).length
                  })`,
                ],
              ]}
            />
            <Table
              columns={["Dataset", "Rows", "Columns", "Duplicate rows", "Duplicate rate", "Schema hash"]}
              rows={data.overview}
              keyOf={(row) => row.dataset}
              render={(row) => cells(
                <code>{row.dataset}</code>,
                <span>{fmtNum(row.rows)}</span>,
                <span>{fmtNum(row.columns)}</span>,
                <span>{fmtNum(row.duplicate_rows)}</span>,
                <span>{fmtShare(row.duplicate_rate)}</span>,
                <code title={row.schema_hash}>{shortHash(row.schema_hash)}</code>,
              )}
            />
          </Card>

          {schemaSection(data.schema, data.datasets)}
          {marginalSection(data.marginal, data.datasets)}
          {data.joint && jointSection(data.joint)}

          {data.support && (
            <Card
              title="Support and novelty"
              sub="Ordered-pair kNN support on complete-case numeric rows"
            >
              <Table
                columns={[
                  "Source",
                  "Target",
                  "Features",
                  "Outside rate",
                  "Source NN p95",
                  "Target median",
                  "kNN mean median",
                  "Reason",
                ]}
                rows={data.support.support}
                keyOf={(row, index) => `${row.source}:${row.target}:${index}`}
                render={(row) => cells(
                  <span>{row.source}</span>,
                  <span>{row.target}</span>,
                  <span>{(row.features ?? []).join(", ")}</span>,
                  <span>{fmtShare(row.outside_rate)}</span>,
                  <span>{fmtNum(row.source_nn_p95)}</span>,
                  <span>{fmtNum(row.target_to_source_quantiles?.median)}</span>,
                  <span>{fmtNum(row.target_knn_mean_quantiles?.median)}</span>,
                  <span>{row.reason ?? "—"}</span>,
                )}
                empty="No support entries were produced."
              />
            </Card>
          )}

          <Card title="Provenance" sub="Caps and seeded sampling recorded by the analysis">
            <KeyValues
              rows={[
                [
                  "Seed",
                  fmtNum(asRecord(asRecord(data.provenance).marginal).seed),
                ],
                [
                  "Row / column caps",
                  `${fmtNum(asRecord(asRecord(data.provenance).marginal).max_rows)} / ${fmtNum(
                    asRecord(asRecord(data.provenance).marginal).max_columns,
                  )}`,
                ],
                [
                  "Bootstrap / MC reps",
                  `${fmtNum(asRecord(asRecord(data.provenance).marginal).bootstrap)} / ${fmtNum(
                    asRecord(asRecord(data.provenance).marginal).mc_reps,
                  )}`,
                ],
                [
                  "Joint permutations / caps",
                  `${fmtNum(asRecord(data.joint?.provenance).n_permutations)} / ${fmtNum(
                    asRecord(data.joint?.provenance).kernel_max_rows,
                  )}`,
                ],
                [
                  "Support k / cap",
                  `${fmtNum(asRecord(data.support?.provenance).k)} / ${fmtNum(
                    asRecord(data.support?.provenance).max_support_rows,
                  )}`,
                ],
              ]}
            />
          </Card>

          <Card title="Claims and limitations">
            <ul style={{ margin: 0, paddingLeft: 18, fontSize: 13 }}>
              {(data.marginal.caveats ?? []).map((caveat) => (
                <li key={caveat}>{caveat}</li>
              ))}
              <li>
                Plaintext, client-side EDA only: no model was trained, compiled or executed and no
                FHE claim is made.
              </li>
              <li>
                A non-significant test is not evidence of equality; equivalence needs explicit
                bounds.
              </li>
            </ul>
          </Card>
        </>
      )}
    </div>
  );
}

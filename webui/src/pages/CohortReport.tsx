/**
 * Cohort Report page: plaintext multi-partition report over
 * `GET /api/datasets/{task}/cohort-report`. Generates a Markdown preview via
 * `fmt=json` and downloads `.md` (client-side), `.zip` (LaTeX source, figures,
 * results JSON) and `.pdf` (LuaLaTeX; 503 surfaced when unavailable).
 */

import { useMemo, useState } from "react";
import { useMutation } from "@tanstack/react-query";

import { cohortReportArchive, cohortReportJson } from "../api";
import type { CohortReportParams } from "../api";
import { Badge, Card, EmptyState, ErrorNote, KeyValues, Loading, fmtNum } from "../components/ui";
import { useTask } from "../layout/tasks";
import {
  defaultCohortSelection,
  downloadText,
  fmtP,
  useCohortPartitions,
} from "./cohortHelpers";
import { PartitionMultiSelect, PlaintextBanner } from "./cohortShared";
import { downloadBlob } from "../components/ui";

function positive(value: string): boolean {
  const parsed = Number(value);
  return Number.isFinite(parsed) && parsed > 0;
}

export default function CohortReportPage() {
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

  const [includeLinkage, setIncludeLinkage] = useState(false);
  const names = useMemo(() => partitions.map((partition) => partition.name), [partitions]);
  const [linkageLeftState, setLinkageLeftState] = useState("");
  const [linkageRightState, setLinkageRightState] = useState("");
  const linkageLeft = names.includes(linkageLeftState)
    ? linkageLeftState
    : (names[0] ?? "");
  const linkageRight = names.includes(linkageRightState) && linkageRightState !== linkageLeft
    ? linkageRightState
    : (names.find((name) => name !== linkageLeft) ?? "");
  const [leftKey, setLeftKey] = useState("");
  const [rightKey, setRightKey] = useState("");

  const [downloadedName, setDownloadedName] = useState<string | null>(null);

  const params: CohortReportParams = useMemo(() => {
    const base: CohortReportParams = {
      datasets: selected.join(","),
      reference: effectiveReference || undefined,
      target: targetOverride.trim() || undefined,
      fmt: "json",
      alpha: Number(alpha),
      correction,
      max_rows: maxRows.trim() === "" ? null : Number(maxRows),
      max_columns: Number(maxColumns),
      seed: Number(seed),
      include_joint: includeJoint,
      include_support: includeSupport,
      n_permutations: Number(nPermutations),
    };
    if (includeLinkage && linkageLeft && linkageRight) {
      base.left = linkageLeft;
      base.right = linkageRight;
      if (leftKey.trim()) base.left_key = leftKey.trim();
      if (rightKey.trim()) base.right_key = rightKey.trim();
    }
    return base;
  }, [
    selected,
    effectiveReference,
    targetOverride,
    alpha,
    correction,
    maxRows,
    maxColumns,
    seed,
    includeJoint,
    includeSupport,
    nPermutations,
    includeLinkage,
    linkageLeft,
    linkageRight,
    leftKey,
    rightKey,
  ]);

  const preview = useMutation({
    mutationFn: () => cohortReportJson(task, params),
  });

  const zipDownload = useMutation({
    mutationFn: () => cohortReportArchive(task, "zip", params),
    onSuccess: (response) => {
      const filename = response.filename ?? `cohort-${task}.zip`;
      downloadBlob(filename, response.blob);
      setDownloadedName(filename);
    },
  });

  const pdfDownload = useMutation({
    mutationFn: () => cohortReportArchive(task, "pdf", params),
    onSuccess: (response) => {
      const filename = response.filename ?? `cohort-${task}.pdf`;
      downloadBlob(filename, response.blob);
      setDownloadedName(filename);
    },
  });

  const linkageKeyIssue =
    includeLinkage && (leftKey.trim() !== "") !== (rightKey.trim() !== "");
  const validationIssue =
    selected.length < 2
      ? "Select at least two partitions."
      : !positive(alpha)
        ? "Alpha must be a number in (0, 1)."
        : !Number.isInteger(Number(seed))
          ? "Seed must be an integer."
          : !positive(maxColumns)
            ? "Max columns must be positive."
            : maxRows.trim() !== "" && !positive(maxRows)
              ? "Max rows must be positive or empty."
              : !positive(nPermutations)
                ? "Permutations must be positive."
                : includeLinkage && (!linkageLeft || !linkageRight || linkageLeft === linkageRight)
                  ? "Select two different partitions for the linkage section."
                  : linkageKeyIssue
                    ? "Provide both linkage keys or neither."
                    : null;

  const payload = preview.data?.payload;
  const markdown = preview.data?.markdown ?? "";

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Cohort Report</h1>
        </div>
        <EmptyState
          title="No task selected"
          hint="Pick a task in the top bar to generate a multi-partition cohort report."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Cohort Report</h1>
        <Badge tone="info">{task}</Badge>
        <div className="page-desc">
          Deterministic Markdown report over two or more partitions, exportable as Markdown,
          LaTeX source ZIP and PDF. The same JSON payload feeds every export.
        </div>
      </div>

      <PlaintextBanner>
        Reports are plaintext, client-side EDA; PDF compilation needs LuaLaTeX on the server and
        returns 503 when it is unavailable.
      </PlaintextBanner>

      {describeQuery.isLoading && <Loading label="Loading partitions…" />}
      {describeQuery.isError && <ErrorNote error={describeQuery.error} />}

      <Card title="Report setup" sub="Datasets, analysis options and optional linkage section">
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
              label="Datasets to include"
            />
            <div className="row">
              <div className="field">
                <label htmlFor="report-reference">Reference baseline</label>
                <select
                  id="report-reference"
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
                <label htmlFor="report-target">Target override</label>
                <input
                  id="report-target"
                  value={targetOverride}
                  placeholder={configTarget || "task target"}
                  onChange={(event) => setTargetOverride(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="report-correction">Correction</label>
                <select
                  id="report-correction"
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
                <label htmlFor="report-alpha">Alpha</label>
                <input
                  id="report-alpha"
                  value={alpha}
                  onChange={(event) => setAlpha(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="report-seed">Seed</label>
                <input
                  id="report-seed"
                  value={seed}
                  onChange={(event) => setSeed(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="report-max-rows">Max rows</label>
                <input
                  id="report-max-rows"
                  value={maxRows}
                  onChange={(event) => setMaxRows(event.target.value)}
                />
              </div>
              <div className="field">
                <label htmlFor="report-max-columns">Max columns</label>
                <input
                  id="report-max-columns"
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
                <label htmlFor="report-permutations">Permutations</label>
                <input
                  id="report-permutations"
                  value={nPermutations}
                  disabled={!includeJoint && !includeSupport}
                  onChange={(event) => setNPermutations(event.target.value)}
                />
              </div>
            </div>

            <hr className="divider" />
            <label className="check-list">
              <input
                type="checkbox"
                checked={includeLinkage}
                onChange={(event) => setIncludeLinkage(event.target.checked)}
              />
              include linkage section
            </label>
            {includeLinkage && (
              <div style={{ marginTop: 8 }}>
                <div className="row">
                  <div className="field">
                    <label htmlFor="report-left">Left partition</label>
                    <select
                      id="report-left"
                      value={linkageLeft}
                      onChange={(event) => setLinkageLeftState(event.target.value)}
                    >
                      {partitions.map((partition) => (
                        <option key={partition.name} value={partition.name}>
                          {partition.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="report-right">Right partition</label>
                    <select
                      id="report-right"
                      value={linkageRight}
                      onChange={(event) => setLinkageRightState(event.target.value)}
                    >
                      {partitions.map((partition) => (
                        <option key={partition.name} value={partition.name}>
                          {partition.name}
                        </option>
                      ))}
                    </select>
                  </div>
                  <div className="field">
                    <label htmlFor="report-left-key">Left key (optional)</label>
                    <input
                      id="report-left-key"
                      value={leftKey}
                      placeholder="id or region,code"
                      onChange={(event) => setLeftKey(event.target.value)}
                    />
                  </div>
                  <div className="field">
                    <label htmlFor="report-right-key">Right key (optional)</label>
                    <input
                      id="report-right-key"
                      value={rightKey}
                      placeholder="id or region,code"
                      onChange={(event) => setRightKey(event.target.value)}
                    />
                  </div>
                </div>
              </div>
            )}

            <div className="row" style={{ marginTop: 12, alignItems: "center" }}>
              <button
                type="button"
                className="btn primary"
                disabled={Boolean(validationIssue) || preview.isPending}
                onClick={() => preview.mutate()}
              >
                {preview.isPending ? "Generating…" : "Generate Markdown preview"}
              </button>
              <button
                type="button"
                className="btn"
                disabled={Boolean(validationIssue) || !preview.data}
                onClick={() => {
                  const filename = `cohort-${task}.md`;
                  downloadText(filename, markdown);
                  setDownloadedName(filename);
                }}
              >
                Download .md
              </button>
              <button
                type="button"
                className="btn"
                disabled={Boolean(validationIssue) || zipDownload.isPending}
                onClick={() => zipDownload.mutate()}
              >
                {zipDownload.isPending ? "Packaging…" : "Download source .zip"}
              </button>
              <button
                type="button"
                className="btn"
                disabled={Boolean(validationIssue) || pdfDownload.isPending}
                onClick={() => pdfDownload.mutate()}
              >
                {pdfDownload.isPending ? "Compiling PDF…" : "Download .pdf"}
              </button>
              {downloadedName && <Badge tone="ok">Downloaded {downloadedName}</Badge>}
            </div>
            {validationIssue && <div className="hint" style={{ marginTop: 8 }}>{validationIssue}</div>}
            <div className="hint" style={{ marginTop: 8 }}>
              PDF export compiles the LaTeX source with LuaLaTeX and can take tens of seconds; the
              page stays responsive and reports a 503 when LuaLaTeX is missing.
            </div>
          </>
        )}
        {preview.isError && <ErrorNote error={preview.error} />}
        {zipDownload.isError && <ErrorNote error={zipDownload.error} />}
        {pdfDownload.isError && <ErrorNote error={pdfDownload.error} />}
      </Card>

      {preview.data && (
        <Card
          title="Report preview"
          sub={`${markdown.length} Markdown characters · mode ${preview.data.mode}`}
          actions={
            payload?.generated_at ? (
              <span className="muted" style={{ fontSize: 12 }}>
                Generated {payload.generated_at}
              </span>
            ) : undefined
          }
        >
          <KeyValues
            rows={[
              ["Datasets", (payload?.datasets ?? selected).join(", ")],
              ["Reference", payload?.reference ?? effectiveReference],
              ["Target", payload?.target ?? "—"],
              ["Correction / family size", `${payload?.marginal?.correction ?? "—"} / ${fmtNum(payload?.marginal?.family_size)}`],
              [
                "Flagged pairs",
                fmtNum(payload?.marginal?.flags?.length ?? 0),
              ],
              ["Linkage included", includeLinkage ? `${linkageLeft} → ${linkageRight}` : "no"],
            ]}
          />
          <pre
            style={{
              marginTop: 12,
              maxHeight: 520,
              overflow: "auto",
              whiteSpace: "pre-wrap",
              fontSize: 12,
              lineHeight: 1.45,
              background: "var(--panel-2)",
              border: "1px solid var(--border)",
              borderRadius: 8,
              padding: 12,
            }}
          >
            {markdown}
          </pre>
          <div className="hint" style={{ marginTop: 8 }}>
            Preview is the raw Markdown export. The ZIP contains the same Markdown, the LaTeX
            source, results JSON and figures; the PDF is compiled from that source.
            {payload?.marginal?.alpha !== undefined && <> Alpha: {fmtP(payload.marginal.alpha)}.</>}
          </div>
        </Card>
      )}
    </div>
  );
}

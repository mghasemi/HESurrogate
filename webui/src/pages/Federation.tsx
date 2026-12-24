/**
 * Federation page (plan F6.4): restricted `.modelcard` imports, plaintext aggregation
 * drafts with optional one-shot Gaussian DP, provenance inspection, and the hand-off to
 * the normal bundle compile route (`federation_aggregation=<id>`).
 *
 * No encryption happens in the browser: private keys and plaintext features never leave
 * the client; a compiled draft becomes a regular FHE bundle that clients fetch specs for
 * and infer against on the Evaluation Keys / Encrypted Inference pages.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import {
  aggregateFederation,
  compileStatus,
  compileVersion,
  getFederationAggregation,
  listFederationAggregations,
  listFederationImports,
  uploadModelCard,
} from "../api";
import type {
  FederationAggregateRequest,
  FederationAggregationDetail,
  FederationAggregationSummary,
  FederationDpBlock,
  FederationImportRecord,
  FederationStrategy,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  StatusBadge,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TERMINAL = new Set(["completed", "failed", "cancelled", "timed_out", "interrupted"]);

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function fmtBytes(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KiB (${value} B)`;
  return `${(value / (1024 * 1024)).toFixed(2)} MiB (${value} B)`;
}

function shortHash(value: unknown): string {
  if (typeof value !== "string" || !value) return "—";
  return value.length > 12 ? `${value.slice(0, 12)}…` : value;
}

function isDpBlock(value: unknown): value is FederationDpBlock {
  return !!value && typeof value === "object" && !Array.isArray(value);
}

function dpLabel(value: unknown): string {
  if (!isDpBlock(value)) return "DP: none";
  const epsilon = typeof value.epsilon === "number" ? value.epsilon : null;
  const delta = typeof value.delta === "number" ? value.delta : null;
  if (epsilon === null && delta === null) return "DP: enabled";
  return `DP: ε=${epsilon ?? "—"}, δ=${delta ?? "—"}`;
}

function DpBadge({ dp }: { dp: unknown }) {
  const block = isDpBlock(dp);
  return (
    <Badge
      tone={block ? "info" : "muted"}
      title={block ? "One-shot Gaussian DP on the released averaged parameters" : "No DP"}
    >
      {dpLabel(dp)}
    </Badge>
  );
}

function positiveNumber(text: string): number | null {
  if (!text.trim()) return null;
  const value = Number(text);
  return Number.isFinite(value) && value > 0 ? value : null;
}

function aggregationDp(detail: FederationAggregationDetail | undefined): unknown {
  if (!detail) return null;
  if (detail.dp !== undefined) return detail.dp;
  return asRecord(detail.federation).dp;
}

export default function Federation() {
  const { task } = useTask();
  const queryClient = useQueryClient();

  const [file, setFile] = useState<File | null>(null);
  const [uploadNonce, setUploadNonce] = useState(0);
  const [selectedImportIds, setSelectedImportIds] = useState<string[] | null>(null);
  const [strategy, setStrategy] = useState<FederationStrategy>("mean");
  const [weights, setWeights] = useState<Record<string, string>>({});
  const [dpEnabled, setDpEnabled] = useState(false);
  const [dpEpsilon, setDpEpsilon] = useState("1");
  const [dpDelta, setDpDelta] = useState("1e-5");
  const [dpClip, setDpClip] = useState("1");
  const [selectedAggregationId, setSelectedAggregationId] = useState("");
  const [compileVersionName, setCompileVersionName] = useState("");
  const [compilePartition, setCompilePartition] = useState("");
  const [compileCalibration, setCompileCalibration] = useState("calibration");
  const [compileJobId, setCompileJobId] = useState<string | null>(null);

  const importsQ = useQuery({
    queryKey: ["federation-imports", task],
    queryFn: () => listFederationImports(task),
    enabled: !!task,
    retry: false,
  });
  const aggregationsQ = useQuery({
    queryKey: ["federation-aggregations", task],
    queryFn: () => listFederationAggregations(task),
    enabled: !!task,
    retry: false,
  });
  const detailQ = useQuery({
    queryKey: ["federation-aggregation", task, selectedAggregationId],
    queryFn: () => getFederationAggregation(task, selectedAggregationId),
    enabled: !!task && !!selectedAggregationId,
    retry: false,
  });
  const compileJobQ = useQuery({
    queryKey: ["federation-compile", task, compileJobId],
    queryFn: () => compileStatus(task, compileJobId as string),
    enabled: !!task && !!compileJobId,
    retry: false,
    refetchInterval: (query) => {
      const status = query.state.data?.status;
      return status && TERMINAL.has(status) ? false : 1500;
    },
  });

  const uploadMutation = useMutation({
    mutationFn: (chosen: File) => uploadModelCard(task, chosen),
    onSuccess: () => {
      setFile(null);
      setUploadNonce((value) => value + 1);
      setSelectedImportIds(null);
      void queryClient.invalidateQueries({ queryKey: ["federation-imports", task] });
    },
  });

  const imports: FederationImportRecord[] = useMemo(
    () => importsQ.data?.imports ?? [],
    [importsQ.data],
  );
  const selectedIds = useMemo(() => {
    const known = new Set(imports.map((item) => item.import_id));
    if (selectedImportIds === null) return imports.map((item) => item.import_id);
    return selectedImportIds.filter((id) => known.has(id));
  }, [imports, selectedImportIds]);
  const selectedImports = useMemo(
    () => imports.filter((item) => selectedIds.includes(item.import_id)),
    [imports, selectedIds],
  );

  const parsedWeights = useMemo(() => {
    const result: Record<string, number> = {};
    for (const item of selectedImports) {
      const raw = weights[item.import_id] ?? "1";
      const value = positiveNumber(raw);
      if (value === null) return null;
      const party = item.party_id || item.import_id;
      result[party] = value;
    }
    return result;
  }, [weights, selectedImports]);

  const dpValues = useMemo(() => {
    const epsilon = positiveNumber(dpEpsilon);
    const delta = positiveNumber(dpDelta);
    const clip = positiveNumber(dpClip);
    if (epsilon === null || delta === null || clip === null) return null;
    if (delta >= 0.1) return null;
    return { epsilon, delta, clip_norm: clip };
  }, [dpEpsilon, dpDelta, dpClip]);

  const forestDpBlocked = strategy === "forest_union" && dpEnabled;
  const weightsValid = strategy !== "sample_weighted" || parsedWeights !== null;
  const dpValid = !dpEnabled || (dpValues !== null && !forestDpBlocked);
  const canAggregate =
    selectedIds.length >= 2 &&
    weightsValid &&
    dpValid &&
    !uploadMutation.isPending;

  const aggregateMutation = useMutation({
    mutationFn: () => {
      const body: FederationAggregateRequest = {
        strategy,
        import_ids: selectedIds,
        preprocessor: { kind: "identity" },
        dp: dpEnabled && dpValues
          ? { enabled: true, ...dpValues }
          : { enabled: false },
        n_bits: 4,
      };
      if (strategy === "sample_weighted" && parsedWeights) {
        body.weights = parsedWeights;
      }
      return aggregateFederation(task, body);
    },
    onSuccess: (result) => {
      setSelectedAggregationId(result.aggregation_id);
      setCompileJobId(null);
      setCompileVersionName(`fed-${result.aggregation_id}`);
      void queryClient.invalidateQueries({
        queryKey: ["federation-aggregations", task],
      });
    },
  });

  const detail = detailQ.data;
  const effectiveCompileVersion =
    compileVersionName || (selectedAggregationId ? `fed-${selectedAggregationId}` : "");
  const effectiveCompilePartition =
    compilePartition ||
    (typeof detail?.partition?.name === "string" ? detail.partition.name : "train");
  const effectiveCompileCalibration = compileCalibration || "calibration";

  const compileMutation = useMutation({
    mutationFn: () =>
      compileVersion(task, effectiveCompileVersion.trim(), {
        federation_aggregation: selectedAggregationId,
        partition: effectiveCompilePartition.trim() || "train",
        calibration_partition: effectiveCompileCalibration.trim() || "calibration",
        n_verify_samples: 3,
      }),
    onSuccess: (submission) => {
      setCompileJobId(submission.job_id);
      void queryClient.invalidateQueries({ queryKey: ["jobs"] });
    },
  });

  const aggregations: FederationAggregationSummary[] =
    aggregationsQ.data?.aggregations ?? [];
  const compileJob = compileJobQ.data;
  const compileResult = asRecord(compileJob?.result);

  const inspect = (aggregationId: string) => {
    setSelectedAggregationId(aggregationId);
    setCompileJobId(null);
    setCompileVersionName("");
    setCompilePartition("");
    setCompileCalibration("calibration");
    compileMutation.reset();
  };

  const toggleImport = (importId: string) => {
    setSelectedImportIds(
      selectedIds.includes(importId)
        ? selectedIds.filter((id) => id !== importId)
        : [...selectedIds, importId],
    );
  };

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Federation</h1>
        </div>
        <EmptyState
          title="No task selected"
          hint="Pick a task in the top bar to import party model cards and aggregate them."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Federation</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Import restricted party <span className="mono-cell">.modelcard</span> archives,
          aggregate them in plaintext (optionally with one-shot Gaussian DP), inspect the
          provenance, and compile a draft into a normal FHE bundle. No encryption happens in
          the browser; private keys and plaintext features stay on the client.
        </p>
      </div>

      <Card
        title="Party imports"
        sub="POST /api/federation/{task}/imports — validated JSON + .npz only (no pickle/joblib); schema and file failures are surfaced below."
      >
        <div className="row" style={{ alignItems: "flex-end" }}>
          <div className="field" style={{ flex: "1 1 280px" }}>
            <label htmlFor="fed-card-file">Model card (.modelcard)</label>
            <input
              key={uploadNonce}
              id="fed-card-file"
              type="file"
              accept=".modelcard,application/zip,application/octet-stream"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            disabled={!file || uploadMutation.isPending}
            onClick={() => {
              if (file) uploadMutation.mutate(file);
            }}
          >
            {uploadMutation.isPending ? "Importing…" : "Import model card"}
          </button>
        </div>
        {uploadMutation.isError && (
          <div style={{ marginTop: 10 }}>
            <ErrorNote error={uploadMutation.error} />
          </div>
        )}
        {uploadMutation.isSuccess && (
          <div className="ok-note" role="status" style={{ marginTop: 10 }}>
            Imported <span className="mono-cell">{String(asRecord(uploadMutation.data).party_id)}</span>{" "}
            ({String(asRecord(uploadMutation.data).family)}) as import{" "}
            <span className="mono-cell">{String(asRecord(uploadMutation.data).import_id)}</span>.
          </div>
        )}
        {importsQ.isLoading && <Loading label="Loading imports…" />}
        {importsQ.isError && <ErrorNote error={importsQ.error} />}
        <Table
          columns={["Party", "Family", "Schema hash", "Bytes", "Uploader", "Uploaded", ""]}
          rows={imports}
          keyOf={(row) => row.import_id}
          empty="No model cards imported yet."
          render={(row) => [
            <span className="mono-cell" key="party">
              {row.party_id ?? "—"}
              <div className="muted">{row.import_id}</div>
            </span>,
            <span key="family">{row.family ?? "—"}</span>,
            <span className="mono-cell" key="schema" title={row.schema_sha256 ?? ""}>
              {shortHash(row.schema_sha256)}
            </span>,
            <span key="bytes">{fmtBytes(row.bytes)}</span>,
            <span key="uploader">{row.uploader ?? "—"}</span>,
            <span key="uploaded">{row.uploaded_at ?? "—"}</span>,
            <label key="select" className="check" title="Include this import in aggregation">
              <input
                type="checkbox"
                aria-label={`Include ${row.party_id ?? row.import_id}`}
                checked={selectedIds.includes(row.import_id)}
                onChange={() => toggleImport(row.import_id)}
              />
              include
            </label>,
          ]}
        />
      </Card>

      <Card
        title="Aggregate party models"
        sub="POST /api/federation/{task}/aggregate — coordinator plaintext; an immutable draft is written (federation.json, aggregated.modelcard, preprocessor.joblib)."
      >
        <div className="row">
          <div className="field" style={{ flex: "1 1 220px" }}>
            <label htmlFor="fed-strategy">Aggregation strategy</label>
            <select
              id="fed-strategy"
              value={strategy}
              onChange={(event) => setStrategy(event.target.value as FederationStrategy)}
            >
              <option value="mean">mean — average linear parameters</option>
              <option value="sample_weighted">sample_weighted — weighted linear average</option>
              <option value="forest_union">forest_union — union of trees</option>
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 280px" }}>
            <label htmlFor="fed-dp-enabled" className="check">
              <input
                id="fed-dp-enabled"
                type="checkbox"
                checked={dpEnabled}
                onChange={(event) => setDpEnabled(event.target.checked)}
              />
              Enable differential privacy (one-shot Gaussian on released parameters)
            </label>
            <div className="muted">
              {selectedIds.length} of {imports.length} import(s) selected
            </div>
          </div>
        </div>

        {strategy === "sample_weighted" && (
          <div className="row" style={{ marginTop: 10 }}>
            {selectedImports.map((item) => {
              const key = item.import_id;
              const label = item.party_id || item.import_id;
              return (
                <div className="field" style={{ flex: "1 1 180px" }} key={key}>
                  <label htmlFor={`fed-weight-${key}`}>Weight for {label}</label>
                  <input
                    id={`fed-weight-${key}`}
                    type="number"
                    min="0"
                    step="any"
                    value={weights[key] ?? "1"}
                    onChange={(event) =>
                      setWeights((current) => ({ ...current, [key]: event.target.value }))
                    }
                  />
                </div>
              );
            })}
            {parsedWeights === null && (
              <div className="error-note" role="alert" style={{ alignSelf: "flex-end" }}>
                Every selected party needs a finite positive weight.
              </div>
            )}
          </div>
        )}

        {dpEnabled && (
          <div className="warn-note" role="note" style={{ marginTop: 12 }}>
            <strong>DP scope and limits:</strong> one-shot analytic Gaussian noise on the
            released averaged parameter vector under a single release. It is not per-row local
            DP, not DP-SGD, not DP trees, and not secure aggregation; the coordinator still
            sees each party&apos;s plaintext model state, and repeated aggregations are separate
            releases without composition accounting. DP is refused with{" "}
            <span className="mono-cell">forest_union</span>.
            <div className="row" style={{ marginTop: 10 }}>
              <div className="field" style={{ flex: "1 1 160px" }}>
                <label htmlFor="fed-dp-epsilon">Epsilon (ε)</label>
                <input
                  id="fed-dp-epsilon"
                  type="number"
                  min="0"
                  step="any"
                  value={dpEpsilon}
                  onChange={(event) => setDpEpsilon(event.target.value)}
                />
              </div>
              <div className="field" style={{ flex: "1 1 160px" }}>
                <label htmlFor="fed-dp-delta">Delta (δ, must be &lt; 0.1)</label>
                <input
                  id="fed-dp-delta"
                  type="number"
                  min="0"
                  step="any"
                  value={dpDelta}
                  onChange={(event) => setDpDelta(event.target.value)}
                />
              </div>
              <div className="field" style={{ flex: "1 1 160px" }}>
                <label htmlFor="fed-dp-clip">Clip norm (C)</label>
                <input
                  id="fed-dp-clip"
                  type="number"
                  min="0"
                  step="any"
                  value={dpClip}
                  onChange={(event) => setDpClip(event.target.value)}
                />
              </div>
            </div>
            {forestDpBlocked && (
              <div className="error-note" role="alert" style={{ marginTop: 8 }}>
                DP is not supported with forest_union in v1 (no DP tree mechanism).
              </div>
            )}
            {!forestDpBlocked && dpValues === null && (
              <div className="error-note" role="alert" style={{ marginTop: 8 }}>
                Epsilon, delta and clip norm must be finite and positive (delta &lt; 0.1).
              </div>
            )}
          </div>
        )}

        <div className="row" style={{ marginTop: 12 }}>
          <button
            type="button"
            className="btn primary"
            disabled={!canAggregate || aggregateMutation.isPending}
            onClick={() => aggregateMutation.mutate()}
          >
            {aggregateMutation.isPending
              ? "Aggregating in child process…"
              : "Create aggregation draft"}
          </button>
          {selectedIds.length < 2 && (
            <span className="muted">Select at least two imports to aggregate.</span>
          )}
        </div>
        {aggregateMutation.isError && (
          <div style={{ marginTop: 10 }}>
            <ErrorNote error={aggregateMutation.error} />
          </div>
        )}
        {aggregateMutation.isSuccess && (
          <div className="ok-note" role="status" style={{ marginTop: 10 }}>
            Draft{" "}
            <span className="mono-cell">{aggregateMutation.data.aggregation_id}</span> created
            ({String(aggregateMutation.data.strategy)},{" "}
            {String(aggregateMutation.data.n_parties)} parties,{" "}
            {dpLabel(aggregationDp(aggregateMutation.data))}).
          </div>
        )}
      </Card>

      <Card
        title="Aggregation drafts"
        sub="GET /api/federation/{task}/aggregations — metadata newest first; select a draft to inspect provenance and compile it."
      >
        {aggregationsQ.isLoading && <Loading label="Loading aggregation drafts…" />}
        {aggregationsQ.isError && <ErrorNote error={aggregationsQ.error} />}
        <Table
          columns={["Draft", "Strategy", "Parties", "Bits", "DP", "Created", ""]}
          rows={aggregations}
          keyOf={(row) => row.aggregation_id}
          empty="No aggregation drafts yet."
          render={(row) => [
            <span className="mono-cell" key="id">
              {row.aggregation_id}
            </span>,
            <span key="strategy">{row.strategy ?? "—"}</span>,
            <span key="parties">
              {(row.party_ids ?? []).join(", ") || "—"}
              <div className="muted">{row.n_parties ?? 0} party(ies)</div>
            </span>,
            <span key="bits">{row.n_bits ?? "—"}</span>,
            <span key="dp">
              <DpBadge dp={row.dp} />
            </span>,
            <span key="created">{row.created_at ?? "—"}</span>,
            <button
              type="button"
              key="inspect"
              className="btn"
              onClick={() => inspect(row.aggregation_id)}
            >
              Inspect
            </button>,
          ]}
        />
      </Card>

      {selectedAggregationId && (
        <Card
          title={`Draft ${selectedAggregationId}`}
          sub="GET /api/federation/{task}/aggregations/{id} — provenance block and compile hand-off."
          actions={<DpBadge dp={aggregationDp(detail)} />}
        >
          {detailQ.isLoading && <Loading label="Loading draft provenance…" />}
          {detailQ.isError && <ErrorNote error={detailQ.error} />}
          {detail && (
            <div className="stack">
              <KeyValues
                rows={[
                  ["Aggregation id", <span className="mono-cell" key="id">{detail.aggregation_id}</span>],
                  ["Strategy", detail.strategy ?? "—"],
                  ["Parties", detail.party_ids?.join(", ") || "—"],
                  ["Schema SHA-256", <span className="mono-cell" key="schema">{detail.schema_sha256 ?? "—"}</span>],
                  ["Preprocessor SHA-256", <span className="mono-cell" key="pre">{detail.preprocessor_sha256 ?? "—"}</span>],
                  ["Preprocessor policy", asRecord(detail.preprocessor_policy).kind ? String(asRecord(detail.preprocessor_policy).kind) : "—"],
                  ["n_bits", fmtNum(detail.n_bits)],
                  ["Differential privacy", <DpBadge dp={aggregationDp(detail)} key="dp" />],
                  ["Created", detail.created_at ?? "—"],
                  ["Files", (detail.files ?? []).join(", ") || "—"],
                ]}
              />
              {isDpBlock(aggregationDp(detail)) && (
                <div className="muted">
                  σ = {fmtNum((aggregationDp(detail) as FederationDpBlock).sigma, 6)}, achieved
                  ε = {fmtNum(asRecord((aggregationDp(detail) as FederationDpBlock).check).achieved_epsilon, 6)};
                  one-shot Gaussian release only.
                </div>
              )}
              <details>
                <summary>Provenance JSON preview (federation.json)</summary>
                <pre>{JSON.stringify(detail.federation ?? detail, null, 2)}</pre>
              </details>

              <Card
                title="Compile draft into a bundle"
                sub="POST /api/bundles/{task}/{version}/compile with federation_aggregation=<draft id>; the manifest carries configuration.federation."
              >
                <div className="row">
                  <div className="field" style={{ flex: "1 1 220px" }}>
                    <label htmlFor="fed-compile-version">New bundle version</label>
                    <input
                      id="fed-compile-version"
                      type="text"
                      value={effectiveCompileVersion}
                      onChange={(event) => setCompileVersionName(event.target.value)}
                    />
                  </div>
                  <div className="field" style={{ flex: "1 1 160px" }}>
                    <label htmlFor="fed-compile-partition">Training partition</label>
                    <input
                      id="fed-compile-partition"
                      type="text"
                      value={effectiveCompilePartition}
                      onChange={(event) => setCompilePartition(event.target.value)}
                    />
                  </div>
                  <div className="field" style={{ flex: "1 1 160px" }}>
                    <label htmlFor="fed-compile-calibration">Calibration partition</label>
                    <input
                      id="fed-compile-calibration"
                      type="text"
                      value={effectiveCompileCalibration}
                      onChange={(event) => setCompileCalibration(event.target.value)}
                    />
                  </div>
                  <button
                    type="button"
                    className="btn primary"
                    style={{ alignSelf: "flex-end" }}
                    disabled={compileMutation.isPending || !effectiveCompileVersion.trim()}
                    onClick={() => compileMutation.mutate()}
                  >
                    {compileMutation.isPending ? "Submitting compile…" : "Compile draft"}
                  </button>
                </div>
                {compileMutation.isError && (
                  <div style={{ marginTop: 10 }}>
                    <ErrorNote error={compileMutation.error} />
                  </div>
                )}
                {compileJobId && (
                  <div className="stack" style={{ marginTop: 10 }}>
                    <div className="row">
                      <span>
                        Compile job <span className="mono-cell">{compileJobId}</span>
                      </span>
                      {compileJob ? (
                        <StatusBadge status={compileJob.status} />
                      ) : (
                        <Loading label="Waiting for compile status…" />
                      )}
                    </div>
                    {compileJob?.error && <ErrorNote error={compileJob.error} />}
                    {compileJob?.status === "completed" && (
                      <div className="ok-note" role="status">
                        Bundle{" "}
                        <span className="mono-cell">
                          {String(compileResult.version ?? compileJob.version ?? effectiveCompileVersion)}
                        </span>{" "}
                        compiled{compileResult.passed === false ? " (stage did not pass verification)" : ""}.
                      </div>
                    )}
                    <div className="row">
                      <Link className="btn" to="/bundles">
                        Open Model Bundles
                      </Link>
                      <Link className="btn" to="/jobs">
                        Open Jobs
                      </Link>
                    </div>
                  </div>
                )}
              </Card>
            </div>
          )}
        </Card>
      )}

      <div className="muted">
        Operators and clients: see the multi-client federation guide for the end-to-end flow,
        DP parameter guidance, key ownership, and failure modes.
      </div>
    </div>
  );
}

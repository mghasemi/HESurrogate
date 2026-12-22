/**
 * P1.2 — Datasets.
 *
 * CSV partition upload (drag-and-drop, HTTP 413 aware), schema/preview
 * inspection, target and ignored-column configuration, PII-like scan
 * (counts only) and label encoding into a new immutable partition.
 */

import { useMemo, useRef, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";
import { UploadCloud } from "lucide-react";

import {
  ApiError,
  describeTask,
  encodeTarget,
  previewPartition,
  sensitiveScan,
  setIgnoredColumns,
  setTarget,
  uploadPartition,
} from "../api";
import type { PartitionInfo, PartitionPreview } from "../api";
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

/** Rows the FHE pre-flight treats as the minimum faithful calibration inputset. */
const MIN_CALIBRATION_ROWS = 30;
const STANDARD_PARTITIONS = ["train", "validation", "calibration", "test"];

function isNumericDtype(dtype: string | undefined): boolean {
  if (!dtype) return false;
  return /^(int|uint|float|double|bool)/.test(dtype);
}

function shortFingerprint(value: unknown): string {
  if (typeof value !== "string" || !value) return "—";
  return value.length > 12 ? `${value.slice(0, 12)}…` : value;
}

/** Partition records carry the content digest as `sha256` (older rows: `fingerprint`). */
function partitionHash(entry: PartitionInfo): string {
  return shortFingerprint(entry.sha256 ?? entry.fingerprint);
}

function UploadCard({
  task,
  existing,
  onUploaded,
}: {
  task: string;
  existing: PartitionInfo[];
  onUploaded: (name: string) => void;
}) {
  const qc = useQueryClient();
  const inputRef = useRef<HTMLInputElement | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [name, setName] = useState("train");
  const [customName, setCustomName] = useState("");
  const [target, setTargetField] = useState("");
  const [delimiter, setDelimiter] = useState(",");
  const [overwrite, setOverwrite] = useState(false);
  const [dragging, setDragging] = useState(false);

  const effectiveName = name === "__custom__" ? customName.trim() : name;
  const upload = useMutation({
    mutationFn: () =>
      uploadPartition(task, file as File, {
        name: effectiveName || "train",
        target: target.trim() || null,
        delimiter: delimiter || ",",
        overwrite,
      }),
    onSuccess: (record) => {
      void qc.invalidateQueries({ queryKey: ["task-description", task] });
      void qc.invalidateQueries({ queryKey: ["tasks"] });
      onUploaded(record.name);
      setFile(null);
      if (inputRef.current) inputRef.current.value = "";
    },
  });

  const takeFile = (candidate: File | null) => {
    if (!candidate) return;
    setFile(candidate);
    // Suggest a partition name from the filename when the default already exists.
    if (existing.some((entry) => entry.name === name)) {
      const stem = candidate.name.replace(/\.csv$/i, "");
      if (STANDARD_PARTITIONS.includes(stem)) setName(stem);
      else {
        setName("__custom__");
        setCustomName(stem);
      }
    }
  };

  const error = upload.error;
  const errorText =
    error instanceof ApiError && error.status === 413
      ? "This CSV is larger than the server's upload limit (HTTP 413). Downsample or split the file into partitions."
      : error;

  return (
    <Card
      title="Upload CSV partition"
      sub="Immutably stored as datasets/<task>/<partition>.csv with a fingerprint; an existing name needs the overwrite box."
    >
      <div
        className={`dropzone${dragging ? " dragging" : ""}`}
        onClick={() => inputRef.current?.click()}
        onDragOver={(event) => {
          event.preventDefault();
          setDragging(true);
        }}
        onDragLeave={() => setDragging(false)}
        onDrop={(event) => {
          event.preventDefault();
          setDragging(false);
          takeFile(event.dataTransfer.files?.[0] ?? null);
        }}
      >
        <UploadCloud size={22} />
        <div>
          {file ? `Selected: ${file.name} (${fmtNum(file.size)} bytes)` : "Drop a CSV here or click to choose"}
        </div>
        <input
          ref={inputRef}
          type="file"
          accept=".csv,text/csv"
          onChange={(event) => takeFile(event.target.files?.[0] ?? null)}
        />
      </div>

      <div className="row" style={{ marginTop: 12 }}>
        <div className="field">
          <label htmlFor="ds-partition-name">Partition name</label>
          <select
            id="ds-partition-name"
            value={name}
            onChange={(event) => setName(event.target.value)}
          >
            {STANDARD_PARTITIONS.map((entry) => (
              <option key={entry} value={entry}>
                {entry}
              </option>
            ))}
            <option value="__custom__">custom…</option>
          </select>
        </div>
        {name === "__custom__" && (
          <div className="field">
            <label htmlFor="ds-custom-name">Custom name</label>
            <input
              id="ds-custom-name"
              value={customName}
              onChange={(event) => setCustomName(event.target.value)}
              placeholder="e.g. calibration-holdout"
            />
          </div>
        )}
        <div className="field">
          <label htmlFor="ds-target">Target column (optional now)</label>
          <input
            id="ds-target"
            value={target}
            onChange={(event) => setTargetField(event.target.value)}
            placeholder="label column name"
          />
        </div>
        <div className="field" style={{ flex: "0 0 90px" }}>
          <label htmlFor="ds-delimiter">Delimiter</label>
          <input
            id="ds-delimiter"
            value={delimiter}
            maxLength={1}
            onChange={(event) => setDelimiter(event.target.value)}
          />
        </div>
      </div>

      <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
        <label className="check-list" style={{ marginRight: 8 }}>
          <input
            type="checkbox"
            checked={overwrite}
            onChange={(event) => setOverwrite(event.target.checked)}
          />
          overwrite existing
        </label>
        <button
          type="button"
          className="btn primary"
          disabled={!file || !effectiveName || upload.isPending}
          onClick={() => upload.mutate()}
        >
          {upload.isPending ? "Uploading…" : "Upload partition"}
        </button>
        {upload.isSuccess && (
          <Badge tone="ok">Stored {upload.data.name} — {fmtNum(upload.data.rows)} rows</Badge>
        )}
      </div>
      {upload.isError && <ErrorNote error={errorText} />}
      <div className="hint">
        The upload endpoint streams through the configured cap and refuses oversize files with
        HTTP 413 before parsing. Accepted partitions: train, validation, calibration, test, or a
        custom name.
      </div>
    </Card>
  );
}

function CalibrationIndicator({ partitions }: { partitions: PartitionInfo[] }) {
  const calibration = partitions.find((entry) => entry.name === "calibration");
  const statusBadge = <Badge tone="ok">registered</Badge>;
  const coverageBadge = calibration ? (
    calibration.rows >= MIN_CALIBRATION_ROWS ? (
      <Badge tone="ok">≥ {MIN_CALIBRATION_ROWS} rows</Badge>
    ) : (
      <Badge tone="warn">under {MIN_CALIBRATION_ROWS} rows — bounds are guesswork</Badge>
    )
  ) : null;
  const fingerprint = calibration ? (
    <span className="mono-cell">{partitionHash(calibration)}</span>
  ) : null;
  return (
    <Card
      title="Calibration partition"
      sub="Compilation uses the calibration inputset to fix circuit bounds; a missing or tiny split is the most common cause of silent overflow."
    >
      {calibration ? (
        <KeyValues
          rows={[
            ["Status", statusBadge],
            ["Rows", fmtNum(calibration.rows)],
            ["Coverage", coverageBadge],
            ["Columns", String(calibration.columns?.length ?? "—")],
            ["Fingerprint", fingerprint],
          ]}
        />
      ) : (
        <div className="muted">
          No dedicated <span className="mono-cell">calibration</span> partition is registered.
          Compilation will fall back to another split.
        </div>
      )}
    </Card>
  );
}

function Inspector({
  task,
  partition,
  columns,
  target,
  ignored,
}: {
  task: string;
  partition: string;
  columns: string[];
  target: string | null;
  ignored: string[];
}) {
  const qc = useQueryClient();
  const previewQ = useQuery({
    queryKey: ["dataset-preview", task, partition],
    queryFn: () => previewPartition(task, partition, 20),
    retry: false,
  });
  const scanQ = useQuery({
    queryKey: ["dataset-sensitive-scan", task, partition],
    queryFn: () => sensitiveScan(task, partition),
    retry: false,
  });
  const [draftSource, setDraftSource] = useState({ ignored, partition, task });
  const [ignoredDraft, setIgnoredDraft] = useState<string[]>(ignored);
  if (
    draftSource.ignored !== ignored ||
    draftSource.partition !== partition ||
    draftSource.task !== task
  ) {
    setDraftSource({ ignored, partition, task });
    setIgnoredDraft(ignored);
  }

  const targetMutation = useMutation({
    mutationFn: (next: string | null) => setTarget(task, next),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["task-description", task] });
      void qc.invalidateQueries({ queryKey: ["dataset-eda", task] });
    },
  });
  const ignoredMutation = useMutation({
    mutationFn: (next: string[]) => setIgnoredColumns(task, next),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["task-description", task] });
      void qc.invalidateQueries({ queryKey: ["dataset-eda", task] });
    },
  });

  const preview: PartitionPreview | undefined = previewQ.data;
  const dataColumns = preview?.columns ?? columns;
  const targetDtype = target ? preview?.dtypes?.[target] : undefined;
  const targetIsNumeric = isNumericDtype(targetDtype);

  const [encodeMethod, setEncodeMethod] = useState<"binary" | "ordinal">("binary");
  const [encodeName, setEncodeName] = useState("");
  const encodeMutation = useMutation({
    mutationFn: () =>
      encodeTarget(task, {
        partition,
        new_partition: encodeName.trim() || `${partition}-encoded`,
        method: encodeMethod,
        target,
      }),
    onSuccess: () => {
      void qc.invalidateQueries({ queryKey: ["task-description", task] });
      void qc.invalidateQueries({ queryKey: ["tasks"] });
    },
  });

  const toggleIgnored = (column: string) => {
    setIgnoredDraft((current) =>
      current.includes(column) ? current.filter((entry) => entry !== column) : [...current, column],
    );
  };

  const previewRows = useMemo(
    () => (preview?.preview ?? []) as Array<Record<string, unknown>>,
    [preview],
  );
  const previewCols = preview?.columns ?? [];

  return (
    <div className="stack">
      <Card
        title={`Inspect “${partition}”`}
        sub={`${fmtNum(preview?.rows)} rows · ${previewCols.length} columns · first 20 rows`}
        actions={<Badge tone="info">preview</Badge>}
      >
        {previewQ.isLoading && <Loading />}
        {previewQ.isError && <ErrorNote error={previewQ.error} />}
        {preview && (
          <>
            <div className="table-wrap">
              <Table
                columns={["Column", "Dtype", "Inferred", "Missing?", "PII-like", ""]}
                rows={previewCols}
                keyOf={(column) => column}
                render={(column) => {
                  const dtype = preview.dtypes?.[column] ?? "—";
                  const piiName = scanQ.data?.pii_columns?.includes(column);
                  const sensitiveName = scanQ.data?.sensitive_columns?.includes(column);
                  const finding = scanQ.data?.value_findings?.find((f) => f.column === column);
                  return [
                    <td key="c" className="mono-cell">
                      {column}
                      {column === target && (
                        <>
                          {" "}
                          <Badge tone="ok">target</Badge>
                        </>
                      )}
                      {ignored.includes(column) && (
                        <>
                          {" "}
                          <Badge tone="muted">ignored</Badge>
                        </>
                      )}
                    </td>,
                    <td key="d" className="mono-cell">
                      {dtype}
                    </td>,
                    <td key="i">{isNumericDtype(dtype) ? "numeric" : "categorical / text"}</td>,
                    <td key="m">
                      {previewRows.some((row) => row[column] === null || row[column] === undefined)
                        ? "yes"
                        : "—"}
                    </td>,
                    <td key="p">
                      {piiName || sensitiveName || finding ? (
                        <Badge tone="warn">
                          {[
                            piiName ? "name" : null,
                            sensitiveName ? "sensitive-name" : null,
                            finding
                              ? Object.entries(finding.pattern_counts)
                                  .map(([pattern, count]) => `${pattern}×${count}`)
                                  .join(", ")
                              : null,
                          ]
                            .filter(Boolean)
                            .join(" · ")}
                        </Badge>
                      ) : (
                        "—"
                      )}
                    </td>,
                    <td key="t">
                      {column !== target && (
                        <button
                          type="button"
                          className="btn small"
                          onClick={() => toggleIgnored(column)}
                        >
                          {ignoredDraft.includes(column) ? "Un-ignore" : "Ignore"}
                        </button>
                      )}
                    </td>,
                  ];
                }}
              />
            </div>

            <hr className="divider" />

            <div className="row">
              <div className="field">
                <label htmlFor="ds-target-select">Target column</label>
                <select
                  id="ds-target-select"
                  value={target ?? ""}
                  onChange={(event) =>
                    targetMutation.mutate(event.target.value ? event.target.value : null)
                  }
                >
                  <option value="">— no target —</option>
                  {dataColumns.map((column) => (
                    <option key={column} value={column}>
                      {column}
                    </option>
                  ))}
                </select>
              </div>
              <button
                type="button"
                className="btn"
                disabled={ignoredMutation.isPending}
                onClick={() => ignoredMutation.mutate(ignoredDraft)}
              >
                {ignoredMutation.isPending
                  ? "Saving…"
                  : `Save ignored (${ignoredDraft.length})`}
              </button>
            </div>
            {targetMutation.isError && <ErrorNote error={targetMutation.error} />}
            {ignoredMutation.isError && <ErrorNote error={ignoredMutation.error} />}
            <div className="hint">
              Ignored columns are excluded from feature diagnostics, searches and diagnostics but
              stay in the stored CSV. Target must be a column of the partition.
            </div>
          </>
        )}
      </Card>

      <Card
        title="PII-like pattern scan"
        sub="Column-name hints and value-pattern counts over the first 1000 rows. Pattern matches are review indicators, not verified PII; no cell values are returned."
      >
        {scanQ.isLoading && <Loading />}
        {scanQ.isError && <ErrorNote error={scanQ.error} />}
        {scanQ.data && (
          <>
            <KeyValues
              rows={[
                [
                  "PII-like column names",
                  scanQ.data.pii_columns.length ? (
                    <span>{scanQ.data.pii_columns.join(", ")}</span>
                  ) : (
                    <span className="muted">none</span>
                  ),
                ],
                [
                  "Sensitive column names",
                  scanQ.data.sensitive_columns.length ? (
                    <span>{scanQ.data.sensitive_columns.join(", ")}</span>
                  ) : (
                    <span className="muted">none</span>
                  ),
                ],
                [
                  "Value scan",
                  `${scanQ.data.value_scan.rows_scanned} row(s) scanned` +
                    (scanQ.data.value_scan.truncated ? " (truncated at limit)" : ""),
                ],
              ]}
            />
            {(scanQ.data.value_findings ?? []).length > 0 && (
              <Table
                columns={["Column", "Pattern counts", "Scanned values"]}
                rows={scanQ.data.value_findings}
                keyOf={(finding) => finding.column}
                render={(finding) => [
                  <td key="c" className="mono-cell">
                    {finding.column}
                  </td>,
                  <td key="p">
                    {Object.entries(finding.pattern_counts)
                      .map(([pattern, count]) => `${pattern}: ${count}`)
                      .join(", ")}
                  </td>,
                  <td key="s">{fmtNum(finding.scanned_values)}</td>,
                ]}
              />
            )}
          </>
        )}
      </Card>

      <Card
        title="Label binarization / ordinal encoding"
        sub="Creates a new immutable partition whose target column is integer-encoded; the source partition and mapping are preserved in lineage."
      >
        {!target && <div className="muted">Select a target column first.</div>}
        {target && (
          <>
            <KeyValues
              rows={[
                ["Target", target],
                ["Current dtype", targetDtype ?? "—"],
                [
                  "Status",
                  targetIsNumeric ? (
                    <Badge tone="ok">already numeric</Badge>
                  ) : (
                    <Badge tone="warn">non-numeric — cast to int before FHE search</Badge>
                  ),
                ],
              ]}
            />
            <div className="row" style={{ marginTop: 10 }}>
              <div className="field">
                <label>Encoding</label>
                <div className="radio-row">
                  <label>
                    <input
                      type="radio"
                      checked={encodeMethod === "binary"}
                      onChange={() => setEncodeMethod("binary")}
                    />
                    binary (2 classes → 0/1)
                  </label>
                  <label>
                    <input
                      type="radio"
                      checked={encodeMethod === "ordinal"}
                      onChange={() => setEncodeMethod("ordinal")}
                    />
                    ordinal (sorted labels → 0..k-1)
                  </label>
                </div>
              </div>
              <div className="field">
                <label htmlFor="ds-encode-name">New partition name</label>
                <input
                  id="ds-encode-name"
                  value={encodeName}
                  onChange={(event) => setEncodeName(event.target.value)}
                  placeholder={`${partition}-encoded`}
                />
              </div>
              <button
                type="button"
                className="btn primary"
                disabled={encodeMutation.isPending || targetIsNumeric}
                onClick={() => encodeMutation.mutate()}
              >
                {encodeMutation.isPending ? "Encoding…" : "Create encoded partition"}
              </button>
            </div>
            {encodeMutation.isError && <ErrorNote error={encodeMutation.error} />}
            {encodeMutation.isSuccess && (
              <>
                <div className="ok-text" style={{ marginTop: 8 }}>
                  Created {(encodeMutation.data as PartitionInfo).name} with{" "}
                  {fmtNum((encodeMutation.data.transform as Record<string, unknown>).classes)} class(es).
                </div>
                <pre className="prewrap mono-cell" style={{ marginTop: 6 }}>
                  {JSON.stringify(
                    (encodeMutation.data.transform as Record<string, unknown>).mapping ?? {},
                    null,
                    2,
                  )}
                </pre>
              </>
            )}
            <div className="hint">
              Binary requires exactly two observed labels; ordinal orders numeric labels
              numerically and text labels lexicographically. The mapping is stored in the new
              partition&apos;s lineage and returned by the endpoint.
            </div>
          </>
        )}
      </Card>
    </div>
  );
}

export default function Datasets() {
  const { task } = useTask();
  const describeQ = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
  });
  const partitions = useMemo(() => describeQ.data?.partitions ?? [], [describeQ.data?.partitions]);
  const config = describeQ.data?.config;
  const [selectedPreference, setSelected] = useState<string>("");
  const selected = partitions.some((entry) => entry.name === selectedPreference)
    ? selectedPreference
    : partitions.some((entry) => entry.name === "train")
      ? "train"
      : (partitions[0]?.name ?? "");

  const current = partitions.find((entry) => entry.name === selected);
  const target = (config?.target as string | null | undefined) ?? null;
  const ignored = useMemo(
    () => (config?.ignored_columns as string[] | undefined) ?? [],
    [config?.ignored_columns],
  );

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Datasets</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar (or add a new one) to upload and inspect partitions."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Datasets</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Plaintext, client-side data registration: partitions are development data; nothing here
          compiles a circuit or sends plaintext to a server runtime.
        </p>
      </div>

      {describeQ.isLoading && <Loading />}
      {describeQ.isError && <ErrorNote error={describeQ.error} />}

      <div className="grid cols-4">
        <Stat label="Partitions" value={fmtNum(partitions.length)} />
        <Stat label="Total rows" value={fmtNum(partitions.reduce((sum, p) => sum + (p.rows ?? 0), 0))} />
        <Stat label="Target" value={target ?? "—"} tone={target ? "ok" : "warn"} />
        <Stat label="Ignored columns" value={fmtNum(ignored.length)} />
      </div>

      <UploadCard task={task} existing={partitions} onUploaded={setSelected} />

      <div className="grid cols-2">
        <CalibrationIndicator partitions={partitions} />
        <Card title="Registered partitions" sub="Click a row to inspect it.">
          {partitions.length === 0 ? (
            <div className="muted">No partitions yet — upload a CSV above.</div>
          ) : (
            <Table<PartitionInfo>
              columns={["Name", "Rows", "Columns", "Target", "Fingerprint", "Lineage", ""]}
              rows={partitions}
              keyOf={(entry) => entry.name}
              render={(entry) => [
                <td key="n">
                  {entry.name === selected ? (
                    <strong>{entry.name}</strong>
                  ) : (
                    entry.name
                  )}
                  {entry.name === "calibration" && (
                    <>
                      {" "}
                      <Badge tone="ok">calibration</Badge>
                    </>
                  )}
                </td>,
                <td key="r">{fmtNum(entry.rows)}</td>,
                <td key="c">{fmtNum(entry.columns?.length)}</td>,
                <td key="t" className="mono-cell">
                  {(entry.target as string | null) ?? target ?? "—"}
                </td>,
                <td key="f" className="mono-cell">
                  {partitionHash(entry)}
                </td>,
                <td key="l">
                  {typeof entry.lineage?.operation === "string"
                    ? entry.lineage.operation
                    : "—"}
                </td>,
                <td key="a">
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => setSelected(entry.name)}
                  >
                    Inspect
                  </button>
                </td>,
              ]}
            />
          )}
        </Card>
      </div>

      {current && (
        <Inspector
          task={task}
          partition={current.name}
          columns={current.columns ?? []}
          target={target}
          ignored={ignored}
        />
      )}
    </div>
  );
}

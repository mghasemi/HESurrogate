/**
 * P6.1 — Evaluation keys (public halves only).
 *
 * Private FHE keys are generated locally on the client and never cross this boundary. This
 * page uploads the serialized **public evaluation key** (`POST /api/keys/{task}/{ref}`),
 * shows its `key_uid` and binding, lists the caller's registered keys, and revokes them.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  listEvaluationKeys,
  registryTask,
  revokeEvaluationKey,
  uploadEvaluationKey,
} from "../api";
import type { KeyRecord, RegistryTaskResponse } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
} from "../components/ui";
import { useTask } from "../layout/tasks";

function formatBytes(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KiB (${value} B)`;
  return `${(value / (1024 * 1024)).toFixed(2)} MiB (${value} B)`;
}

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function refOptions(registry: RegistryTaskResponse | undefined): Array<{ value: string; label: string }> {
  if (!registry) return [];
  const options: Array<{ value: string; label: string }> = [];
  const seen = new Set<string>();
  const push = (value: string, label: string) => {
    if (!value || seen.has(value)) return;
    seen.add(value);
    options.push({ value, label });
  };
  Object.entries(registry.aliases ?? {}).forEach(([alias, version]) => {
    push(alias, `${alias} → ${version}`);
  });
  Object.entries(registry.named_aliases ?? {}).forEach(([alias, entry]) => {
    push(alias, `${alias} → ${String(entry.model_version)}`);
  });
  Object.keys(registry.versions ?? {}).forEach((version) => {
    push(version, `exact version ${version}`);
  });
  return options;
}

function aliasForVersion(
  version: string,
  registry: RegistryTaskResponse | undefined,
): string | null {
  if (!registry) return null;
  const lifecycle = Object.entries(registry.aliases ?? {})
    .filter(([, target]) => target === version)
    .map(([alias]) => alias);
  const named = Object.entries(registry.named_aliases ?? {})
    .filter(([, entry]) => String(entry.model_version) === version)
    .map(([alias]) => alias);
  const all = Array.from(new Set([...lifecycle, ...named]));
  return all.length ? all.join(", ") : null;
}

export default function EvaluationKeys() {
  const { task } = useTask();
  const queryClient = useQueryClient();
  const [ref, setRef] = useState("");
  const [file, setFile] = useState<File | null>(null);
  const [uploaded, setUploaded] = useState<Record<string, unknown> | null>(null);
  const [copiedUid, setCopiedUid] = useState<string | null>(null);

  const registryQ = useQuery({
    queryKey: ["registry", task],
    queryFn: () => registryTask(task, { silent: true }),
    enabled: !!task,
    retry: false,
  });
  const keysQ = useQuery({
    queryKey: ["evaluation-keys"],
    queryFn: () => listEvaluationKeys(),
    retry: false,
  });

  const registry = registryQ.data;
  const options = useMemo(() => refOptions(registry), [registry]);
  const effectiveRef = ref && options.some((option) => option.value === ref)
    ? ref
    : (registry?.aliases?.production && options.some((option) => option.value === "production")
        ? "production"
        : (options[0]?.value ?? ""));

  const uploadMutation = useMutation({
    mutationFn: () => {
      if (!file) throw new Error("Choose a serialized public evaluation key (.ek) first.");
      return uploadEvaluationKey(task, effectiveRef, file);
    },
    onSuccess: (result) => {
      setUploaded(asRecord(result));
      setFile(null);
      void queryClient.invalidateQueries({ queryKey: ["evaluation-keys"] });
    },
  });
  const revokeMutation = useMutation({
    mutationFn: (keyUid: string) => revokeEvaluationKey(keyUid),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["evaluation-keys"] });
    },
  });

  const keys: KeyRecord[] = keysQ.data?.keys ?? [];
  const sortedKeys = useMemo(() => {
    const list = keysQ.data?.keys ?? [];
    return [...list].sort((left, right) =>
      String(right.created_at ?? "").localeCompare(String(left.created_at ?? "")),
    );
  }, [keysQ.data]);
  const uploadedRecord = uploaded ? asRecord(uploaded) : null;

  const copyUid = async (uid: string) => {
    try {
      await navigator.clipboard.writeText(uid);
      setCopiedUid(uid);
      window.setTimeout(() => setCopiedUid((current) => (current === uid ? null : current)), 1500);
    } catch {
      setCopiedUid(null);
    }
  };

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Evaluation Keys</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to manage the public evaluation keys bound to its versions."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Evaluation Keys</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Evaluation keys are the public half of a client keypair; they are bound to one user,
          one task and one resolved model version, and the server evaluates with them without
          ever being able to decrypt.
        </p>
      </div>

      <div className="warn-note" role="note">
        <strong>
          Private FHE keys are generated locally on your device and must never be uploaded.
          Only public Evaluation Keys are managed here.
        </strong>{" "}
        Upload the serialized evaluation key produced by{" "}
        <span className="mono-cell">HEModelClient.generate_keys()</span> /{" "}
        <span className="mono-cell">evaluation_keys()</span>; the secret key stays on the client
        and is never sent to this API.
      </div>

      <Card
        title="Upload evaluation key"
        sub="POST /api/keys/{task}/{ref} with multipart file part evaluation_keys (or a raw application/octet-stream body). The API stores metadata and public bytes under a new key_uid."
      >
        {registryQ.isLoading && <Loading label="Loading registered versions…" />}
        {registryQ.isError && <ErrorNote error={registryQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 300px" }}>
            <label htmlFor="ek-ref">Model version or alias</label>
            <select
              id="ek-ref"
              value={effectiveRef}
              onChange={(event) => setRef(event.target.value)}
            >
              {options.length === 0 && <option value="">— no registered versions —</option>}
              {options.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 280px" }}>
            <label htmlFor="ek-file">Public evaluation key (.ek / serialized bytes)</label>
            <input
              id="ek-file"
              type="file"
              accept=".ek,.bin,application/octet-stream"
              onChange={(event) => setFile(event.target.files?.[0] ?? null)}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={uploadMutation.isPending || !file || !effectiveRef}
            onClick={() => uploadMutation.mutate()}
          >
            {uploadMutation.isPending ? "Uploading public key…" : "Upload evaluation key"}
          </button>
        </div>
        <div className="hint">
          The key is bound to the <strong>resolved</strong> version behind the reference you
          choose (for example <span className="mono-cell">production</span> resolves to
          whichever version is currently pinned). A key from another version is refused with
          409 at inference time, so re-upload after recompiling or repinning a version.
        </div>
        {uploadMutation.isError && <ErrorNote error={uploadMutation.error} />}
        {uploadedRecord && (
          <div className="ok-text" style={{ marginTop: 10 }}>
            Uploaded key{" "}
            <span className="mono-cell">{String(uploadedRecord.key_uid ?? "—")}</span> · bound to{" "}
            <span className="mono-cell">{String(uploadedRecord.model_version ?? "—")}</span>
            {uploadedRecord.ciphertext_format
              ? ` · format ${String(uploadedRecord.ciphertext_format)}`
              : ""}
            {uploadedRecord.arch ? ` · arch ${String(uploadedRecord.arch)}` : ""} ·{" "}
            {formatBytes(uploadedRecord.bytes)}
          </div>
        )}
      </Card>

      <Card
        title="Active keys"
        sub="The authenticated user's registered public evaluation keys. Key bytes are never returned by the listing."
      >
        {keysQ.isLoading && <Loading label="Loading keys…" />}
        {keysQ.isError && <ErrorNote error={keysQ.error} />}
        <div className="grid cols-4" style={{ marginBottom: 10 }}>
          <Stat label="Keys listed" value={String(keys.length)} sub={String(keysQ.data?.count ?? "—")} />
          <Stat
            label="Bound to this task"
            value={String(keys.filter((key) => key.task_name === task).length)}
            sub={task}
          />
          <Stat
            label="Formats"
            value={
              Array.from(
                new Set(keys.map((key) => key.ciphertext_format ?? "unrecorded")),
              ).join(", ") || "—"
            }
            sub="ciphertext format recorded at upload"
          />
          <Stat
            label="Total bytes"
            value={formatBytes(keys.reduce((total, key) => total + (key.bytes ?? 0), 0))}
            sub="serialized public keys"
          />
        </div>
        {revokeMutation.isError && <ErrorNote error={revokeMutation.error} />}
        <Table<KeyRecord>
          columns={["key_uid", "Task", "Model version / alias", "Format", "Size", "Created at", "Expires at", "Actions"]}
          rows={sortedKeys}
          keyOf={(key) => key.key_uid}
          empty="No evaluation keys registered yet for this user."
          render={(key) => {
            const alias = key.task_name === task ? aliasForVersion(key.model_version, registry) : null;
            return [
              <td key="u">
                <span className="mono-cell" title={key.key_uid}>
                  {key.key_uid.slice(0, 18)}
                  {key.key_uid.length > 18 ? "…" : ""}
                </span>{" "}
                <button
                  type="button"
                  className="btn small"
                  onClick={() => void copyUid(key.key_uid)}
                >
                  {copiedUid === key.key_uid ? "Copied" : "Copy"}
                </button>
              </td>,
              <td key="t" className="mono-cell">
                {key.task_name}
              </td>,
              <td key="v">
                <div className="mono-cell">{key.model_version}</div>
                <div className="muted" style={{ fontSize: 11 }}>
                  {key.task_name === task
                    ? alias
                      ? `alias: ${alias}`
                      : "no alias"
                    : "other task"}
                </div>
              </td>,
              <td key="f">
                {key.ciphertext_format ?? "—"}
                {key.arch ? (
                  <div className="muted" style={{ fontSize: 11 }}>
                    arch {key.arch}
                  </div>
                ) : null}
              </td>,
              <td key="b">{formatBytes(key.bytes)}</td>,
              <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
                {key.created_at}
              </td>,
              <td key="e" className="mono-cell" style={{ fontSize: 11 }}>
                {key.expires_at ?? "never"}
              </td>,
              <td key="a">
                <button
                  type="button"
                  className="btn small"
                  disabled={revokeMutation.isPending}
                  onClick={() => revokeMutation.mutate(key.key_uid)}
                >
                  {revokeMutation.isPending && revokeMutation.variables === key.key_uid
                    ? "Revoking…"
                    : "Revoke / Delete"}
                </button>
              </td>,
            ];
          }}
        />
        <div className="hint">
          Revoking deletes the public key from the server store and the key UID becomes invalid
          for <span className="mono-cell">/predict-fhe</span>. Ciphertexts encrypted with a key
          whose private half you still hold are unaffected locally, but the server can no longer
          evaluate them.
        </div>
      </Card>
    </div>
  );
}

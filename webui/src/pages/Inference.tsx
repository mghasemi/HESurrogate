/**
 * P6.2 — Zero-trust encrypted inference console.
 *
 * The serving plane exchanges opaque bytes only: a client fetches the client-only specs
 * archive, generates its keypair locally, uploads the public evaluation key, sends
 * serialized ciphertexts to `POST /api/inference/{task}/{ref}/predict-fhe`, and receives
 * serialized ciphertext outputs. No plaintext feature row is sent or accepted here.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  clientSpecs,
  downloadBundleArtifact,
  getEffectiveApiBase,
  listEvaluationKeys,
  predictFhe,
  promoteVersion,
  registryTask,
} from "../api";
import type { BinaryResponse, KeyRecord, RegistryTaskResponse } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
  downloadBlob,
} from "../components/ui";
import { useTask } from "../layout/tasks";

function servingOptions(
  registry: RegistryTaskResponse | undefined,
): Array<{ value: string; label: string }> {
  if (!registry) return [];
  const options: Array<{ value: string; label: string }> = [];
  const production = registry.aliases?.production;
  options.push({
    value: "production",
    label: production ? `production → ${production}` : "production (unset — pin a version first)",
  });
  Object.keys(registry.versions ?? {}).forEach((version) => {
    options.push({ value: version, label: `exact model_version ${version}` });
  });
  Object.entries(registry.named_aliases ?? {}).forEach(([alias, entry]) => {
    if (alias !== "production") {
      options.push({
        value: alias,
        label: `${alias} → ${String(entry.model_version)}`,
      });
    }
  });
  return options;
}

function resolveRef(registry: RegistryTaskResponse | undefined, ref: string): string | null {
  if (!registry || !ref) return null;
  if (registry.aliases?.[ref]) return registry.aliases[ref];
  if (registry.named_aliases?.[ref]) return String(registry.named_aliases[ref].model_version);
  if (registry.versions?.[ref]) return ref;
  return null;
}

function resolveVersion(ref: string, registry: RegistryTaskResponse | undefined): string | null {
  if (!registry || !ref) return null;
  if (ref === "production") return registry.aliases?.production ?? null;
  return resolveRef(registry, ref);
}

function formatBytes(value: unknown): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value < 1024) return `${value} B`;
  if (value < 1024 * 1024) return `${(value / 1024).toFixed(1)} KiB`;
  return `${(value / (1024 * 1024)).toFixed(2)} MiB`;
}

export default function Inference() {
  const { task } = useTask();
  const queryClient = useQueryClient();
  const [ref, setRef] = useState("");
  const [copied, setCopied] = useState(false);
  const [specError, setSpecError] = useState<string | null>(null);
  const [specBusy, setSpecBusy] = useState<string | null>(null);
  const [specDownloaded, setSpecDownloaded] = useState<string | null>(null);
  const [payloads, setPayloads] = useState<File[]>([]);
  const [keyUid, setKeyUid] = useState("");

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
  const options = useMemo(() => servingOptions(registry), [registry]);
  const versionIds = useMemo(() => Object.keys(registry?.versions ?? {}), [registry]);
  const effectiveRef =
    ref && options.some((option) => option.value === ref)
      ? ref
      : registry?.aliases?.production
        ? "production"
        : (versionIds[0] ?? "production");
  const resolvedVersion = resolveVersion(effectiveRef, registry);
  const productionPin = registry?.aliases?.production ?? null;

  const keys: KeyRecord[] = keysQ.data?.keys ?? [];
  const effectiveKeyUid =
    keyUid && keys.some((entry) => entry.key_uid === keyUid)
      ? keyUid
      : (keys.find((entry) => entry.task_name === task && entry.model_version === resolvedVersion)
          ?.key_uid ??
        keys.find((entry) => entry.task_name === task)?.key_uid ??
        keys[0]?.key_uid ??
        "");
  const selectedKey = keys.find((entry) => entry.key_uid === effectiveKeyUid) ?? null;
  const keyMatchesVersion = Boolean(
    selectedKey && resolvedVersion && selectedKey.model_version === resolvedVersion && selectedKey.task_name === task,
  );

  const pinMutation = useMutation({
    mutationFn: () => promoteVersion(task, effectiveRef, { state: "production" }),
    onSuccess: () => {
      setRef("production");
      void queryClient.invalidateQueries({ queryKey: ["registry", task] });
      void queryClient.invalidateQueries({ queryKey: ["registry-task", task] });
      void queryClient.invalidateQueries({ queryKey: ["bundles", task] });
    },
  });

  const predictMutation = useMutation({
    mutationFn: () => {
      if (!payloads.length) throw new Error("Choose at least one serialized ciphertext (.bin).");
      if (!effectiveKeyUid) throw new Error("Select a registered key_uid first.");
      return predictFhe(task, effectiveRef, {
        payloads,
        keyUid: effectiveKeyUid,
      });
    },
  });

  const pinEvents = useMemo(() => {
    const rows = [...(registry?.audit ?? registry?.history ?? [])].reverse();
    return rows.filter((row) => {
      const event = String(row.event_type ?? row.action ?? "");
      if (event === "register") return false;
      return (
        String(row.to ?? "") === "production" ||
        String(row.state ?? "") === "production" ||
        String(row.alias ?? "") === "production"
      );
    });
  }, [registry]);

  const apiBase = getEffectiveApiBase();
  const snippet = `import io, os, pathlib, zipfile
import numpy as np
import requests
from hesurrogate.runtime.client import HEModelClient

API = "${apiBase}"
TASK, REF = "${task}", "${effectiveRef}"
HEADERS = {"X-API-Key": os.environ.get("HESURROGATE_API_KEY", "")}  # {} if auth is off

# --- Same flow from the CLI (no encryption ever happens in a browser) ---
# hesurrogate-client fetch-specs --api $API --task $TASK --ref $REF --out /tmp/he-client-specs
# hesurrogate-client keygen --specs /tmp/he-client-specs
# hesurrogate-client upload-key --api $API --task $TASK --ref $REF \\
#     --specs /tmp/he-client-specs --key-uid-out /tmp/key-uid.json
# hesurrogate-client encrypt --specs /tmp/he-client-specs --csv rows.csv \\
#     --out rows.hepayloads        # ciphertext-only ZIP: request.json (schema hash, key
#                                  # set id, row count, created-at) + row-NNNNNN.bin
# hesurrogate-client predict --api $API --task $TASK --ref $REF \\
#     --specs /tmp/he-client-specs --csv rows.csv --out out.csv \\
#     --key-uid <uid> --proba      # labels + proba_<class> columns, decrypted locally
# hesurrogate-client status --specs /tmp/he-client-specs

# 1. Client-only specs (never server.zip); keys are generated locally.
specs = requests.get(f"{API}/api/models/{TASK}/{REF}/client-specs", headers=HEADERS).content
directory = pathlib.Path("/tmp/he-client-specs")
zipfile.ZipFile(io.BytesIO(specs)).extractall(directory)
client = HEModelClient(directory)

# 2. Keygen locally; upload only the public evaluation key.
client.generate_keys()
key_uid = requests.post(
    f"{API}/api/keys/{TASK}/{REF}",
    data=client.evaluation_keys(),
    headers={**HEADERS, "Content-Type": "application/octet-stream"},
).json()["key_uid"]

# 3. Encrypt on the client, send ciphertexts, receive ciphertexts.
def send(request):
    response = requests.post(
        f"{API}/api/inference/{TASK}/{REF}/predict-fhe",
        files=[("payloads", (f"row-{i}.bin", payload, "application/octet-stream"))
               for i, payload in enumerate(request.payloads)],
        headers={**HEADERS, "X-Key-UID": key_uid},
    )
    response.raise_for_status()
    return response.content

rows = np.zeros((1, client.n_features))  # replace with your client feature row(s)
labels = client.predict(rows, send)     # decrypted locally

# Batch/streaming helpers (chunked by max_rows; one HTTP request per chunk):
# labels = client.predict_batch(rows, send, chunk_size=client.max_rows, proba=False)
# Ciphertext-only dataset container (.hepayloads = request.json + row-NNNNNN.bin):
# meta = client.write_hepayloads(rows, "/tmp/rows.hepayloads")
# payloads = client.load_hepayloads("/tmp/rows.hepayloads")  # schema/version/key bound

# Raw circuit outputs (if your client-side telemetry wants scores):
request = client.prepare_request(rows)
scores = client.decrypt(send(request), n_rows=request.n_rows)
`;

  const downloadSpecArchive = async () => {
    if (!resolvedVersion) return;
    setSpecBusy("archive");
    setSpecError(null);
    try {
      const response = await clientSpecs(task, effectiveRef);
      const filename =
        response.filename ?? `${task}-${resolvedVersion}-client-specs.zip`;
      downloadBlob(filename, response.blob);
      setSpecDownloaded(`${filename} (${formatBytes(response.blob.size)})`);
    } catch (error) {
      setSpecError(error instanceof Error ? error.message : String(error));
    } finally {
      setSpecBusy(null);
    }
  };

  const downloadSpecArtifact = async (artifact: "client.zip" | "preprocessor.joblib") => {
    if (!resolvedVersion) return;
    setSpecBusy(artifact);
    setSpecError(null);
    try {
      const response = await downloadBundleArtifact(task, resolvedVersion, artifact);
      const filename = response.filename ?? `${task}-${resolvedVersion}-${artifact}`;
      downloadBlob(filename, response.blob);
      setSpecDownloaded(`${filename} (${formatBytes(response.blob.size)})`);
    } catch (error) {
      setSpecError(error instanceof Error ? error.message : String(error));
    } finally {
      setSpecBusy(null);
    }
  };

  const copySnippet = async () => {
    try {
      await navigator.clipboard.writeText(snippet);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      setCopied(false);
    }
  };

  const downloadResult = (result: BinaryResponse) => {
    const rows = result.headers.get("X-HESurrogate-Rows") ?? String(payloads.length || "result");
    downloadBlob(`predict-fhe-result-${rows}.bin`, result.blob);
  };

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Encrypted Inference</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to pin a serving version and exercise /predict-fhe with ciphertexts."
        />
      </div>
    );
  }

  const result = predictMutation.data;
  const resultHeaders = result?.headers;
  const executionMs = resultHeaders?.get("X-FHE-Execution-Ms") ?? null;
  const requestId = resultHeaders?.get("X-Request-ID") ?? null;
  const answeredVersion = resultHeaders?.get("X-Model-Version") ?? null;
  const answeredRows = resultHeaders?.get("X-HESurrogate-Rows") ?? null;
  const predictEnabled =
    Boolean(resolvedVersion) && payloads.length > 0 && Boolean(effectiveKeyUid) && !predictMutation.isPending;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Encrypted Inference</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Pin the served model, download client-only specs, and drive the ciphertext-only
          <span className="mono-cell"> /predict-fhe</span> endpoint. The server never receives
          plaintext features and never holds the private key.
        </p>
      </div>

      <div className="warn-note" role="note">
        <strong>Zero-trust boundary:</strong> this page can upload and download opaque
        ciphertexts only. Decryption happens in the client SDK with the private key; the
        browser console below cannot decrypt a response and does not try to.
      </div>

      <Card
        title="Serving pin & reference"
        sub="The control plane serves the registry's production alias. Choose the reference the cards below use, or pin an exact model_version to production."
      >
        {registryQ.isLoading && <Loading label="Loading registry…" />}
        {registryQ.isError && <ErrorNote error={registryQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 340px" }}>
            <label htmlFor="inf-ref">Reference used below (production alias or exact version)</label>
            <select
              id="inf-ref"
              value={effectiveRef}
              onChange={(event) => setRef(event.target.value)}
            >
              {options.length === 0 && <option value="production">production (unset)</option>}
              {options.map((option) => (
                <option key={option.value} value={option.value}>
                  {option.label}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={
              pinMutation.isPending ||
              effectiveRef === "production" ||
              !versionIds.includes(effectiveRef)
            }
            title={
              effectiveRef === "production"
                ? "Select an exact model_version to pin it to production"
                : undefined
            }
            onClick={() => pinMutation.mutate()}
          >
            {pinMutation.isPending
              ? "Pinning…"
              : effectiveRef === "production"
                ? "Production alias selected"
                : `Pin ${effectiveRef} → production`}
          </button>
        </div>
        <div className="grid cols-4" style={{ marginTop: 8 }}>
          <Stat
            label="Production pin"
            value={productionPin ?? "unset"}
            sub={productionPin ? "registry aliases.production" : "no served model declared yet"}
          />
          <Stat label="Resolved version" value={resolvedVersion ?? "unresolved"} sub={`ref ${effectiveRef}`} />
          <Stat
            label="Top-bar serving pill"
            value={productionPin ? `Serving ${productionPin} · ${task}` : "hidden"}
            sub="derived from aliases.production"
          />
          <Stat
            label="Versions registered"
            value={String(versionIds.length)}
            sub={`${Object.keys(registry?.named_aliases ?? {}).length} named alias(es)`}
          />
        </div>
        {effectiveRef === "production" && !productionPin && (
          <div className="warn-note" style={{ marginTop: 8 }}>
            The <span className="mono-cell">production</span> alias is unset. Pick an exact
            model_version above and pin it to production before serving by alias.
          </div>
        )}
        <div className="hint">
          Pinning an exact version promotes it to <span className="mono-cell">production</span>{" "}
          through the registry API (the same lifecycle transition that updates the top-bar{" "}
          <span className="mono-cell">Serving</span> pill). Recompiled circuits need a fresh
          pin because an evaluation key is bound to one resolved version.
        </div>
        {pinMutation.isError && <ErrorNote error={pinMutation.error} />}
        {pinMutation.data && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Pinned <span className="mono-cell">{pinMutation.data.version}</span> to{" "}
            <strong>production</strong> · {String(pinMutation.data.note)}
          </div>
        )}
      </Card>

      <Card
        title="Pin history"
        sub="Registry audit events that touched the production alias (promotions, approvals, rollbacks)."
      >
        <Table<Record<string, unknown>>
          columns={["Timestamp", "Event", "Version", "From", "To", "Approver / actor"]}
          rows={pinEvents}
          keyOf={(row, index) =>
            `${String(row.timestamp ?? "")}-${String(row.event_type ?? row.action ?? "")}-${index}`
          }
          empty="No production pin events recorded yet."
          render={(row) => [
            <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
              {String(row.timestamp ?? "—")}
            </td>,
            <td key="e">{String(row.event_type ?? row.action ?? "—")}</td>,
            <td key="v" className="mono-cell">
              {String(
                row.model_version ??
                  (row.event_type === "rollback" ? row.to : undefined) ??
                  "—",
              )}
            </td>,
            <td key="f" className="mono-cell">
              {String(row.from ?? row.previous_model_version ?? "—")}
            </td>,
            <td key="to">{String(row.to ?? row.state ?? "—")}</td>,
            <td key="a">
              {String(row.approver ?? row.actor ?? "—")}
            </td>,
          ]}
        />
      </Card>

      <Card
        title="Client specs & SDK quickstart"
        sub="GET /api/models/{task}/{ref}/client-specs returns the client-only archive (client.zip + preprocessor.joblib + manifest). server.zip never leaves the server."
      >
        <div className="row" style={{ flexWrap: "wrap" }}>
          <button
            type="button"
            className="btn primary"
            disabled={!resolvedVersion || specBusy !== null}
            onClick={() => void downloadSpecArchive()}
          >
            {specBusy === "archive"
              ? "Downloading archive…"
              : "Download client-specs (client.zip + preprocessor.joblib)"}
          </button>
          <button
            type="button"
            className="btn small"
            disabled={!resolvedVersion || specBusy !== null}
            onClick={() => void downloadSpecArtifact("client.zip")}
          >
            {specBusy === "client.zip" ? "Downloading…" : "client.zip only"}
          </button>
          <button
            type="button"
            className="btn small"
            disabled={!resolvedVersion || specBusy !== null}
            onClick={() => void downloadSpecArtifact("preprocessor.joblib")}
          >
            {specBusy === "preprocessor.joblib" ? "Downloading…" : "preprocessor.joblib only"}
          </button>
        </div>
        {specError && <ErrorNote error={specError} />}
        {specDownloaded && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Downloaded <span className="mono-cell">{specDownloaded}</span>
          </div>
        )}
        <div className="hint">
          The archive is verified against the manifest before it is served. Unzip it and point{" "}
          <span className="mono-cell">HEModelClient(directory)</span> at it — the client needs the
          preprocessor and the circuit&apos;s client half, never the server&apos;s weights.
        </div>

        <div className="row" style={{ alignItems: "center", marginTop: 12 }}>
          <strong>Copyable Python snippet</strong>
          <span className="muted" style={{ fontSize: 12 }}>
            the SDK class is <span className="mono-cell">HEModelClient</span>; flow adapted from
            the executed example in docs/api-design.md
          </span>
          <button type="button" className="btn small" onClick={() => void copySnippet()}>
            {copied ? "Copied" : "Copy snippet"}
          </button>
        </div>
        <pre className="report-preview" style={{ maxHeight: 460 }}>
          {snippet}
        </pre>
      </Card>

      <Card
        title="Ciphertext test console"
        sub="POST /api/inference/{task}/{ref}/predict-fhe with multipart payloads (one ciphertext per row) and a registered key_uid. Plaintext JSON is refused with 415."
      >
        {keysQ.isLoading && <Loading label="Loading evaluation keys…" />}
        {keysQ.isError && <ErrorNote error={keysQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 280px" }}>
            <label htmlFor="inf-payloads">Encrypted payloads (.bin, one ciphertext per row)</label>
            <input
              id="inf-payloads"
              type="file"
              accept=".bin,application/octet-stream"
              multiple
              onChange={(event) => setPayloads(Array.from(event.target.files ?? []))}
            />
          </div>
          <div className="field" style={{ flex: "1 1 300px" }}>
            <label htmlFor="inf-key">Registered key_uid</label>
            <select
              id="inf-key"
              value={effectiveKeyUid}
              onChange={(event) => setKeyUid(event.target.value)}
            >
              {keys.length === 0 && <option value="">— no keys registered —</option>}
              {keys.map((entry) => (
                <option key={entry.key_uid} value={entry.key_uid}>
                  {entry.key_uid.slice(0, 14)}… · {entry.task_name}/{entry.model_version} ·{" "}
                  {formatBytes(entry.bytes)}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={!predictEnabled}
            onClick={() => predictMutation.mutate()}
          >
            {predictMutation.isPending ? "Evaluating ciphertexts…" : "Run predict-fhe"}
          </button>
        </div>
        <div className="hint">
          Selected reference resolves to{" "}
          <span className="mono-cell">{resolvedVersion ?? "—"}</span>.{" "}
          {selectedKey ? (
            <>
              Selected key is bound to{" "}
              <span className="mono-cell">
                {selectedKey.task_name}/{selectedKey.model_version}
              </span>{" "}
              {keyMatchesVersion ? (
                <Badge tone="ok">matches reference</Badge>
              ) : (
                <Badge tone="warn">version mismatch — API will refuse with 409</Badge>
              )}
            </>
          ) : (
            <>
              No public key selected. Upload a serialized public evaluation key on the{" "}
              <a href="/keys">Evaluation Keys</a> page first.
            </>
          )}
        </div>
        {payloads.length > 0 && (
          <div className="hint">
            {payloads.length} payload(s) selected:{" "}
            {payloads
              .map((payload) => `${payload.name} (${formatBytes(payload.size)})`)
              .join(", ")}
          </div>
        )}
        {predictMutation.isError && <ErrorNote error={predictMutation.error} />}
        {predictMutation.isPending && (
          <Loading label="Sending ciphertexts to the serving runtime and waiting for the encrypted result…" />
        )}

        {result && (
          <div style={{ marginTop: 12 }}>
            <div className="grid cols-4">
              <Stat
                label="X-FHE-Execution-Ms"
                value={executionMs ? `${Number(executionMs).toFixed(3)} ms` : "—"}
                sub="server-side circuit execution time"
              />
              <Stat label="X-Request-ID" value={requestId ?? "—"} sub="correlation id" />
              <Stat
                label="X-Model-Version"
                value={answeredVersion ?? "—"}
                sub="version that actually answered"
              />
              <Stat
                label="X-HESurrogate-Rows"
                value={answeredRows ?? "—"}
                sub={`encrypted result ${formatBytes(result.blob.size)}`}
              />
            </div>
            <div className="row" style={{ marginTop: 10, alignItems: "center" }}>
              <button
                type="button"
                className="btn primary"
                onClick={() => downloadResult(result)}
              >
                Download encrypted result (.bin) for local decryption
              </button>
              <span className="hint" style={{ margin: 0 }}>
                The response body is ciphertext; decrypt locally with{" "}
                <span className="mono-cell">HEModelClient.decrypt(response_bytes, n_rows=…)</span>.
              </span>
            </div>
            <details className="inspector" style={{ marginTop: 10 }}>
              <summary>Response headers</summary>
              <pre className="report-preview">
                {JSON.stringify(
                  ["X-Model-Version", "X-HESurrogate-Rows", "X-FHE-Execution-Ms", "X-Request-ID", "Content-Type"].reduce<Record<string, string | null>>(
                    (accumulator, name) => {
                      accumulator[name] = result.headers.get(name);
                      return accumulator;
                    },
                    {},
                  ),
                  null,
                  2,
                )}
              </pre>
            </details>
          </div>
        )}
      </Card>

      <Card
        title="Why monitoring and retraining stay on the client"
        sub="FHE replaces plaintext serving, and with it server-side live drift monitoring and automated encrypted retraining."
      >
        <div className="hint" style={{ marginBottom: 8 }}>
          The serving plane runs a circuit on ciphertexts and never sees plaintext feature
          values, so a server cannot compute live drift or calibrate a retraining set. Those
          workflows are deliberately excluded from the server runtime
          (<span className="mono-cell">hesurrogate.runtime.server.policy</span>); monitoring and
          audit belong to optional <strong>client-side SDK hooks</strong>, where the plaintext
          actually lives.
        </div>
        <pre className="report-preview" style={{ maxHeight: 230 }}>
{`from hesurrogate.runtime.client import HEModelClient

events = []
client = HEModelClient(
    "/tmp/he-client-specs",
    on_request=lambda ctx: events.append(("request", ctx)),
    on_response=lambda ctx: events.append(("response", ctx)),
)
# ctx on the request side: row count, feature bounds, fingerprint (client-local).
# ctx on the response side: decrypted output (never sent to the server).
# A hook that raises is recorded in client.hook_failures and does not break inference.`}
        </pre>
        <div className="hint">
          There is no server-side live drift dashboard and no encrypted general retraining at
          the serving plane. Recompile/re-pin/re-upload the public evaluation key for a new
          circuit; the private key remains on the client.
        </div>
      </Card>
    </div>
  );
}

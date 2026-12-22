/**
 * P5.1 — Quality gates: standard ML gates plus the mandatory FHE release gates.
 *
 * The verdicts come from `POST /api/gates/{task}/{version}/evaluate`: the bundle's recorded
 * quantised model is recompiled in a child process and the simulated circuit is checked for
 * split-artifact integrity (`verify_he_bundle`), bit-width policy, clear-vs-simulated
 * fidelity and predictive thresholds. The encrypted sanity gate keygens and executes only
 * when explicitly requested; a skipped gate is shown as SKIPPED, never as a pass.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery } from "@tanstack/react-query";

import { evaluateGates, registryTask } from "../api";
import type { GateEvaluation, GateRequest, GateVerdict, RegistryTaskResponse } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const GATE_META: Record<string, { label: string; scope: "ml" | "fhe"; hint: string }> = {
  bundle_integrity: {
    label: "Split-artifact SHA-256 integrity",
    scope: "fhe",
    hint: "verify_he_bundle: every artifact digest matches the schema-v2 manifest",
  },
  bit_width: {
    label: "Max circuit bit-width ≤ policy",
    scope: "fhe",
    hint: "the compiled circuit's accumulator width against the release policy",
  },
  fidelity: {
    label: "Clear-vs-FHE fidelity within threshold",
    scope: "fhe",
    hint: "label agreement between the clear graph and fhe='simulate'",
  },
  predictive: {
    label: "Predictive metrics & accuracy drop",
    scope: "ml",
    hint: "recorded simulated accuracy threshold and clear→simulated drop",
  },
  encrypted_sanity: {
    label: "Post-compilation fhe=\"execute\" verification",
    scope: "fhe",
    hint: "opt-in encrypted execution: compares decisions plus a tolerance, not bit equality",
  },
};

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function aliasLabel(
  version: string,
  aliases: Record<string, string>,
  named: RegistryTaskResponse["named_aliases"],
  state: string | undefined,
): string {
  const lifecycle = Object.entries(aliases)
    .filter(([, target]) => target === version)
    .map(([name]) => name);
  const namedNames = Object.entries(named)
    .filter(([, entry]) => entry.model_version === version)
    .map(([name]) => name);
  const ordered = ["production", "staging", "validated", "candidate", "latest"]
    .filter((name) => lifecycle.includes(name))
    .concat(lifecycle.filter((name) => !["production", "staging", "validated", "candidate", "latest"].includes(name)))
    .concat(namedNames);
  const unique = Array.from(new Set(ordered));
  const label = unique.length ? unique.join(",") : (state ?? "—");
  return `${label} - ${version}`;
}

function verdictLabel(gate: GateVerdict): { text: string; tone: "ok" | "err" | "muted" | "warn" } {
  if (gate.skipped) return { text: "SKIPPED", tone: "muted" };
  return gate.passed ? { text: "PASS", tone: "ok" } : { text: "FAIL", tone: "err" };
}

function policyText(gate: GateVerdict): string {
  const parts: string[] = [];
  if (gate.observed !== undefined && gate.observed !== null) parts.push(`observed ${String(gate.observed)}`);
  if (gate.policy !== undefined && gate.policy !== null) parts.push(`policy ${String(gate.policy)}`);
  if (gate.required !== undefined && gate.required !== null) parts.push(`required ${String(gate.required)}`);
  if (gate.manifest_digest) parts.push(`digest ${String(gate.manifest_digest).slice(0, 16)}…`);
  if (gate.mode) parts.push(`mode ${String(gate.mode)}`);
  return parts.join(" · ") || "—";
}

export default function QualityGates() {
  const { task } = useTask();
  const [version, setVersion] = useState("");
  const [partition, setPartition] = useState("test");
  const [minAccuracy, setMinAccuracy] = useState("");
  const [maxAccuracyDrop, setMaxAccuracyDrop] = useState(0.05);
  const [minLabelAgreement, setMinLabelAgreement] = useState(0.95);
  const [maxBitWidth, setMaxBitWidth] = useState(32);
  const [requireEncrypted, setRequireEncrypted] = useState(false);
  const [encryptedRows, setEncryptedRows] = useState(3);
  const [encryptedTolerance, setEncryptedTolerance] = useState(0.05);

  const registryQ = useQuery({
    queryKey: ["registry", task],
    queryFn: () => registryTask(task, { silent: true }),
    enabled: !!task,
    retry: false,
  });
  const registry = registryQ.data;
  const versionIds = useMemo(
    () => Object.keys(registry?.versions ?? {}),
    [registry],
  );
  const effectiveVersion =
    version && versionIds.includes(version)
      ? version
      : (registry?.aliases.production && versionIds.includes(registry.aliases.production)
          ? registry.aliases.production
          : (versionIds[0] ?? ""));

  const mutation = useMutation({
    mutationFn: () => {
      const body: GateRequest = {
        partition,
        min_accuracy: minAccuracy.trim() === "" ? null : Number(minAccuracy),
        max_accuracy_drop: maxAccuracyDrop,
        min_label_agreement: minLabelAgreement,
        max_bit_width: maxBitWidth,
        require_encrypted_sanity: requireEncrypted,
        encrypted_rows: encryptedRows,
        encrypted_tolerance: encryptedTolerance,
      };
      return evaluateGates(task, effectiveVersion, body);
    },
  });
  const data: GateEvaluation | undefined = mutation.data;
  const provenance = asRecord(data?.circuit_provenance);
  const gates = data?.gates ?? [];

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Quality Gates</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to evaluate release gates for its registered bundles."
        />
      </div>
    );
  }

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Quality Gates</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Enforce FHE-specific release criteria before promotion: split-artifact integrity,
          circuit bit-width policy, clear-vs-FHE fidelity, predictive thresholds and the
          opt-in encrypted execution gate. A failed gate is a verdict, not an error.
        </p>
      </div>

      <div className="warn-note" role="note">
        Most gates read the <strong>simulated</strong> circuit. Only{" "}
        <span className="mono-cell">encrypted_sanity</span> (when requested) keygens and runs{" "}
        <span className="mono-cell">fhe=&quot;execute&quot;</span>, comparing decisions plus a
        tolerance over the chosen rows — never bit equality in general.
      </div>

      <Card
        title="Bundle & policy"
        sub="Bundle options are labelled alias - version (lifecycle and named aliases)."
      >
        {registryQ.isLoading && <Loading label="Loading registry…" />}
        {registryQ.isError && <ErrorNote error={registryQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 300px" }}>
            <label htmlFor="qg-bundle">Bundle</label>
            <select
              id="qg-bundle"
              value={effectiveVersion}
              onChange={(event) => setVersion(event.target.value)}
            >
              {versionIds.length === 0 && <option value="">— no registered bundles —</option>}
              {versionIds.map((id) => (
                <option key={id} value={id}>
                  {aliasLabel(id, registry?.aliases ?? {}, registry?.named_aliases ?? {}, registry?.versions[id]?.state)}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 160px" }}>
            <label htmlFor="qg-partition">partition</label>
            <input
              id="qg-partition"
              value={partition}
              onChange={(event) => setPartition(event.target.value)}
              placeholder="test"
            />
          </div>
          <div className="field" style={{ flex: "0 0 140px" }}>
            <label htmlFor="qg-min-acc">min_accuracy (blank = none)</label>
            <input
              id="qg-min-acc"
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={minAccuracy}
              onChange={(event) => setMinAccuracy(event.target.value)}
              placeholder="e.g. 0.80"
            />
          </div>
          <div className="field" style={{ flex: "0 0 140px" }}>
            <label htmlFor="qg-drop">max_accuracy_drop</label>
            <input
              id="qg-drop"
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={maxAccuracyDrop}
              onChange={(event) => setMaxAccuracyDrop(Number(event.target.value))}
            />
          </div>
        </div>
        <div className="row">
          <div className="field" style={{ flex: "0 0 160px" }}>
            <label htmlFor="qg-agreement">min_label_agreement</label>
            <input
              id="qg-agreement"
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={minLabelAgreement}
              onChange={(event) => setMinLabelAgreement(Number(event.target.value))}
            />
          </div>
          <div className="field" style={{ flex: "0 0 150px" }}>
            <label htmlFor="qg-bits">max_bit_width</label>
            <input
              id="qg-bits"
              type="number"
              min={4}
              max={64}
              value={maxBitWidth}
              onChange={(event) => setMaxBitWidth(Number(event.target.value))}
            />
          </div>
          <label className="radio-row" style={{ margin: 0, alignSelf: "flex-end" }}>
            <input
              type="checkbox"
              checked={requireEncrypted}
              onChange={(event) => setRequireEncrypted(event.target.checked)}
            />
            require encrypted sanity (keygens; slow)
          </label>
          <div className="field" style={{ flex: "0 0 130px" }}>
            <label htmlFor="qg-rows">encrypted_rows</label>
            <input
              id="qg-rows"
              type="number"
              min={1}
              max={10}
              value={encryptedRows}
              disabled={!requireEncrypted}
              onChange={(event) => setEncryptedRows(Number(event.target.value))}
            />
          </div>
          <div className="field" style={{ flex: "0 0 140px" }}>
            <label htmlFor="qg-tol">encrypted_tolerance</label>
            <input
              id="qg-tol"
              type="number"
              min={0}
              max={1}
              step={0.01}
              value={encryptedTolerance}
              disabled={!requireEncrypted}
              onChange={(event) => setEncryptedTolerance(Number(event.target.value))}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={mutation.isPending || !effectiveVersion}
            onClick={() => mutation.mutate()}
          >
            {mutation.isPending
              ? requireEncrypted
                ? "Recompiling, keygen & executing…"
                : "Evaluating gates…"
              : "Evaluate gates"}
          </button>
        </div>
        <div className="hint">
          Every evaluation recompiles the recorded quantised model in a child process (a
          compiled circuit cannot be pickled), then scores on partition{" "}
          <span className="mono-cell">{partition || "test"}</span>. An encrypted sanity check is
          nondeterministic across keygens, so it compares decisions plus tolerance.
        </div>
      </Card>

      {mutation.isError && <ErrorNote error={mutation.error} />}
      {mutation.isPending && (
        <Loading
          label={
            requireEncrypted
              ? "Recompiling bundle and running the encrypted sanity gate (keygen dominates)…"
              : "Recompiling bundle and evaluating release gates…"
          }
        />
      )}

      {data && (
        <>
          <Card
            title="Overall verdict"
            sub="Failed gates are named below; a skipped gate is not a passed gate."
          >
            <div className="grid cols-4">
              <Stat
                label="Release"
                value={data.passed ? "PASS" : "FAIL"}
                tone={data.passed ? "ok" : "err"}
                sub={
                  data.failed_gates && data.failed_gates.length
                    ? `failed: ${data.failed_gates.join(", ")}`
                    : "no failed gates"
                }
              />
              <Stat
                label="Mode"
                value={String(data.mode ?? "simulate")}
                sub={
                  data.mode === "simulate+execute"
                    ? "simulation plus encrypted sanity check"
                    : "simulation only — encryption was not requested"
                }
              />
              <Stat
                label="Bundle"
                value={effectiveVersion}
                sub={`partition ${String(data.partition ?? "—")}`}
              />
              <Stat
                label="Gates passed"
                value={`${gates.filter((gate) => gate.passed && !gate.skipped).length} / ${gates.length}`}
                sub={`${gates.filter((gate) => gate.skipped).length} skipped`}
              />
            </div>
            {data.note ? <div className="hint">{String(data.note)}</div> : null}
          </Card>

          <Card
            title="Gate checks"
            sub="Standard ML gates plus the FHE release gates, one verdict per check."
          >
            <Table<GateVerdict>
              columns={["Check", "Scope", "Verdict", "Observed / policy", "Detail"]}
              rows={gates}
              keyOf={(gate) => gate.gate}
              render={(gate) => {
                const meta = GATE_META[gate.gate];
                const label = verdictLabel(gate);
                return [
                  <td key="c">
                    <div>
                      <strong>{meta?.label ?? gate.gate}</strong>
                    </div>
                    <div className="muted mono-cell" style={{ fontSize: 11 }}>
                      {gate.gate}
                    </div>
                    {meta?.hint ? (
                      <div className="muted" style={{ fontSize: 11 }}>
                        {meta.hint}
                      </div>
                    ) : null}
                  </td>,
                  <td key="s">
                    <Badge tone={meta?.scope === "fhe" ? "info" : "muted"}>
                      {meta?.scope === "fhe" ? "FHE release" : "Standard ML"}
                    </Badge>
                  </td>,
                  <td key="v">
                    <Badge tone={label.tone}>{label.text}</Badge>
                  </td>,
                  <td key="o" className="mono-cell" style={{ fontSize: 11 }}>
                    {policyText(gate)}
                  </td>,
                  <td key="d">
                    {String(gate.detail ?? "—")}
                    {gate.gate === "predictive" && gate.metrics ? (
                      <div className="hint" style={{ marginTop: 4 }}>
                        accuracy_clear {fmtNum(gate.metrics.accuracy_clear)} · simulated{" "}
                        {fmtNum(gate.metrics.accuracy_simulated)} · label_agreement{" "}
                        {fmtNum(gate.metrics.label_agreement)}
                      </div>
                    ) : null}
                  </td>,
                ];
              }}
            />
            {Object.keys(provenance).length > 0 && (
              <details className="inspector" style={{ marginTop: 10 }}>
                <summary>Circuit provenance</summary>
                <pre className="report-preview">{JSON.stringify(provenance, null, 2)}</pre>
              </details>
            )}
          </Card>
        </>
      )}
    </div>
  );
}

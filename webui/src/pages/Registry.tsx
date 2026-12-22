/**
 * P5.2 — Registry & deployment: lifecycle visualizer, named aliases, promotion with
 * approvals, rollback, audit history and the architecture compatibility guard.
 *
 * An FHE `server.zip` is machine code for one `os`/`arch`/`device` triple. The registry
 * refuses to promote a circuit compiled for another host; this page surfaces the mismatch
 * and offers the only honest remedy — `POST /api/registry/{task}/{version}/recompile` on
 * this host from the saved quantised model.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  deleteNamedAlias,
  promoteVersion,
  recompileVersion,
  registryTask,
  rollbackVersion,
  setNamedAlias,
} from "../api";
import type {
  BundleVersionEntry,
  PromoteRequest,
  RegistryTaskResponse,
  RollbackRequest,
} from "../api";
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

const STATES = ["candidate", "validated", "staging", "production", "archived"] as const;
const TARGET_FIELDS = ["os", "arch", "device"] as const;

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function splitNames(text: string): string[] {
  return Array.from(
    new Set(
      text
        .split(/[,\s]+/)
        .map((part) => part.trim())
        .filter(Boolean),
    ),
  );
}

function targetOf(version: BundleVersionEntry | undefined): Record<string, unknown> {
  return asRecord(version?.target);
}

function architectureMismatch(
  target: Record<string, unknown>,
  host: Record<string, unknown>,
): string[] {
  return TARGET_FIELDS.filter((field) => {
    const expected = target[field];
    return expected !== undefined && expected !== null && String(expected) !== String(host[field]);
  });
}

function targetText(target: Record<string, unknown>): string {
  const parts = TARGET_FIELDS.map((field) =>
    target[field] !== undefined && target[field] !== null ? `${field}=${String(target[field])}` : null,
  ).filter(Boolean);
  return parts.length ? parts.join(" · ") : "—";
}

function aliasForVersion(
  version: string,
  aliases: Record<string, string>,
  named: RegistryTaskResponse["named_aliases"],
): string[] {
  const lifecycle = Object.entries(aliases)
    .filter(([, target]) => target === version)
    .map(([name]) => name);
  const namedNames = Object.entries(named)
    .filter(([, entry]) => entry.model_version === version)
    .map(([name]) => name);
  return Array.from(new Set([...lifecycle, ...namedNames]));
}

function auditAlias(row: Record<string, unknown>): string {
  const event = String(row.event_type ?? row.action ?? "");
  if (event === "promote") return String(row.to ?? "—");
  if (event === "approval" || event === "rollback") return String(row.state ?? "—");
  if (typeof row.alias === "string") return row.alias;
  if (event === "register") return String(asRecord(row.details).state ?? "candidate");
  if (event === "recompile") return "recompile";
  if (typeof row.state === "string") return row.state;
  return "—";
}

function auditVersion(row: Record<string, unknown>): string {
  if (row.model_version !== undefined) return String(row.model_version);
  if (row.event_type === "rollback") return String(row.to ?? "—");
  if (row.event_type === "recompile") return String(row.to ?? "—");
  return "—";
}

function auditFrom(row: Record<string, unknown>): string {
  const event = String(row.event_type ?? "");
  if (event === "promote") return String(row.from ?? "—");
  if (event === "rollback") return String(row.from ?? "—");
  if (event === "recompile") return String(row.from ?? "—");
  if (row.previous_model_version !== undefined && row.previous_model_version !== null) {
    return String(row.previous_model_version);
  }
  return "—";
}

function auditTo(row: Record<string, unknown>): string {
  const event = String(row.event_type ?? "");
  if (event === "promote") return String(row.to ?? "—");
  if (event === "rollback") return String(row.to ?? "—");
  if (event === "recompile") return String(row.to ?? "—");
  if (row.model_version !== undefined) return String(row.model_version);
  return "—";
}

function auditDetail(row: Record<string, unknown>): string {
  const skip = new Set([
    "event_type",
    "action",
    "timestamp",
    "alias",
    "state",
    "from",
    "to",
    "model_version",
    "previous_model_version",
    "approver",
    "actor",
    "task_name",
  ]);
  const rest: Record<string, unknown> = {};
  Object.entries(row).forEach(([key, value]) => {
    if (!skip.has(key) && value !== undefined && value !== null) rest[key] = value;
  });
  return Object.keys(rest).length ? JSON.stringify(rest) : "—";
}

export default function Registry() {
  const { task } = useTask();
  const queryClient = useQueryClient();
  const [selected, setSelected] = useState("");
  const [promoteState, setPromoteState] = useState("staging");
  const [approversText, setApproversText] = useState("");
  const [requiredApprovals, setRequiredApprovals] = useState(1);
  const [allowCross, setAllowCross] = useState(false);
  const [recompilePartition, setRecompilePartition] = useState("calibration");
  const [recompileNewVersion, setRecompileNewVersion] = useState("");
  const [aliasName, setAliasName] = useState("");
  const [aliasVersion, setAliasVersion] = useState("");
  const [rollbackState, setRollbackState] = useState("production");
  const [rollbackTarget, setRollbackTarget] = useState("");

  const registryQ = useQuery({
    queryKey: ["registry", task],
    queryFn: () => registryTask(task, { silent: true }),
    enabled: !!task,
    retry: false,
  });
  const registry = registryQ.data;
  const versions = registry?.versions ?? {};
  const versionIds = useMemo(() => Object.keys(registry?.versions ?? {}), [registry]);
  const effectiveVersion =
    selected && versionIds.includes(selected)
      ? selected
      : registry?.aliases.production && versionIds.includes(registry.aliases.production)
        ? registry.aliases.production
        : (versionIds[0] ?? "");
  const effectiveAliasVersion =
    aliasVersion && versionIds.includes(aliasVersion)
      ? aliasVersion
      : registry?.aliases.production && versionIds.includes(registry.aliases.production)
        ? registry.aliases.production
        : (versionIds[0] ?? "");
  const currentVersion = versions[effectiveVersion];
  const target = targetOf(currentVersion);
  const host = asRecord(registry?.host);
  const mismatched = architectureMismatch(target, host);
  const hasMismatch = mismatched.length > 0;
  const promoteBlocked = hasMismatch && promoteState === "production";

  const invalidate = () => {
    void queryClient.invalidateQueries({ queryKey: ["registry", task] });
    void queryClient.invalidateQueries({ queryKey: ["registry-task", task] });
    void queryClient.invalidateQueries({ queryKey: ["bundles", task] });
    void queryClient.invalidateQueries({ queryKey: ["tasks"] });
  };

  const promoteMutation = useMutation({
    mutationFn: () => {
      const body: PromoteRequest = {
        state: promoteState,
        allow_cross_architecture: allowCross,
        approvers: splitNames(approversText),
        required_approvals: Number.isFinite(requiredApprovals) ? requiredApprovals : 0,
      };
      return promoteVersion(task, effectiveVersion, body);
    },
    onSuccess: () => {
      setAllowCross(false);
      invalidate();
    },
  });

  const recompileMutation = useMutation({
    mutationFn: () =>
      recompileVersion(task, effectiveVersion, {
        partition: recompilePartition.trim() || "calibration",
        new_version: recompileNewVersion.trim() || null,
      }),
    onSuccess: (result) => {
      setSelected(result.version);
      invalidate();
    },
  });

  const rollbackMutation = useMutation({
    mutationFn: () => {
      const body: RollbackRequest = {
        state: rollbackState,
        model_version: rollbackTarget || null,
      };
      return rollbackVersion(task, body);
    },
    onSuccess: () => invalidate(),
  });

  const aliasSetMutation = useMutation({
    mutationFn: () => setNamedAlias(task, { name: aliasName.trim(), model_version: effectiveAliasVersion }),
    onSuccess: () => {
      setAliasName("");
      invalidate();
    },
  });

  const aliasDeleteMutation = useMutation({
    mutationFn: (name: string) => deleteNamedAlias(task, name),
    onSuccess: () => invalidate(),
  });

  if (!task) {
    return (
      <div className="stack">
        <div className="page-head">
          <h1>Registry &amp; Deployment</h1>
        </div>
        <EmptyState
          title="Select a task"
          hint="Pick a task in the top bar to manage its lifecycle, aliases and audit history."
        />
      </div>
    );
  }

  const auditRows = [...(registry?.audit ?? registry?.history ?? [])].reverse();
  const namedRows = Object.entries(registry?.named_aliases ?? {}).map(([name, entry]) => ({
    name,
    model_version: String(entry.model_version ?? "—"),
    state: versions[String(entry.model_version ?? "")]?.state ?? "—",
    created_at: entry.created_at ? String(entry.created_at) : "—",
    created_by: entry.created_by ? String(entry.created_by) : "—",
  }));
  const promoteNeedsApprovals = requiredApprovals > 0;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Registry &amp; Deployment</h1>
          <Badge tone="info">{task}</Badge>
        </div>
        <p className="page-desc">
          Lifecycle states, named aliases, approved promotion, rollback and audit history —
          with an architecture guard: a compiled <span className="mono-cell">server.zip</span>{" "}
          is machine code and cannot be re-targeted across hosts.
        </p>
      </div>

      <div className="warn-note" role="note">
        <strong>Architecture guard.</strong> Promotion is refused when the bundle&apos;s recorded
        target differs from this serving host. Direct promotion to production is disabled here
        on a mismatch; recompile the circuit on this host from its saved quantised model{" "}
        <span className="mono-cell">POST /api/registry/&#123;task&#125;/&#123;version&#125;/recompile</span>{" "}
        instead. Moving the record only is a separate, explicit action.
      </div>

      <Card
        title="Serving host & working version"
        sub="The target recorded on the bundle and the host triple promotion is checked against."
      >
        {registryQ.isLoading && <Loading label="Loading registry…" />}
        {registryQ.isError && <ErrorNote error={registryQ.error} />}
        <div className="row">
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label htmlFor="rg-version">Working version</label>
            <select
              id="rg-version"
              value={effectiveVersion}
              onChange={(event) => {
                setSelected(event.target.value);
                setAllowCross(false);
              }}
            >
              {versionIds.length === 0 && <option value="">— no registered bundles —</option>}
              {versionIds.map((id) => {
                const aliases = aliasForVersion(
                  id,
                  registry?.aliases ?? {},
                  registry?.named_aliases ?? {},
                );
                return (
                  <option key={id} value={id}>
                    {aliases.length ? `${aliases.join(",")} - ` : ""}
                    {id}
                  </option>
                );
              })}
            </select>
          </div>
        </div>
        {registry && (
          <div className="grid cols-4" style={{ marginTop: 8 }}>
            <Stat label="Host target" value={targetText(host)} sub="os · arch · device" />
            <Stat
              label="Bundle target"
              value={targetText(target)}
              sub={currentVersion?.estimator ? String(currentVersion.estimator) : "—"}
            />
            <Stat
              label="Architecture"
              value={hasMismatch ? "MISMATCH" : "MATCH"}
              tone={hasMismatch ? "err" : "ok"}
              sub={
                hasMismatch
                  ? `differs on ${mismatched.join(", ")}`
                  : targetText(target) === "—"
                    ? "no target recorded on the bundle"
                    : "server.zip can execute on this host"
              }
            />
            <Stat
              label="Versions / named aliases"
              value={`${versionIds.length} / ${Object.keys(registry.named_aliases ?? {}).length}`}
              sub={`${Object.keys(registry.aliases ?? {}).length} lifecycle pointer(s)`}
            />
          </div>
        )}
        {currentVersion && (
          <div className="hint">
            selected <span className="mono-cell">{effectiveVersion}</span> · state{" "}
            <strong>{String(currentVersion.state ?? "candidate")}</strong>
            {currentVersion.created_at ? ` · created ${String(currentVersion.created_at)}` : ""}
            {currentVersion.manifest_digest ? ` · manifest ${String(currentVersion.manifest_digest).slice(0, 12)}…` : ""}
          </div>
        )}
      </Card>

      {hasMismatch && effectiveVersion && (
        <Card
          title="Recompile for server architecture"
          sub="The recorded circuit cannot be re-targeted. Rebuild it on this host from the saved quantised model and calibration partition; the result registers as a new candidate version."
        >
          <div className="warn-note" style={{ marginBottom: 10 }}>
            Cannot execute {effectiveVersion} on this host: target {targetText(target)} vs host{" "}
            {targetText(host)} (mismatch: {mismatched.join(", ")}).
          </div>
          <div className="row">
            <div className="field" style={{ flex: "0 0 180px" }}>
              <label htmlFor="rg-recompile-partition">partition</label>
              <input
                id="rg-recompile-partition"
                value={recompilePartition}
                onChange={(event) => setRecompilePartition(event.target.value)}
              />
            </div>
            <div className="field" style={{ flex: "0 1 240px" }}>
              <label htmlFor="rg-recompile-version">new_version (blank = generated)</label>
              <input
                id="rg-recompile-version"
                value={recompileNewVersion}
                onChange={(event) => setRecompileNewVersion(event.target.value)}
                placeholder={`${effectiveVersion}-recompiled`}
              />
            </div>
            <button
              type="button"
              className="btn primary"
              style={{ alignSelf: "flex-end" }}
              disabled={recompileMutation.isPending}
              onClick={() => recompileMutation.mutate()}
            >
              {recompileMutation.isPending
                ? "Recompiling on this host…"
                : "Recompile for Server Architecture"}
            </button>
          </div>
          {recompileMutation.isError && <ErrorNote error={recompileMutation.error} />}
          {recompileMutation.isPending && (
            <Loading label="Recompiling from the saved quantised model in a child process…" />
          )}
          {recompileMutation.data && (
            <div className="ok-text" style={{ marginTop: 8 }}>
              Recompiled {recompileMutation.data.from_version} →{" "}
              <span className="mono-cell">{recompileMutation.data.version}</span> · target{" "}
              {targetText(asRecord(recompileMutation.data.target))}
              {recompileMutation.data.metrics
                ? ` · simulated accuracy ${fmtNum(asRecord(recompileMutation.data.metrics).accuracy_simulated)}`
                : ""}
            </div>
          )}
        </Card>
      )}

      <Card
        title="Lifecycle"
        sub="candidate → validated → staging → production → archived. Each stage points at its most recently promoted version through the matching lifecycle alias."
      >
        {registry ? (
          <>
            <div className="row" style={{ flexWrap: "wrap", alignItems: "stretch" }}>
              {STATES.map((stage) => {
                const stageVersions = versionIds.filter(
                  (id) => versions[id]?.state === stage,
                );
                const pointer = registry.aliases?.[stage];
                return (
                  <div
                    key={stage}
                    className="card"
                    style={{
                      flex: "1 1 150px",
                      padding: 10,
                      borderTop:
                        promoteState === stage ? "3px solid var(--accent)" : undefined,
                      cursor: "pointer",
                    }}
                    onClick={() => setPromoteState(stage)}
                    title={`Use ${stage} for the promote form`}
                  >
                    <div className="row" style={{ justifyContent: "space-between" }}>
                      <strong>{stage}</strong>
                      <Badge tone={pointer ? "ok" : "muted"}>
                        {stageVersions.length} version{stageVersions.length === 1 ? "" : "s"}
                      </Badge>
                    </div>
                    <div className="hint" style={{ marginTop: 4 }}>
                      alias pointer:{" "}
                      <span className="mono-cell">{pointer ? String(pointer) : "—"}</span>
                    </div>
                    <div className="muted" style={{ fontSize: 11 }}>
                      {stageVersions.length
                        ? `${stageVersions.join(", ")} in this state`
                        : "no version in this state"}
                    </div>
                  </div>
                );
              })}
            </div>
            <div className="hint" style={{ marginTop: 6 }}>
              Click a stage to preselect it in the promote form below.
            </div>
            <Table<BundleVersionEntry>
              columns={["Version", "State", "Aliases", "Target", "Estimator", "Created"]}
              rows={versionIds.map((id) => ({ ...versions[id], version: versions[id].version ?? id }))}
              keyOf={(entry) => entry.version}
              render={(entry) => [
                <td key="v" className="mono-cell">
                  {entry.version}
                </td>,
                <td key="s">
                  <Badge tone={entry.state === "production" ? "ok" : "muted"}>
                    {String(entry.state ?? "candidate")}
                  </Badge>
                </td>,
                <td key="a">
                  {aliasForVersion(
                    entry.version,
                    registry.aliases ?? {},
                    registry.named_aliases ?? {},
                  ).join(", ") || "—"}
                </td>,
                <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
                  {targetText(targetOf(entry))}
                </td>,
                <td key="e">{String(entry.estimator ?? "—")}</td>,
                <td key="c">{String(entry.created_at ?? "—")}</td>,
              ]}
            />
          </>
        ) : (
          <div className="muted">No registry data yet.</div>
        )}
      </Card>

      <Card
        title="Promote (multi-approver)"
        sub="Record free-text approver names in the audit log and enforce a minimum number of unique approvers for this transition."
      >
        <div className="row">
          <div className="field" style={{ flex: "0 1 160px" }}>
            <label htmlFor="rg-promote-state">state</label>
            <select
              id="rg-promote-state"
              value={promoteState}
              onChange={(event) => setPromoteState(event.target.value)}
            >
              {STATES.map((stage) => (
                <option key={stage} value={stage}>
                  {stage}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 240px" }}>
            <label htmlFor="rg-approvers">approvers (comma or space separated)</label>
            <input
              id="rg-approvers"
              value={approversText}
              onChange={(event) => setApproversText(event.target.value)}
              placeholder="e.g. alice, bob"
            />
          </div>
          <div className="field" style={{ flex: "0 0 130px" }}>
            <label htmlFor="rg-required">required_approvals</label>
            <input
              id="rg-required"
              type="number"
              min={0}
              max={10}
              value={requiredApprovals}
              onChange={(event) => setRequiredApprovals(Number(event.target.value))}
            />
          </div>
          <label className="radio-row" style={{ margin: 0, alignSelf: "flex-end" }}>
            <input
              type="checkbox"
              checked={allowCross}
              disabled={hasMismatch && promoteState === "production"}
              onChange={(event) => setAllowCross(event.target.checked)}
            />
            allow_cross_architecture (record only)
          </label>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={
              promoteMutation.isPending || !effectiveVersion || promoteBlocked
            }
            title={
              promoteBlocked
                ? "Direct promotion to production is disabled on an architecture mismatch; recompile for this host first."
                : undefined
            }
            onClick={() => promoteMutation.mutate()}
          >
            {promoteMutation.isPending ? "Promoting…" : `Promote ${effectiveVersion} → ${promoteState}`}
          </button>
        </div>
        {promoteBlocked && (
          <div className="warn-note" style={{ marginTop: 8 }}>
            Direct promotion to <strong>production</strong> is disabled: {effectiveVersion} was
            compiled for {targetText(target)} but this host is {targetText(host)}. Use{" "}
            <strong>Recompile for Server Architecture</strong> above, then promote the new
            version.
          </div>
        )}
        <div className="hint">
          {promoteNeedsApprovals
            ? `At least ${requiredApprovals} unique approver(s) must be recorded; the API refuses fewer with reason insufficient-approvals.`
            : "required_approvals = 0 records any supplied approvers but enforces no minimum."}{" "}
          Approver names are free text here; once request authentication is enforced they should
          be verified identities, not typed strings.
        </div>
        {promoteMutation.isError && <ErrorNote error={promoteMutation.error} />}
        {promoteMutation.data && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            Promoted{" "}
            <span className="mono-cell">{promoteMutation.data.version}</span> →{" "}
            <strong>{promoteMutation.data.state}</strong> · {String(promoteMutation.data.note)}
            {promoteMutation.data.approvers && promoteMutation.data.approvers.length > 0
              ? ` · approvals recorded: ${promoteMutation.data.approvals_recorded ?? 0} (${promoteMutation.data.approvers.join(", ")})`
              : ""}
          </div>
        )}
      </Card>

      <Card
        title="Named aliases"
        sub="Human-readable pointers (baseline, best-f1) kept separately from lifecycle aliases."
      >
        <div className="row">
          <div className="field" style={{ flex: "0 1 200px" }}>
            <label htmlFor="rg-alias-name">name</label>
            <input
              id="rg-alias-name"
              value={aliasName}
              onChange={(event) => setAliasName(event.target.value)}
              placeholder="e.g. baseline"
            />
          </div>
          <div className="field" style={{ flex: "1 1 220px" }}>
            <label htmlFor="rg-alias-version">model_version</label>
            <select
              id="rg-alias-version"
              value={effectiveAliasVersion}
              onChange={(event) => setAliasVersion(event.target.value)}
            >
              {versionIds.length === 0 && <option value="">— no versions —</option>}
              {versionIds.map((id) => (
                <option key={id} value={id}>
                  {id}
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={aliasSetMutation.isPending || !aliasName.trim() || !effectiveAliasVersion}
            onClick={() => aliasSetMutation.mutate()}
          >
            {aliasSetMutation.isPending ? "Saving alias…" : "Set alias"}
          </button>
        </div>
        {aliasSetMutation.isError && <ErrorNote error={aliasSetMutation.error} />}
        {aliasDeleteMutation.isError && <ErrorNote error={aliasDeleteMutation.error} />}
        <Table<{ name: string; model_version: string; state: string; created_at: string; created_by: string }>
          columns={["Alias", "Model version", "State", "Created", "Created by", "Actions"]}
          rows={namedRows}
          keyOf={(row) => row.name}
          empty="No named aliases yet."
          render={(row) => [
            <td key="n" className="mono-cell">
              {row.name}
            </td>,
            <td key="v" className="mono-cell">
              {row.model_version}
            </td>,
            <td key="s">{row.state}</td>,
            <td key="c">{row.created_at}</td>,
            <td key="b">{row.created_by}</td>,
            <td key="a">
              <button
                type="button"
                className="btn small"
                disabled={aliasDeleteMutation.isPending}
                onClick={() => aliasDeleteMutation.mutate(row.name)}
              >
                Delete
              </button>
            </td>,
          ]}
        />
      </Card>

      <Card
        title="Rollback"
        sub="Point a lifecycle alias back at a prior version; the rollback is recorded in audit history."
      >
        <div className="row">
          <div className="field" style={{ flex: "0 1 160px" }}>
            <label htmlFor="rg-rollback-state">state alias</label>
            <select
              id="rg-rollback-state"
              value={rollbackState}
              onChange={(event) => setRollbackState(event.target.value)}
            >
              {STATES.map((stage) => (
                <option key={stage} value={stage}>
                  {stage}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 260px" }}>
            <label htmlFor="rg-rollback-target">model_version (blank = previous in this state)</label>
            <select
              id="rg-rollback-target"
              value={rollbackTarget}
              onChange={(event) => setRollbackTarget(event.target.value)}
            >
              <option value="">— automatic (previous promoted version) —</option>
              {versionIds.map((id) => (
                <option key={id} value={id}>
                  {id} ({String(versions[id]?.state ?? "candidate")})
                </option>
              ))}
            </select>
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={rollbackMutation.isPending}
            onClick={() => rollbackMutation.mutate()}
          >
            {rollbackMutation.isPending ? "Rolling back…" : `Rollback ${rollbackState}`}
          </button>
        </div>
        <div className="hint">
          Current pointer:{" "}
          <span className="mono-cell">{registry?.aliases?.[rollbackState] ?? "—"}</span>. A
          rollback moves the alias only; a version&apos;s own <span className="mono-cell">state</span>{" "}
          field is unchanged.
        </div>
        {rollbackMutation.isError && <ErrorNote error={rollbackMutation.error} />}
        {rollbackMutation.data && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            {rollbackMutation.data.state} alias: {rollbackMutation.data.previous ?? "—"} →{" "}
            <span className="mono-cell">{rollbackMutation.data.model_version ?? "—"}</span>
          </div>
        )}
      </Card>

      <Card
        title="Audit history"
        sub="Newest first. Includes the alias that was acted on, the version, transition, approver names and actor."
      >
        <Table<Record<string, unknown>>
          columns={["Timestamp", "Event", "Alias", "Version", "From", "To", "Approver", "Actor", "Details"]}
          rows={auditRows}
          keyOf={(row, index) =>
            `${String(row.timestamp ?? "")}-${String(row.event_type ?? row.action ?? "")}-${index}`
          }
          empty="No audit events recorded yet."
          render={(row) => [
            <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
              {String(row.timestamp ?? "—")}
            </td>,
            <td key="e">{String(row.event_type ?? row.action ?? "—")}</td>,
            <td key="a">
              <Badge tone="info">{auditAlias(row)}</Badge>
            </td>,
            <td key="v" className="mono-cell">
              {auditVersion(row)}
            </td>,
            <td key="f" className="mono-cell">
              {auditFrom(row)}
            </td>,
            <td key="to" className="mono-cell">
              {auditTo(row)}
            </td>,
            <td key="ap">{String(row.approver ?? "—")}</td>,
            <td key="ac">{String(row.actor ?? "—")}</td>,
            <td key="d" className="mono-cell" style={{ fontSize: 11 }}>
              {auditDetail(row)}
            </td>,
          ]}
        />
      </Card>
    </div>
  );
}

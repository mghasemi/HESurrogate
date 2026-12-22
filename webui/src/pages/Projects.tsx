/**
 * P7.4 — Research projects: questions, hypotheses, append-only evidence and a cited draft.
 *
 * Project records live under `/api/projects`; artifacts (partitions, HEModelBundle versions,
 * jobs) are attached by appending evidence entries that reference the exact version / job id
 * / partition, so a reader can re-open the artifact instead of trusting the prose.
 *
 * The optional "Draft Synthesis" is a deterministic local Markdown draft built only from
 * the project fields and the computed artifacts on screen — it is not an LLM call and every
 * artifact claim carries a citation.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  appendEvidence,
  createProject,
  describeTask,
  getProject,
  listBundles,
  listJobs,
  listProjects,
  listTasks,
  updateProject,
} from "../api";
import type {
  BundleVersionEntry,
  EvidenceAppend,
  Project,
} from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
  downloadBlob,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const TRANSITIONS: Record<string, string[]> = {
  proposed: ["under_investigation"],
  under_investigation: ["supported", "contradicted", "inconclusive"],
  supported: ["under_investigation"],
  contradicted: ["under_investigation"],
  inconclusive: ["under_investigation"],
};

const EVIDENCE_KINDS: Array<EvidenceAppend["kind"]> = [
  "experiment",
  "compilation",
  "evaluation",
  "fidelity",
  "gate",
  "note",
];

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function statusTone(status: string): "ok" | "warn" | "err" | "info" | "muted" {
  if (status === "supported") return "ok";
  if (status === "contradicted") return "err";
  if (status === "inconclusive") return "warn";
  if (status === "under_investigation") return "info";
  return "muted";
}

function bundleMetrics(entry: BundleVersionEntry): Record<string, unknown> {
  return asRecord(entry.metrics);
}

function bundleFhe(entry: BundleVersionEntry): Record<string, unknown> {
  return asRecord(entry.fhe);
}

function buildSynthesis(
  project: Project,
  detail: Project,
  bundles: BundleVersionEntry[],
  jobs: Array<Record<string, unknown>>,
  partitions: Array<Record<string, unknown>>,
  taskName: string | null,
): string {
  const evidence = detail.evidence ?? [];
  const lines: string[] = [];
  lines.push("# Draft Synthesis (local, deterministic)");
  lines.push("");
  lines.push("> Generated locally from the project record and the computed artifacts on this");
  lines.push("> page. No LLM call was made; citations [E#], [B#] and [D#] point at evidence");
  lines.push("> entries, bundle versions and dataset partitions that can be re-opened.");
  lines.push("");
  lines.push(`## ${project.title}`);
  lines.push("");
  lines.push(`- **Status:** ${detail.status ?? project.status}`);
  lines.push(`- **Task:** ${taskName ?? "unassigned"}`);
  lines.push("");
  lines.push("**Question.** " + detail.question);
  lines.push("");
  lines.push("**Hypothesis.** " + detail.hypothesis);
  lines.push("");
  if (detail.decision) {
    lines.push("**Decision criterion.** " + detail.decision);
    lines.push("");
  }

  lines.push("## Evidence trail");
  lines.push("");
  if (!evidence.length) {
    lines.push("_No evidence has been appended yet._");
  } else {
    evidence.forEach((entry, index) => {
      const refs = Object.keys(entry.refs ?? {}).length
        ? ` refs: \`${JSON.stringify(entry.refs)}\``
        : "";
      lines.push(
        `${index + 1}. **[E${index + 1}]** (${entry.kind}, ${entry.recorded_at} by ${entry.recorded_by}) ${entry.summary}${refs}`,
      );
    });
  }
  lines.push("");

  lines.push("## Computed FHE artifacts");
  lines.push("");
  if (!taskName) {
    lines.push("_This project is not linked to a task, so there are no task artifacts to cite._");
  } else {
    if (partitions.length) {
      lines.push("### Dataset partitions");
      partitions.forEach((partition, index) => {
        lines.push(
          `- **[D${index + 1}]** partition \`${String(partition.name ?? "—")}\` — ${String(partition.rows ?? "—")} row(s), ${Array.isArray(partition.columns) ? (partition.columns as unknown[]).length : "—"} column(s).`,
        );
      });
      lines.push("");
    } else {
      lines.push("_No dataset partitions found for this task._");
      lines.push("");
    }
    if (bundles.length) {
      lines.push("### HEModelBundle versions (recorded manifest metrics)");
      bundles.forEach((entry, index) => {
        const metrics = bundleMetrics(entry);
        const fhe = bundleFhe(entry);
        lines.push(
          `- **[B${index + 1}]** version \`${entry.version}\` (state ${String(entry.state ?? "candidate")}, estimator ${String(entry.estimator ?? "—")}): ` +
            `accuracy clear ${fmtNum(metrics.accuracy_clear)}, simulated ${fmtNum(metrics.accuracy_simulated)}, ` +
            `label agreement ${fmtNum(metrics.label_agreement)}, ` +
            `max bit-width ${fmtNum(fhe.max_integer_bit_width)}, PBS ${fmtNum(fhe.programmable_bootstrap_count)}, ` +
            `manifest ${String(entry.manifest_digest ?? "—").slice(0, 12)}.`,
        );
        lines.push(
          "  _These are manifest/simulated numbers recorded at compile time; they are not an encrypted-execution claim._",
        );
      });
      lines.push("");
    } else {
      lines.push("_No registered bundles found for this task._");
      lines.push("");
    }
    lines.push("### Recent jobs");
    if (jobs.length) {
      jobs.slice(0, 8).forEach((job, index) => {
        lines.push(
          `- **[J${index + 1}]** job \`${String(job.job_id ?? "—")}\` kind ${String(job.kind ?? "—")} status ${String(job.status ?? "—")} (${String(job.created_at ?? "—")}).`,
        );
      });
    } else {
      lines.push("_No jobs found for this task._");
    }
    lines.push("");
  }

  lines.push("## Draft conclusion");
  lines.push("");
  const simulated = bundles
    .map((entry) => bundleMetrics(entry).accuracy_simulated)
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  const bits = bundles
    .map((entry) => bundleFhe(entry).max_integer_bit_width)
    .filter((value): value is number => typeof value === "number" && Number.isFinite(value));
  lines.push(
    `Status is \`${detail.status}\` with ${evidence.length} evidence entr${evidence.length === 1 ? "y" : "ies"}. ` +
      `${bundles.length} registered bundle version(s) on task \`${taskName ?? "—"}\`; ` +
      (simulated.length
        ? `simulated accuracy range [${Math.min(...simulated).toFixed(4)}, ${Math.max(...simulated).toFixed(4)}], `
        : "no simulated accuracy recorded, ") +
      (bits.length
        ? `max integer bit-width range [${Math.min(...bits)}, ${Math.max(...bits)}].`
        : "no circuit bit-width recorded."),
  );
  lines.push("");
  lines.push(
    "_This draft is a starting point for the researcher; it asserts nothing beyond the cited records._",
  );
  return lines.join("\n");
}

export default function Projects() {
  const { task: topTask } = useTask();
  const queryClient = useQueryClient();

  const [createTitle, setCreateTitle] = useState("");
  const [createQuestion, setCreateQuestion] = useState("");
  const [createHypothesis, setCreateHypothesis] = useState("");
  const [createTask, setCreateTask] = useState("");
  const [createDecision, setCreateDecision] = useState("");
  const [selectedId, setSelectedId] = useState("");
  const [decisionEdit, setDecisionEdit] = useState("");
  const [notesEdit, setNotesEdit] = useState("");
  const [evidenceKind, setEvidenceKind] = useState<EvidenceAppend["kind"]>("note");
  const [evidenceSummary, setEvidenceSummary] = useState("");
  const [evidenceRefs, setEvidenceRefs] = useState("{}");
  const [evidenceError, setEvidenceError] = useState<string | null>(null);
  const [draft, setDraft] = useState("");

  const projectsQ = useQuery({ queryKey: ["projects"], queryFn: () => listProjects(), retry: false });
  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: () => listTasks({ silent: true }), retry: false });
  const projects = projectsQ.data?.projects ?? [];
  const tasks = tasksQ.data?.tasks ?? [];
  const effectiveSelectedId =
    selectedId && projects.some((item) => item.project_id === selectedId)
      ? selectedId
      : (projects[0]?.project_id ?? "");
  const effectiveCreateTask =
    createTask && tasks.includes(createTask)
      ? createTask
      : topTask && tasks.includes(topTask)
        ? topTask
        : (tasks[0] ?? "");

  const detailQ = useQuery({
    queryKey: ["project", effectiveSelectedId],
    queryFn: () => getProject(effectiveSelectedId),
    enabled: !!effectiveSelectedId,
    retry: false,
  });
  const detail = detailQ.data;
  const projectTask = detail?.task_name ?? null;

  const bundlesQ = useQuery({
    queryKey: ["project-bundles", projectTask],
    queryFn: () => listBundles(projectTask as string),
    enabled: !!projectTask,
    retry: false,
  });
  const jobsQ = useQuery({
    queryKey: ["project-jobs", projectTask],
    queryFn: () => listJobs(projectTask as string, { silent: true }),
    enabled: !!projectTask,
    retry: false,
  });
  const describeQ = useQuery({
    queryKey: ["project-task-description", projectTask],
    queryFn: () => describeTask(projectTask as string),
    enabled: !!projectTask,
    retry: false,
  });

  const bundles = bundlesQ.data?.versions ?? [];
  const jobs = jobsQ.data?.jobs ?? [];
  const partitions = describeQ.data?.partitions ?? [];

  const invalidate = (projectId: string) => {
    void queryClient.invalidateQueries({ queryKey: ["projects"] });
    void queryClient.invalidateQueries({ queryKey: ["project", projectId] });
    void queryClient.invalidateQueries({ queryKey: ["project-bundles"] });
    void queryClient.invalidateQueries({ queryKey: ["project-jobs"] });
    void queryClient.invalidateQueries({ queryKey: ["global-logs"] });
  };

  const createMutation = useMutation({
    mutationFn: () =>
      createProject({
        title: createTitle.trim(),
        question: createQuestion.trim(),
        hypothesis: createHypothesis.trim(),
        task_name: effectiveCreateTask || null,
        decision: createDecision.trim() || null,
      }),
    onSuccess: (created) => {
      setCreateTitle("");
      setCreateQuestion("");
      setCreateHypothesis("");
      setCreateDecision("");
      setSelectedId(created.project_id);
      invalidate(created.project_id);
    },
  });

  const statusMutation = useMutation({
    mutationFn: (status: string) => updateProject(effectiveSelectedId, { status }),
    onSuccess: () => invalidate(effectiveSelectedId),
  });
  const editMutation = useMutation({
    mutationFn: () =>
      updateProject(effectiveSelectedId, {
        decision: decisionEdit,
        notes: notesEdit,
      }),
    onSuccess: (updated) => {
      setDecisionEdit(String(updated.decision ?? ""));
      setNotesEdit(String(updated.notes ?? ""));
      invalidate(effectiveSelectedId);
    },
  });
  const evidenceMutation = useMutation({
    mutationFn: (body: EvidenceAppend) => appendEvidence(effectiveSelectedId, body),
    onSuccess: () => {
      setEvidenceSummary("");
      setEvidenceRefs("{}");
      setEvidenceError(null);
      invalidate(effectiveSelectedId);
    },
  });

  const allowedTransitions = detail ? (TRANSITIONS[detail.status] ?? []) : [];
  const evidenceCount = detail?.evidence?.length ?? 0;

  const attachManual = () => {
    if (!evidenceSummary.trim()) {
      setEvidenceError("Summary is required.");
      return;
    }
    let refs: Record<string, unknown> = {};
    try {
      const parsed = JSON.parse(evidenceRefs.trim() || "{}");
      if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
        throw new Error("refs must be a JSON object");
      }
      refs = parsed as Record<string, unknown>;
    } catch (error) {
      setEvidenceError(`refs JSON is invalid: ${error instanceof Error ? error.message : String(error)}`);
      return;
    }
    setEvidenceError(null);
    evidenceMutation.mutate({ kind: evidenceKind, summary: evidenceSummary.trim(), refs });
  };

  const attachBundle = (entry: BundleVersionEntry) => {
    const metrics = bundleMetrics(entry);
    const fhe = bundleFhe(entry);
    const summary =
      `Bundle ${entry.version} (${entry.estimator ?? "—"}) on task ${projectTask}: ` +
      `accuracy clear ${fmtNum(metrics.accuracy_clear)}, simulated ${fmtNum(metrics.accuracy_simulated)}, ` +
      `label agreement ${fmtNum(metrics.label_agreement)}, max bit-width ${fmtNum(fhe.max_integer_bit_width)}, ` +
      `PBS ${fmtNum(fhe.programmable_bootstrap_count)}.`;
    evidenceMutation.mutate({
      kind: "compilation",
      summary,
      refs: {
        version: entry.version,
        manifest_digest: entry.manifest_digest ?? null,
        estimator: entry.estimator ?? null,
        metrics: {
          accuracy_clear: metrics.accuracy_clear ?? null,
          accuracy_simulated: metrics.accuracy_simulated ?? null,
          label_agreement: metrics.label_agreement ?? null,
        },
        max_integer_bit_width: fhe.max_integer_bit_width ?? null,
        programmable_bootstrap_count: fhe.programmable_bootstrap_count ?? null,
      },
    });
  };

  const attachJob = (job: Record<string, unknown>) => {
    const kind = String(job.kind ?? "");
    const evidenceKind: EvidenceAppend["kind"] = kind.includes("compile") ? "compilation" : "experiment";
    evidenceMutation.mutate({
      kind: evidenceKind,
      summary: `Job ${String(job.job_id ?? "—")} (${kind}) on task ${projectTask} finished ${String(job.status ?? "—")} at ${String(job.updated_at ?? job.created_at ?? "—")}.`,
      refs: { job_id: String(job.job_id ?? ""), kind, status: String(job.status ?? "") },
    });
  };

  const attachPartition = (partition: Record<string, unknown>) => {
    evidenceMutation.mutate({
      kind: "note",
      summary: `Dataset partition ${String(partition.name ?? "—")} on task ${projectTask}: ${String(partition.rows ?? "—")} row(s).`,
      refs: {
        partition: String(partition.name ?? ""),
        rows: partition.rows ?? null,
        columns: Array.isArray(partition.columns) ? (partition.columns as unknown[]) : null,
      },
    });
  };

  const generateDraft = () => {
    if (!detail) return;
    setDraft(
      buildSynthesis(
        detail as unknown as Project,
        detail,
        bundles,
        jobs as unknown as Array<Record<string, unknown>>,
        partitions as unknown as Array<Record<string, unknown>>,
        projectTask,
      ),
    );
  };

  const copyDraft = async () => {
    if (!draft) return;
    try {
      await navigator.clipboard.writeText(draft);
    } catch {
      /* clipboard unavailable */
    }
  };

  const evidenceRows = useMemo(() => detail?.evidence ?? [], [detail]);

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Projects</h1>
          <Badge tone="info">{projects.length} project(s)</Badge>
        </div>
        <p className="page-desc">
          Group tasks, dataset partitions, HEModelBundle versions and jobs under a research
          question and hypothesis. Evidence is append-only; artifacts are linked by exact
          version / job id / partition reference.
        </p>
      </div>

      <Card title="New research project" sub="POST /api/projects — starts in state proposed.">
        <div className="row">
          <div className="field" style={{ flex: "1 1 240px" }}>
            <label htmlFor="pr-title">title</label>
            <input id="pr-title" value={createTitle} onChange={(event) => setCreateTitle(event.target.value)} />
          </div>
          <div className="field" style={{ flex: "0 1 220px" }}>
            <label htmlFor="pr-task">task</label>
            <select
              id="pr-task"
              value={effectiveCreateTask}
              onChange={(event) => setCreateTask(event.target.value)}
            >
              <option value="">(unassigned)</option>
              {tasks.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 260px" }}>
            <label htmlFor="pr-decision">decision criterion (optional)</label>
            <input
              id="pr-decision"
              value={createDecision}
              onChange={(event) => setCreateDecision(event.target.value)}
              placeholder="e.g. promote if simulated accuracy >= 0.8 and bit-width <= 16"
            />
          </div>
        </div>
        <div className="row">
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label htmlFor="pr-question">research question</label>
            <textarea
              id="pr-question"
              rows={2}
              value={createQuestion}
              onChange={(event) => setCreateQuestion(event.target.value)}
            />
          </div>
          <div className="field" style={{ flex: "1 1 320px" }}>
            <label htmlFor="pr-hypothesis">hypothesis</label>
            <textarea
              id="pr-hypothesis"
              rows={2}
              value={createHypothesis}
              onChange={(event) => setCreateHypothesis(event.target.value)}
            />
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={
              createMutation.isPending ||
              createTitle.trim().length < 3 ||
              createQuestion.trim().length < 3 ||
              createHypothesis.trim().length < 3
            }
            onClick={() => createMutation.mutate()}
          >
            {createMutation.isPending ? "Creating…" : "Create project"}
          </button>
        </div>
        {createMutation.isError && <ErrorNote error={createMutation.error} />}
      </Card>

      <Card title="Project index" sub="Newest first; open a row to inspect its evidence and attach artifacts.">
        {projectsQ.isLoading && <Loading label="Loading projects…" />}
        {projectsQ.isError && <ErrorNote error={projectsQ.error} />}
        <Table<Project>
          columns={["Title", "Status", "Task", "Evidence", "Created by", "Updated", "Actions"]}
          rows={projects}
          keyOf={(project) => project.project_id}
          empty="No research projects yet; create one above."
          render={(project) => [
            <td key="t">
              <strong>{project.title}</strong>
              <div className="muted" style={{ fontSize: 11 }}>
                {project.question}
              </div>
            </td>,
            <td key="s">
              <Badge tone={statusTone(project.status)}>{project.status}</Badge>
            </td>,
            <td key="k" className="mono-cell">
              {project.task_name ?? "—"}
            </td>,
            <td key="e">{project.evidence_count ?? 0}</td>,
            <td key="b">{project.created_by}</td>,
            <td key="u" className="mono-cell" style={{ fontSize: 11 }}>
              {project.updated_at}
            </td>,
            <td key="a">
              <button
                type="button"
                className="btn small"
                onClick={() => {
                  setSelectedId(project.project_id);
                  setDraft("");
                }}
              >
                {effectiveSelectedId === project.project_id ? "Open" : "Inspect"}
              </button>
            </td>,
          ]}
        />
      </Card>

      {!effectiveSelectedId && <EmptyState title="No project selected" hint="Create a project to start an evidence trail." />}

      {effectiveSelectedId && (
        <Card
          title={`Project ${effectiveSelectedId}`}
          sub="Hypothesis lifecycle, decision/notes, append-only evidence and artifact links."
        >
          {detailQ.isLoading && <Loading label="Loading project…" />}
          {detailQ.isError && <ErrorNote error={detailQ.error} />}
          {detail && (
            <>
              <div className="grid cols-4">
                <Stat label="Status" value={<Badge tone={statusTone(detail.status)}>{detail.status}</Badge>} sub={`created by ${detail.created_by}`} />
                <Stat label="Task" value={detail.task_name ?? "unassigned"} sub={`${partitions.length} partition(s) · ${bundles.length} bundle(s) · ${jobs.length} job(s)`} />
                <Stat label="Evidence entries" value={String(evidenceCount)} sub="append-only" />
                <Stat label="Updated" value={detail.updated_at} sub={`history events ${detail.history?.length ?? 0}`} />
              </div>

              <div style={{ marginTop: 10 }}>
                <strong>{detail.title}</strong>
                <p style={{ margin: "4px 0" }}>
                  <span className="muted">Question:</span> {detail.question}
                </p>
                <p style={{ margin: "4px 0" }}>
                  <span className="muted">Hypothesis:</span> {detail.hypothesis}
                </p>
                {detail.decision && (
                  <p style={{ margin: "4px 0" }}>
                    <span className="muted">Decision criterion:</span> {detail.decision}
                  </p>
                )}
              </div>

              <div className="row" style={{ marginTop: 10, alignItems: "center", flexWrap: "wrap" }}>
                <span className="muted">Allowed next status:</span>
                {allowedTransitions.length ? (
                  allowedTransitions.map((next) => (
                    <button
                      key={next}
                      type="button"
                      className="btn small"
                      disabled={statusMutation.isPending}
                      onClick={() => statusMutation.mutate(next)}
                    >
                      → {next}
                    </button>
                  ))
                ) : (
                  <span className="muted">none</span>
                )}
                <span className="hint" style={{ margin: 0 }}>
                  Status transitions are validated by the API (409 on disallowed jumps).
                </span>
              </div>
              {statusMutation.isError && <ErrorNote error={statusMutation.error} />}

              <div className="row" style={{ marginTop: 10, alignItems: "flex-start", flexWrap: "wrap" }}>
                <div className="field" style={{ flex: "1 1 300px" }}>
                  <label htmlFor="pr-dec-edit">decision (editable)</label>
                  <textarea
                    id="pr-dec-edit"
                    rows={2}
                    value={decisionEdit}
                    onChange={(event) => setDecisionEdit(event.target.value)}
                    placeholder={detail.decision ?? ""}
                  />
                </div>
                <div className="field" style={{ flex: "1 1 300px" }}>
                  <label htmlFor="pr-notes">notes (editable)</label>
                  <textarea
                    id="pr-notes"
                    rows={2}
                    value={notesEdit}
                    onChange={(event) => setNotesEdit(event.target.value)}
                    placeholder={detail.notes ?? ""}
                  />
                </div>
                <button
                  type="button"
                  className="btn primary"
                  style={{ alignSelf: "flex-end" }}
                  disabled={editMutation.isPending}
                  onClick={() => editMutation.mutate()}
                >
                  {editMutation.isPending ? "Saving…" : "Save decision & notes"}
                </button>
              </div>
              {editMutation.isError && <ErrorNote error={editMutation.error} />}

              <h3 style={{ fontSize: 14, marginTop: 14 }}>Evidence trail</h3>
              <Table<Record<string, unknown>>
                columns={["Citation", "Kind", "Summary", "Refs", "Recorded at", "Recorded by"]}
                rows={evidenceRows as unknown as Array<Record<string, unknown>>}
                keyOf={(row, index) => String(row.evidence_id ?? index)}
                empty="No evidence appended yet."
                render={(row, index) => [
                  <td key="c">
                    <Badge tone="info">E{index + 1}</Badge>
                  </td>,
                  <td key="k">{String(row.kind ?? "—")}</td>,
                  <td key="s">{String(row.summary ?? "—")}</td>,
                  <td key="r" className="mono-cell" style={{ fontSize: 11 }}>
                    {JSON.stringify(row.refs ?? {})}
                  </td>,
                  <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
                    {String(row.recorded_at ?? "—")}
                  </td>,
                  <td key="b">{String(row.recorded_by ?? "—")}</td>,
                ]}
              />

              <h3 style={{ fontSize: 14, marginTop: 14 }}>Append evidence</h3>
              <div className="row">
                <div className="field" style={{ flex: "0 1 160px" }}>
                  <label htmlFor="pr-ev-kind">kind</label>
                  <select
                    id="pr-ev-kind"
                    value={evidenceKind}
                    onChange={(event) => setEvidenceKind(event.target.value as EvidenceAppend["kind"])}
                  >
                    {EVIDENCE_KINDS.map((kind) => (
                      <option key={kind} value={kind}>
                        {kind}
                      </option>
                    ))}
                  </select>
                </div>
                <div className="field" style={{ flex: "1 1 360px" }}>
                  <label htmlFor="pr-ev-summary">summary</label>
                  <input
                    id="pr-ev-summary"
                    value={evidenceSummary}
                    onChange={(event) => setEvidenceSummary(event.target.value)}
                    placeholder="what was observed — keep it factual and citable"
                  />
                </div>
              </div>
              <div className="row">
                <div className="field" style={{ flex: "1 1 420px" }}>
                  <label htmlFor="pr-ev-refs">refs (JSON object; e.g. version, job_id, manifest_digest)</label>
                  <textarea
                    id="pr-ev-refs"
                    rows={2}
                    value={evidenceRefs}
                    onChange={(event) => setEvidenceRefs(event.target.value)}
                  />
                </div>
                <button
                  type="button"
                  className="btn primary"
                  style={{ alignSelf: "flex-end" }}
                  disabled={evidenceMutation.isPending || !evidenceSummary.trim()}
                  onClick={attachManual}
                >
                  {evidenceMutation.isPending ? "Appending…" : "Append evidence"}
                </button>
              </div>
              {evidenceError && <ErrorNote error={evidenceError} />}
              {evidenceMutation.isError && <ErrorNote error={evidenceMutation.error} />}
            </>
          )}
        </Card>
      )}

      {effectiveSelectedId && detail && (
        <Card
          title="Related artifacts on the project task"
          sub="One-click evidence links: attach a partition, a registered HEModelBundle version or a job reference."
        >
          {!detail.task_name ? (
            <div className="muted">
              This project is not linked to a task, so no task artifacts can be attached.
            </div>
          ) : (
            <>
              <h3 style={{ fontSize: 14 }}>Dataset partitions</h3>
              {describeQ.isLoading && <Loading label="Loading partitions…" />}
              {describeQ.isError && <ErrorNote error={describeQ.error} />}
              <Table<Record<string, unknown>>
                columns={["Partition", "Rows", "Columns", "Actions"]}
                rows={partitions as unknown as Array<Record<string, unknown>>}
                keyOf={(row) => String(row.name ?? "—")}
                empty="No partitions found for this task."
                render={(row) => [
                  <td key="n" className="mono-cell">
                    {String(row.name ?? "—")}
                  </td>,
                  <td key="r">{fmtNum(row.rows)}</td>,
                  <td key="c">
                    {Array.isArray(row.columns) ? (row.columns as unknown[]).join(", ") : "—"}
                  </td>,
                  <td key="a">
                    <button
                      type="button"
                      className="btn small"
                      disabled={evidenceMutation.isPending}
                      onClick={() => attachPartition(row)}
                    >
                      Attach as note
                    </button>
                  </td>,
                ]}
              />

              <h3 style={{ fontSize: 14, marginTop: 12 }}>HEModelBundle versions</h3>
              {bundlesQ.isLoading && <Loading label="Loading bundles…" />}
              {bundlesQ.isError && <ErrorNote error={bundlesQ.error} />}
              <Table<BundleVersionEntry>
                columns={["Version", "State", "Estimator", "Clear", "Simulated", "Agreement", "Bit-width", "PBS", "Actions"]}
                rows={bundles}
                keyOf={(entry) => entry.version}
                empty="No registered bundles for this task."
                render={(entry) => {
                  const metrics = bundleMetrics(entry);
                  const fhe = bundleFhe(entry);
                  return [
                    <td key="v" className="mono-cell">
                      {entry.version}
                    </td>,
                    <td key="s">{String(entry.state ?? "candidate")}</td>,
                    <td key="e">{String(entry.estimator ?? "—")}</td>,
                    <td key="c">{fmtNum(metrics.accuracy_clear)}</td>,
                    <td key="si">{fmtNum(metrics.accuracy_simulated)}</td>,
                    <td key="a">{fmtNum(metrics.label_agreement)}</td>,
                    <td key="b">{fmtNum(fhe.max_integer_bit_width)}</td>,
                    <td key="p">{fmtNum(fhe.programmable_bootstrap_count)}</td>,
                    <td key="x">
                      <button
                        type="button"
                        className="btn small"
                        disabled={evidenceMutation.isPending}
                        onClick={() => attachBundle(entry)}
                      >
                        Attach compilation evidence
                      </button>
                    </td>,
                  ];
                }}
              />

              <h3 style={{ fontSize: 14, marginTop: 12 }}>Jobs</h3>
              {jobsQ.isLoading && <Loading label="Loading jobs…" />}
              {jobsQ.isError && <ErrorNote error={jobsQ.error} />}
              <Table<Record<string, unknown>>
                columns={["Job", "Kind", "Status", "Created", "Actions"]}
                rows={(jobs.slice(0, 20) as unknown as Array<Record<string, unknown>>)}
                keyOf={(row) => String(row.job_id ?? "—")}
                empty="No jobs on this task."
                render={(row) => [
                  <td key="j" className="mono-cell" style={{ fontSize: 11 }}>
                    {String(row.job_id ?? "—")}
                  </td>,
                  <td key="k">{String(row.kind ?? "—")}</td>,
                  <td key="s">{String(row.status ?? "—")}</td>,
                  <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
                    {String(row.created_at ?? "—")}
                  </td>,
                  <td key="a">
                    <button
                      type="button"
                      className="btn small"
                      disabled={evidenceMutation.isPending}
                      onClick={() => attachJob(row)}
                    >
                      Attach job reference
                    </button>
                  </td>,
                ]}
              />
            </>
          )}
        </Card>
      )}

      {effectiveSelectedId && detail && (
        <Card
          title="Draft Synthesis (optional, local)"
          sub="Deterministic Markdown draft grounded only in this project's fields, evidence and the computed artifacts above. No LLM call; every claim carries a citation."
        >
          <div className="row" style={{ alignItems: "center", flexWrap: "wrap" }}>
            <button type="button" className="btn primary" onClick={generateDraft}>
              Generate Draft Synthesis
            </button>
            <button
              type="button"
              className="btn small"
              disabled={!draft}
              onClick={() => void copyDraft()}
            >
              Copy Markdown
            </button>
            <button
              type="button"
              className="btn small"
              disabled={!draft}
              onClick={() =>
                downloadBlob(
                  `draft-synthesis-${detail.project_id}.md`,
                  new Blob([draft], { type: "text/markdown" }),
                )
              }
            >
              Download .md
            </button>
            <span className="hint" style={{ margin: 0 }}>
              Cites [E#] evidence entries, [B#] bundle versions, [D#] partitions and [J#] jobs
              exactly as shown on this page.
            </span>
          </div>
          {draft ? (
            <pre className="report-preview" style={{ marginTop: 10 }}>
              {draft}
            </pre>
          ) : (
            <div className="hint" style={{ marginTop: 8 }}>
              No draft generated yet. The draft is an editable starting point, not a result:
              simulated accuracy, bit-width and PBS come from manifest/compile-time records and
              are labelled as such.
            </div>
          )}
        </Card>
      )}
    </div>
  );
}

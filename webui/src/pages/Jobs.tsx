/**
 * P7.1 — Jobs: filterable list, live tracker and cooperative controls.
 *
 * The WebSocket `/api/jobs/{job_id}/stream` pushes status changes; a 2 s poll covers
 * heartbeat/trial telemetry while the socket is open. Pause is cooperative (keeps the
 * checkpoint), cancel abandons the run, and resume is a domain operation that re-submits
 * the identical saved request (the backend refuses a completed job).
 */

import { useEffect, useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  getJob,
  jobLogs,
  listJobs,
  openJobStream,
  resumeExperiment,
  stopJob,
} from "../api";
import type { JobRecord } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  StatusBadge,
  Table,
  fmtNum,
} from "../components/ui";
import { useTask } from "../layout/tasks";

const KIND_FILTERS: Array<{ value: string; label: string; kinds: string[] }> = [
  { value: "", label: "All kinds", kinds: [] },
  {
    value: "experiment",
    label: "experiment / baseline",
    kinds: ["fhe_experiment", "fhe_baseline", "experiment"],
  },
  { value: "compile", label: "compile", kinds: ["fhe_compile", "compile"] },
  { value: "nested_cv", label: "nested_cv", kinds: ["nested_cv"] },
  { value: "explain_report", label: "explain_report", kinds: ["explain_report"] },
  { value: "sensitivity", label: "sensitivity", kinds: ["sensitivity"] },
];

const STATUSES = [
  "queued",
  "running",
  "paused",
  "completed",
  "failed",
  "interrupted",
  "timed_out",
  "cancelled",
];

const ACTIVE = new Set(["queued", "running"]);
const RESUMABLE_STATUSES = new Set(["paused", "failed", "interrupted", "timed_out"]);
const EXPERIMENT_KINDS = new Set(["fhe_experiment", "fhe_baseline", "experiment"]);

function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

function jobTitle(record: JobRecord): string {
  return (
    record.label ||
    record.display_name ||
    `${record.kind} · ${String(record.job_id).slice(0, 10)}`
  );
}

function heartbeatAgeSeconds(record: JobRecord | null, now: number): number | null {
  if (!record) return null;
  const stamp = record.heartbeat_at ?? record.updated_at ?? record.created_at;
  if (!stamp) return null;
  const parsed = Date.parse(stamp);
  if (!Number.isFinite(parsed)) return null;
  return Math.max(0, (now - parsed) / 1000);
}

function formatAge(seconds: number | null): string {
  if (seconds === null) return "—";
  if (seconds < 60) return `${seconds.toFixed(0)} s ago`;
  if (seconds < 3600) return `${(seconds / 60).toFixed(1)} min ago`;
  return `${(seconds / 3600).toFixed(1)} h ago`;
}

function TelemetryPanel({ job }: { job: JobRecord | null }) {
  const jobId = job?.job_id;
  const logsQ = useQuery({
    queryKey: ["job-logs-telemetry", jobId],
    queryFn: () => jobLogs(jobId as string, { limit: 120 }),
    enabled: !!jobId,
    retry: false,
    refetchInterval: job && ACTIVE.has(job.status) ? 2000 : false,
  });
  if (!job) return null;
  const result = asRecord(job.result);
  const audit = asRecord(result.audit);
  const fhe = asRecord(audit.fhe);
  const fold = asRecord(fhe.per_fold_telemetry);
  const candidateTrials = Array.isArray(fhe.candidate_trials)
    ? (fhe.candidate_trials as Array<Record<string, unknown>>)
    : [];
  const perTrial = Array.isArray(fhe.per_trial)
    ? (fhe.per_trial as Array<Record<string, unknown>>)
    : [];
  const logTrials = (logsQ.data?.entries ?? [])
    .filter((entry) => entry.trial !== undefined || entry.phase !== undefined || entry.score !== undefined)
    .slice(0, 12);

  const overflowCount =
    typeof fold.overflow_rejections === "number"
      ? fold.overflow_rejections
      : candidateTrials.reduce(
          (total, row) =>
            total + (typeof row.overflow_count === "number" ? row.overflow_count : 0),
          0,
        );
  const bitWidth = asRecord(fold.max_integer_bit_width);

  return (
    <div style={{ marginTop: 12 }}>
      <div className="grid cols-4">
        <Stat
          label="Candidate trials"
          value={candidateTrials.length ? String(candidateTrials.length) : "—"}
          sub={`${perTrial.length} evaluation-history row(s)`}
        />
        <Stat
          label="Bit-width overflow rejections"
          value={String(overflowCount)}
          tone={overflowCount > 0 ? "warn" : undefined}
          sub="folds rejected for exceeding the bit-width budget"
        />
        <Stat
          label="Max integer bit-width"
          value={
            bitWidth.min !== undefined || bitWidth.max !== undefined
              ? `${String(bitWidth.min ?? "—")} – ${String(bitWidth.max ?? "—")}`
              : fmtNum(asRecord(result.leaderboard).max_integer_bit_width)
          }
          sub={`${String(fold.n_folds_scored ?? "—")} fold(s) scored · ${String(fold.compile_failures ?? 0)} compile failure(s)`}
        />
        <Stat
          label="Recent trial log lines"
          value={String(logTrials.length)}
          sub="structured log entries carrying trial/phase/score"
        />
      </div>

      {candidateTrials.length > 0 ? (
        <>
          <h3 style={{ fontSize: 14, marginTop: 10 }}>Candidate trials (from the job result)</h3>
          <Table<Record<string, unknown>>
            columns={["Trial", "Status", "Params", "CV score", "Max bit-width", "Overflow", "Violations", "Error"]}
            rows={[...candidateTrials].slice(-12).reverse()}
            keyOf={(row, index) => `${String(row.trial ?? index)}-${index}`}
            render={(row) => [
              <td key="t" className="mono-cell">
                {String(row.trial ?? "—")}
              </td>,
              <td key="s">{String(row.status ?? "—")}</td>,
              <td key="p" className="mono-cell" style={{ fontSize: 11 }}>
                {Object.entries(asRecord(row.params))
                  .map(([key, value]) => `${key}=${String(value)}`)
                  .join(", ") || "—"}
              </td>,
              <td key="c">{fmtNum(row.cv_score)}</td>,
              <td key="b">{fmtNum(row.max_integer_bit_width)}</td>,
              <td key="o">
                {typeof row.overflow_count === "number" && row.overflow_count > 0 ? (
                  <Badge tone="warn">{String(row.overflow_count)}</Badge>
                ) : (
                  String(row.overflow_count ?? 0)
                )}
              </td>,
              <td key="v" className="mono-cell" style={{ fontSize: 11 }}>
                {Array.isArray(row.violations)
                  ? (row.violations as unknown[]).join(", ") || "—"
                  : "—"}
              </td>,
              <td key="e">{String(row.error ?? "—")}</td>,
            ]}
          />
        </>
      ) : perTrial.length > 0 ? (
        <>
          <h3 style={{ fontSize: 14, marginTop: 10 }}>Trial history (from the job result)</h3>
          <Table<Record<string, unknown>>
            columns={["Trial", "Status", "Score", "Penalised", "FHE params", "Error"]}
            rows={[...perTrial].slice(-12).reverse()}
            keyOf={(row, index) => `${String(row.trial ?? index)}-${index}`}
            render={(row) => [
              <td key="t" className="mono-cell">
                {String(row.trial ?? "—")}
              </td>,
              <td key="s">{String(row.status ?? "—")}</td>,
              <td key="sc">{fmtNum(row.score)}</td>,
              <td key="pe">{row.penalised ? <Badge tone="warn">yes</Badge> : "no"}</td>,
              <td key="p" className="mono-cell" style={{ fontSize: 11 }}>
                {Object.entries(asRecord(row.fhe_params))
                  .map(([key, value]) => `${key}=${String(value)}`)
                  .join(", ") || "—"}
              </td>,
              <td key="e">{String(row.error ?? "—")}</td>,
            ]}
          />
        </>
      ) : null}

      {logTrials.length > 0 && (
        <>
          <h3 style={{ fontSize: 14, marginTop: 10 }}>Recent trial telemetry from logs</h3>
          <Table<(typeof logTrials)[number]>
            columns={["Seq", "Level", "Trial", "Phase", "Score", "Message"]}
            rows={logTrials}
            keyOf={(entry) => `${entry.job_id}-${entry.seq}`}
            render={(entry) => [
              <td key="q" className="mono-cell">
                {String(entry.seq)}
              </td>,
              <td key="l">{String(entry.level)}</td>,
              <td key="t">{entry.trial !== undefined ? String(entry.trial) : "—"}</td>,
              <td key="p">{entry.phase !== undefined ? String(entry.phase) : "—"}</td>,
              <td key="s">{fmtNum(entry.score)}</td>,
              <td key="m">{entry.message}</td>,
            ]}
          />
        </>
      )}
      {candidateTrials.length === 0 && perTrial.length === 0 && logTrials.length === 0 && (
        <div className="hint">
          No trial telemetry yet. Experiment results carry <span className="mono-cell">audit.fhe</span>{" "}
          trials once the job completes; while running, structured log lines with{" "}
          <span className="mono-cell">trial</span> / <span className="mono-cell">phase</span> /{" "}
          <span className="mono-cell">score</span> appear here.
        </div>
      )}
    </div>
  );
}

export default function Jobs() {
  const { task } = useTask();
  const queryClient = useQueryClient();
  const [kindFilter, setKindFilter] = useState("");
  const [statusFilter, setStatusFilter] = useState("");
  const [trackedId, setTrackedId] = useState("");
  const [liveRecord, setLiveRecord] = useState<JobRecord | null>(null);
  const [streamState, setStreamState] = useState<"idle" | "connecting" | "open" | "closed" | "error">("idle");
  const [streamError, setStreamError] = useState<string | null>(null);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    const timer = window.setInterval(() => setNow(Date.now()), 1000);
    return () => window.clearInterval(timer);
  }, []);

  const jobsQ = useQuery({
    queryKey: ["jobs", task],
    queryFn: () => listJobs(task || undefined, { silent: true }),
    retry: false,
    refetchInterval: 4000,
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });

  const trackedQ = useQuery({
    queryKey: ["job", trackedId],
    queryFn: () => getJob(trackedId, { silent: true }),
    enabled: !!trackedId,
    retry: false,
    refetchInterval: (query) => {
      const status = (query.state.data as JobRecord | undefined)?.status;
      return status && !ACTIVE.has(status) ? false : 2000;
    },
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });

  useEffect(() => {
    if (!trackedId) return;
    let active = true;
    const close = openJobStream(trackedId, {
      onOpen: () => {
        if (active) setStreamState("open");
      },
      onRecord: (record) => {
        if (!active) return;
        setLiveRecord(record);
        void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
        if (!ACTIVE.has(record.status)) {
          void queryClient.invalidateQueries({ queryKey: ["job", trackedId] });
        }
      },
      onError: (message) => {
        if (!active) return;
        setStreamError(message);
        setStreamState("error");
      },
      onClose: () => {
        if (active) setStreamState((current) => (current === "error" ? current : "closed"));
      },
    });
    return () => {
      active = false;
      close();
    };
  }, [trackedId, queryClient, task]);

  const tracked: JobRecord | null = useMemo(() => {
    const candidates = [liveRecord, trackedQ.data].filter(Boolean) as JobRecord[];
    if (!candidates.length) return null;
    return candidates.sort((left, right) =>
      String(right.updated_at ?? "").localeCompare(String(left.updated_at ?? "")),
    )[0];
  }, [liveRecord, trackedQ.data]);

  const pauseMutation = useMutation({
    mutationFn: (jobId: string) => stopJob(jobId, "pause"),
    onSuccess: (record) => {
      setLiveRecord(record);
      void queryClient.invalidateQueries({ queryKey: ["job", trackedId] });
      void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
    },
  });
  const cancelMutation = useMutation({
    mutationFn: (jobId: string) => stopJob(jobId, "cancel"),
    onSuccess: (record) => {
      setLiveRecord(record);
      void queryClient.invalidateQueries({ queryKey: ["job", trackedId] });
      void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
    },
  });
  const resumeMutation = useMutation({
    mutationFn: (record: JobRecord) => resumeExperiment(record.task_name, record.job_id),
    onSuccess: (submission) => {
      setTrackedId(submission.job_id);
      setLiveRecord(null);
      setStreamError(null);
      setStreamState("connecting");
      void queryClient.invalidateQueries({ queryKey: ["jobs", task] });
    },
  });

  const rows = useMemo(() => {
    const filter = KIND_FILTERS.find((item) => item.value === kindFilter);
    const allowedKinds = filter?.kinds ?? [];
    return (jobsQ.data?.jobs ?? []).filter((record) => {
      if (allowedKinds.length && !allowedKinds.includes(record.kind)) return false;
      if (statusFilter && record.status !== statusFilter) return false;
      return true;
    });
  }, [jobsQ.data, kindFilter, statusFilter]);

  const activeCount = rows.filter((record) => ACTIVE.has(record.status)).length;
  const trackedAge = heartbeatAgeSeconds(tracked, now);
  const trackedStalled = Boolean(
    tracked && tracked.status === "running" && trackedAge !== null && trackedAge > 30,
  );
  const controlError =
    pauseMutation.error ?? cancelMutation.error ?? resumeMutation.error ?? null;
  const canPause = Boolean(tracked && ACTIVE.has(tracked.status) && !tracked.stop_requested);
  const canCancel = Boolean(tracked && ACTIVE.has(tracked.status));
  const canResume = Boolean(
    tracked &&
      RESUMABLE_STATUSES.has(tracked.status) &&
      EXPERIMENT_KINDS.has(tracked.kind) &&
      tracked.resumable !== false,
  );

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Jobs</h1>
          {task ? <Badge tone="info">{task}</Badge> : <Badge tone="muted">all tasks</Badge>}
        </div>
        <p className="page-desc">
          Background jobs, their structured logs and cooperative controls. Pause keeps the
          checkpoint; cancel is final; resume re-submits the saved request in a fresh process.
        </p>
      </div>

      <Card
        title="Job list"
        sub={`${rows.length} job(s) shown · ${activeCount} active · list refreshes every 4 s`}
      >
        <div className="row">
          <div className="field" style={{ flex: "0 1 190px" }}>
            <label htmlFor="jb-kind">kind</label>
            <select
              id="jb-kind"
              value={kindFilter}
              onChange={(event) => setKindFilter(event.target.value)}
            >
              {KIND_FILTERS.map((item) => (
                <option key={item.value} value={item.value}>
                  {item.label}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 170px" }}>
            <label htmlFor="jb-status">status</label>
            <select
              id="jb-status"
              value={statusFilter}
              onChange={(event) => setStatusFilter(event.target.value)}
            >
              <option value="">All statuses</option>
              {STATUSES.map((status) => (
                <option key={status} value={status}>
                  {status}
                </option>
              ))}
            </select>
          </div>
        </div>
        {jobsQ.isLoading && <Loading label="Loading jobs…" />}
        {jobsQ.isError && <ErrorNote error={jobsQ.error} />}
        <Table<JobRecord>
          columns={["Job", "Kind", "Task", "Status", "Created", "Elapsed", "Heartbeat", "Logs", "Actions"]}
          rows={rows}
          keyOf={(record) => record.job_id}
          empty="No jobs match the current filters."
          render={(record) => {
            const age = heartbeatAgeSeconds(record, now);
            const stalled = record.status === "running" && age !== null && age > 30;
            const logs = record.log_counts;
            return [
              <td key="j">
                <div>
                  <strong>{jobTitle(record)}</strong>
                </div>
                <div className="muted mono-cell" style={{ fontSize: 11 }}>
                  {record.job_id}
                </div>
              </td>,
              <td key="k" className="mono-cell">
                {record.kind}
              </td>,
              <td key="t" className="mono-cell">
                {record.task_name}
              </td>,
              <td key="s">
                <StatusBadge status={record.status} />
                {stalled && (
                  <>
                    {" "}
                    <Badge tone="warn">stalled {age ? `${age.toFixed(0)}s` : ""}</Badge>
                  </>
                )}
              </td>,
              <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
                {record.created_at}
              </td>,
              <td key="e">{fmtNum(record.elapsed_seconds, 1)}</td>,
              <td key="h" className="mono-cell" style={{ fontSize: 11 }}>
                {formatAge(age)}
              </td>,
              <td key="l" className="mono-cell" style={{ fontSize: 11 }}>
                {logs
                  ? `I${logs.INFO ?? 0} W${logs.WARNING ?? 0} E${logs.ERROR ?? 0}${logs.CRITICAL ? ` C${logs.CRITICAL}` : ""}`
                  : "—"}
              </td>,
              <td key="a">
                <button
                  type="button"
                  className="btn small"
                  onClick={() => {
                    setLiveRecord(null);
                    setTrackedId(record.job_id);
                    setStreamError(null);
                    setStreamState("connecting");
                  }}
                >
                  {trackedId === record.job_id ? "Tracking" : "Track"}
                </button>
              </td>,
            ];
          }}
        />
      </Card>

      <Card
        title="Live job tracker"
        sub="WebSocket status stream plus a 2 s record poll for heartbeat and trial telemetry."
      >
        {!trackedId && (
          <div className="muted">
            Select <strong>Track</strong> on a job above to open its WebSocket stream and controls.
          </div>
        )}
        {trackedId && (
          <>
            <div className="row" style={{ alignItems: "center" }}>
              <span className="mono-cell">{trackedId}</span>
              <Badge
                tone={
                  streamState === "open"
                    ? "ok"
                    : streamState === "error"
                      ? "err"
                      : streamState === "connecting"
                        ? "info"
                        : "muted"
                }
              >
                stream: {streamState}
              </Badge>
              <button
                type="button"
                className="btn small"
                onClick={() => {
                  setTrackedId("");
                  setStreamState("idle");
                }}
              >
                Close tracker
              </button>
            </div>
            {streamError && <ErrorNote error={streamError} />}
            {trackedQ.isLoading && !tracked && <Loading label="Loading job…" />}
            {trackedQ.isError && <ErrorNote error={trackedQ.error} />}
            {tracked && (
              <>
                <div className="grid cols-4" style={{ marginTop: 10 }}>
                  <Stat
                    label="Status"
                    value={
                      <>
                        <StatusBadge status={tracked.status} />
                        {trackedStalled && (
                          <>
                            {" "}
                            <Badge tone="warn">heartbeat stalled</Badge>
                          </>
                        )}
                      </>
                    }
                    sub={`${tracked.kind} · ${tracked.task_name}`}
                  />
                  <Stat
                    label="Heartbeat"
                    value={formatAge(trackedAge)}
                    sub={tracked.heartbeat_at ?? "no heartbeat yet"}
                  />
                  <Stat
                    label="Elapsed / deadline"
                    value={`${fmtNum(tracked.elapsed_seconds, 1)} s`}
                    sub={`deadline ${tracked.deadline_s ?? "—"} s · isolation ${String(tracked.isolation ?? "—")}`}
                  />
                  <Stat
                    label="Log counts"
                    value={
                      tracked.log_counts
                        ? `D${tracked.log_counts.DEBUG} I${tracked.log_counts.INFO} W${tracked.log_counts.WARNING} E${tracked.log_counts.ERROR} C${tracked.log_counts.CRITICAL}`
                        : "—"
                    }
                    sub="levels captured for this job"
                  />
                </div>

                {trackedStalled && (
                  <div className="warn-note" role="note" style={{ marginTop: 8 }}>
                    <strong>
                      Heartbeat stalled for {trackedAge ? trackedAge.toFixed(0) : "?"} s (&gt; 30 s).
                    </strong>{" "}
                    The job is still marked running by its control object, but no heartbeat has
                    been written for more than 30 seconds. Stop/cancel it or inspect its logs
                    before resuming.
                  </div>
                )}

                <div className="row" style={{ marginTop: 10, alignItems: "center", flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn"
                    disabled={!canPause || pauseMutation.isPending}
                    title="Cooperative pause: keeps the checkpoint for a later resume"
                    onClick={() => tracked && pauseMutation.mutate(tracked.job_id)}
                  >
                    {pauseMutation.isPending ? "Pausing…" : "Pause"}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={!canCancel || cancelMutation.isPending}
                    title="Cancel: abandons the run (final)"
                    onClick={() => tracked && cancelMutation.mutate(tracked.job_id)}
                  >
                    {cancelMutation.isPending ? "Cancelling…" : "Stop / Cancel"}
                  </button>
                  <button
                    type="button"
                    className="btn primary"
                    disabled={!canResume || resumeMutation.isPending}
                    title="Re-submits the identical saved request in a fresh process"
                    onClick={() => tracked && resumeMutation.mutate(tracked)}
                  >
                    {resumeMutation.isPending ? "Resuming…" : "Resume"}
                  </button>
                  <span className="hint" style={{ margin: 0 }}>
                    Pause is cooperative (between candidates); resume only applies to
                    experiment/baseline jobs in paused/failed/interrupted/timed-out states and
                    submits a new job with the same request.
                  </span>
                </div>
                {tracked.stop_requested && (
                  <div className="hint">
                    Stop requested: mode {String(tracked.stop_mode ?? "—")} by{" "}
                    {String(tracked.stop_requested_by ?? "—")} at{" "}
                    {String(tracked.stop_requested_at ?? "—")}
                  </div>
                )}
                {controlError && <ErrorNote error={controlError} />}
                {resumeMutation.data && (
                  <div className="ok-text" style={{ marginTop: 8 }}>
                    Resumed from <span className="mono-cell">{resumeMutation.variables?.job_id ?? trackedId}</span> as new job{" "}
                    <span className="mono-cell">{resumeMutation.data.job_id}</span> ·{" "}
                    {String(resumeMutation.data.note ?? "")}
                  </div>
                )}
                {tracked.error && (
                  <div className="error-note" role="alert" style={{ marginTop: 8 }}>
                    {tracked.error}
                  </div>
                )}
                {tracked.status === "completed" && tracked.result && (
                  <details className="inspector" style={{ marginTop: 8 }}>
                    <summary>Job result</summary>
                    <pre className="report-preview">{JSON.stringify(tracked.result, null, 2)}</pre>
                  </details>
                )}
                <TelemetryPanel job={tracked} />
              </>
            )}
          </>
        )}
      </Card>

      {!task && (jobsQ.data?.jobs.length ?? 0) === 0 && (
        <EmptyState
          title="No jobs yet"
          hint="Pick a task and launch an experiment or compilation; its job appears here with a live stream."
        />
      )}
    </div>
  );
}

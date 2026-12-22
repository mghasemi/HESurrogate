/**
 * P7.2 — Logs: structured job logs across the control plane.
 *
 * `GET /api/logs` returns entries plus two count maps: `counts` for the returned severity
 * selection and `counts_all` for every severity under the job/task/project/text filters
 * (the severity chips read `counts_all` so clicking one chip does not hide the others).
 * Live tail is a 2 s poll of the same query; no log line is mutated or dropped.
 */

import { useMemo, useState } from "react";
import { useQuery } from "@tanstack/react-query";

import { listJobs, listProjects, queryLogs } from "../api";
import type { GlobalLogQuery, LogEntry, LogLevel } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  KeyValues,
  Loading,
  Stat,
  Table,
} from "../components/ui";

const LEVELS: LogLevel[] = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"];
const WARNING_PLUS = "WARNING,ERROR,CRITICAL";
const LEVEL_TONE: Record<LogLevel, "muted" | "info" | "warn" | "err"> = {
  DEBUG: "muted",
  INFO: "info",
  WARNING: "warn",
  ERROR: "err",
  CRITICAL: "err",
};

function entryKey(entry: LogEntry): string {
  return `${entry.job_id}-${entry.seq}`;
}

function severityLabel(entry: LogEntry): string {
  return entry.level;
}

function detailFields(entry: LogEntry): Record<string, unknown> {
  const skip = new Set([
    "seq",
    "ts",
    "level",
    "logger",
    "message",
    "job_id",
    "task_name",
    "kind",
    "detail",
  ]);
  const rest: Record<string, unknown> = {};
  Object.entries(entry).forEach(([key, value]) => {
    if (!skip.has(key) && value !== undefined && value !== null) rest[key] = value;
  });
  return rest;
}

export default function Logs() {
  const [jobId, setJobId] = useState("");
  const [taskName, setTaskName] = useState("");
  const [projectId, setProjectId] = useState("");
  const [text, setText] = useState("");
  const [severity, setSeverity] = useState(""); // "" | "WARNING+" | one level
  const [liveTail, setLiveTail] = useState(false);
  const [limit, setLimit] = useState(200);
  const [selectedKey, setSelectedKey] = useState<string | null>(null);

  const jobsQ = useQuery({
    queryKey: ["jobs", "all"],
    queryFn: () => listJobs(undefined, { silent: true }),
    retry: false,
    refetchInterval: 5000,
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });
  const projectsQ = useQuery({
    queryKey: ["projects"],
    queryFn: () => listProjects(),
    retry: false,
  });

  const jobs = jobsQ.data?.jobs ?? [];
  const projects = projectsQ.data?.projects ?? [];
  const tasks = useMemo(
    () =>
      Array.from(
        new Set((jobsQ.data?.jobs ?? []).map((job) => job.task_name).filter(Boolean)),
      ).sort(),
    [jobsQ.data],
  );

  const query: GlobalLogQuery = useMemo(() => {
    const filters: GlobalLogQuery = { limit };
    if (jobId) filters.job_id = jobId;
    if (taskName) filters.task_name = taskName;
    if (projectId) filters.project_id = projectId;
    if (text.trim()) filters.query = text.trim();
    if (severity === "WARNING+") filters.levels = WARNING_PLUS;
    else if (severity) filters.levels = severity;
    return filters;
  }, [jobId, taskName, projectId, text, severity, limit]);

  const logsQ = useQuery({
    queryKey: ["global-logs", query],
    queryFn: () => queryLogs(query, { silent: true }),
    retry: false,
    refetchInterval: liveTail ? 2000 : false,
    refetchIntervalInBackground: true,
    refetchOnWindowFocus: false,
  });

  const entries = logsQ.data?.entries ?? [];
  const countsAll = logsQ.data?.counts_all ?? logsQ.data?.counts ?? {
    DEBUG: 0,
    INFO: 0,
    WARNING: 0,
    ERROR: 0,
    CRITICAL: 0,
  };
  const counts = logsQ.data?.counts ?? countsAll;
  const selectedEntry = entries.find((entry) => entryKey(entry) === selectedKey) ?? null;
  const total = logsQ.data?.total ?? entries.length;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Logs</h1>
          {liveTail && <Badge tone="ok">live tail · 2 s</Badge>}
        </div>
        <p className="page-desc">
          Structured log lines captured from every job on tasks you can view. Entries carry
          sizes, digests, trial/phase metadata and tracebacks only — never feature rows or
          ciphertext bodies.
        </p>
      </div>

      <Card
        title="Filters & severity"
        sub="Severity chips show live counts under the current job/task/project/text filters; the shortcuts select all levels or WARNING and above."
      >
        <div className="row" style={{ flexWrap: "wrap", alignItems: "flex-end" }}>
          <div className="field" style={{ flex: "0 1 150px" }}>
            <label htmlFor="lg-level">severity</label>
            <select
              id="lg-level"
              value={severity}
              onChange={(event) => setSeverity(event.target.value)}
            >
              <option value="">All levels</option>
              <option value="WARNING+">Warnings &amp; above</option>
              {LEVELS.map((level) => (
                <option key={level} value={level}>
                  {level}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 230px" }}>
            <label htmlFor="lg-job">job</label>
            <select id="lg-job" value={jobId} onChange={(event) => setJobId(event.target.value)}>
              <option value="">All jobs</option>
              {jobs.map((job) => (
                <option key={job.job_id} value={job.job_id}>
                  {`${job.kind} · ${job.task_name} · ${job.job_id.slice(0, 10)}`}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 170px" }}>
            <label htmlFor="lg-task">task</label>
            <select
              id="lg-task"
              value={taskName}
              onChange={(event) => setTaskName(event.target.value)}
            >
              <option value="">All tasks</option>
              {tasks.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "0 1 240px" }}>
            <label htmlFor="lg-project">research project</label>
            <select
              id="lg-project"
              value={projectId}
              onChange={(event) => setProjectId(event.target.value)}
            >
              <option value="">All projects</option>
              {projects.map((project) => (
                <option key={project.project_id} value={project.project_id}>
                  {project.title} ({project.evidence_count ?? 0} evidence)
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="lg-text">text</label>
            <input
              id="lg-text"
              value={text}
              onChange={(event) => setText(event.target.value)}
              placeholder="message, logger or task name"
            />
          </div>
          <div className="field" style={{ flex: "0 0 100px" }}>
            <label htmlFor="lg-limit">limit</label>
            <input
              id="lg-limit"
              type="number"
              min={10}
              max={2000}
              value={limit}
              onChange={(event) => setLimit(Number(event.target.value))}
            />
          </div>
        </div>

        <div className="row" style={{ alignItems: "center", flexWrap: "wrap", marginTop: 4 }}>
          <button
            type="button"
            className={`btn small${severity === "" ? " primary" : ""}`}
            onClick={() => setSeverity("")}
          >
            All levels ({Object.values(countsAll).reduce((sum, value) => sum + value, 0)})
          </button>
          <button
            type="button"
            className={`btn small${severity === "WARNING+" ? " primary" : ""}`}
            onClick={() => setSeverity("WARNING+")}
          >
            Warnings &amp; above (
            {(countsAll.WARNING ?? 0) + (countsAll.ERROR ?? 0) + (countsAll.CRITICAL ?? 0)})
          </button>
          {LEVELS.map((level) => (
            <button
              key={level}
              type="button"
              className={`btn small${severity === level ? " primary" : ""}`}
              onClick={() => setSeverity(level)}
            >
              {level} ({countsAll[level] ?? 0})
            </button>
          ))}
          <label className="radio-row" style={{ margin: 0 }}>
            <input
              type="checkbox"
              checked={liveTail}
              onChange={(event) => setLiveTail(event.target.checked)}
            />
            live tail (2 s)
          </label>
          <button
            type="button"
            className="btn small"
            onClick={() => void logsQ.refetch()}
          >
            Refresh now
          </button>
        </div>
        {projectId && (
          <div className="hint">
            Choosing a project narrows the scan to jobs referenced by that project&rsquo;s
            append-only evidence (<span className="mono-cell">refs.job_id</span>). A project
            with no job references shows no log lines.
          </div>
        )}
        {logsQ.isFetching && (
          <div className="hint">
            {liveTail ? "Fetching latest entries…" : "Refreshing…"}
          </div>
        )}
      </Card>

      <Card
        title="Log stream"
        sub={`Showing ${entries.length} of ${total} matching entr${total === 1 ? "y" : "ies"}; newest first.`}
      >
        <div className="grid cols-4" style={{ marginBottom: 10 }}>
          <Stat label="Total matching" value={String(total)} sub="before limit" />
          <Stat
            label="Warnings & above"
            value={String((counts.WARNING ?? 0) + (counts.ERROR ?? 0) + (counts.CRITICAL ?? 0))}
            sub="in the returned selection"
          />
          <Stat label="Errors / critical" value={`${counts.ERROR ?? 0} / ${counts.CRITICAL ?? 0}`} sub="current selection" />
          <Stat
            label="Filters"
            value={[taskName, jobId ? jobId.slice(0, 8) : "", projectId ? "project" : "", text.trim() ? "text" : ""].filter(Boolean).join(" · ") || "none"}
            sub={severity ? `severity ${severity}` : "all severities"}
          />
        </div>
        {logsQ.isLoading && <Loading label="Loading logs…" />}
        {logsQ.isError && <ErrorNote error={logsQ.error} />}
        <Table<LogEntry>
          columns={["Time", "Level", "Job", "Task", "Kind", "Logger", "Message", "Details"]}
          rows={entries}
          keyOf={(entry) => entryKey(entry)}
          empty="No log entries match the current filters."
          render={(entry) => [
            <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
              {entry.ts}
            </td>,
            <td key="l">
              <Badge tone={LEVEL_TONE[entry.level] ?? "muted"}>{severityLabel(entry)}</Badge>
            </td>,
            <td key="j" className="mono-cell" style={{ fontSize: 11 }}>
              <span title={entry.job_id}>{entry.job_id.slice(0, 10)}</span>
            </td>,
            <td key="k" className="mono-cell">
              {entry.task_name ?? "—"}
            </td>,
            <td key="kd" className="mono-cell">
              {entry.kind ?? "—"}
            </td>,
            <td key="lg" className="mono-cell" style={{ fontSize: 11 }}>
              {entry.logger}
            </td>,
            <td key="m">{entry.message}</td>,
            <td key="d">
              <button
                type="button"
                className="btn small"
                onClick={() =>
                  setSelectedKey((current) => (current === entryKey(entry) ? null : entryKey(entry)))
                }
              >
                {selectedKey === entryKey(entry) ? "Close" : "Inspect"}
              </button>
            </td>,
          ]}
        />
      </Card>

      <Card
        title="Entry detail"
        sub="Expandable drawer for the selected line: trial metadata, parameters, detail body or traceback."
      >
        {!selectedEntry ? (
          <div className="muted">
            Select <strong>Inspect</strong> on a row to open its full structured record.
          </div>
        ) : (
          <>
            <div className="row" style={{ alignItems: "center", marginBottom: 8 }}>
              <Badge tone={LEVEL_TONE[selectedEntry.level] ?? "muted"}>
                {selectedEntry.level}
              </Badge>
              <span className="mono-cell">{selectedEntry.ts}</span>
              <span className="mono-cell">
                job {selectedEntry.job_id} · seq {selectedEntry.seq}
              </span>
              <button
                type="button"
                className="btn small"
                onClick={() => setSelectedKey(null)}
              >
                Close drawer
              </button>
            </div>
            <KeyValues
              rows={[
                ["Logger", selectedEntry.logger],
                ["Task", selectedEntry.task_name ?? "—"],
                ["Kind", selectedEntry.kind ?? "—"],
                ["Message", selectedEntry.message],
              ]}
            />
            {Object.keys(detailFields(selectedEntry)).length > 0 && (
              <>
                <h3 style={{ fontSize: 14, marginTop: 10 }}>Metadata</h3>
                <pre className="report-preview">
                  {JSON.stringify(detailFields(selectedEntry), null, 2)}
                </pre>
              </>
            )}
            {typeof selectedEntry.detail === "string" && selectedEntry.detail ? (
              <>
                <h3 style={{ fontSize: 14, marginTop: 10 }}>Detail / traceback</h3>
                <pre className="report-preview">{selectedEntry.detail}</pre>
              </>
            ) : null}
          </>
        )}
      </Card>

      {entries.length === 0 && !logsQ.isLoading && !logsQ.isError && (
        <EmptyState
          title="No log lines"
          hint="Run a job or clear the filters; structured logs are captured per job and survive API restarts."
        />
      )}
    </div>
  );
}

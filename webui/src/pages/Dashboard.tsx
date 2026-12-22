/**
 * P1.1 — Dashboard.
 *
 * Cross-task KPIs (API status + Concrete ML version, job counts, compiled
 * bundle count, active serving pins), the "Getting started" checklist for the
 * selected task, and recent compilation events. Every number is read from the
 * control-plane API; nothing is synthesised locally.
 */

import { useQuery, useQueries } from "@tanstack/react-query";
import { Link } from "react-router-dom";

import {
  describeTask,
  listEvaluationKeys,
  listJobs,
  listTasks,
  registryModels,
  registryTask,
} from "../api";
import type { JobRecord, RegistryTaskResponse } from "../api";
import { Badge, Card, ErrorNote, Stat, StatusBadge, Table, fmtNum } from "../components/ui";
import { useHealth, useReady } from "../layout/hooks";
import { useTask } from "../layout/tasks";
import { useAuth } from "../layout/auth";

/** Job kinds that represent a model search or compilation (filters the event list). */
const EVENT_KINDS = new Set(["fhe_compile", "fhe_experiment", "fhe_baseline"]);

function jobVerdict(job: JobRecord): { label: string; tone: "ok" | "err" | "warn" | "muted" } {
  if (job.status === "completed") {
    const passed = (job.result as Record<string, unknown> | null)?.passed;
    if (passed === false) return { label: "gate failed", tone: "err" };
    if (passed === true) return { label: "passed", tone: "ok" };
    return { label: "completed", tone: "ok" };
  }
  if (job.status === "failed") return { label: "failed", tone: "err" };
  if (job.status === "cancelled" || job.status === "timed_out") return { label: job.status, tone: "warn" };
  return { label: job.status, tone: "muted" };
}

function GettingStarted({ task }: { task: string }) {
  const describe = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: !!task,
    retry: false,
    refetchOnWindowFocus: false,
  });
  const registry = useQuery({
    queryKey: ["registry-task", task],
    queryFn: () => registryTask(task, { silent: true }),
    enabled: !!task,
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: false,
  });
  const jobs = useQuery({
    queryKey: ["jobs", task],
    queryFn: () => listJobs(task),
    enabled: !!task,
    retry: false,
    refetchInterval: 10_000,
    refetchOnWindowFocus: false,
  });
  const keys = useQuery({
    queryKey: ["keys", "dashboard"],
    queryFn: () => listEvaluationKeys(),
    retry: false,
    refetchInterval: 30_000,
    refetchOnWindowFocus: false,
  });

  if (!task) {
    return (
      <p className="muted">
        Pick a task in the top bar to see its progress through the FHE workflow.
      </p>
    );
  }

  const partitions = describe.data?.partitions ?? [];
  const versions = Object.keys(registry.data?.versions ?? {});
  const production = registry.data?.aliases?.production;
  const searchDone = (jobs.data?.jobs ?? []).some(
    (job) =>
      (job.kind === "fhe_experiment" || job.kind === "fhe_baseline") &&
      job.status === "completed",
  );
  const keyDone = (keys.data?.keys ?? []).some((key) => key.task_name === task);

  const steps: Array<{ label: string; done: boolean; to: string; detail: string }> = [
    {
      label: "Upload Data",
      done: partitions.length > 0,
      to: "/datasets",
      detail: partitions.length ? `${partitions.length} partition(s)` : "no partitions yet",
    },
    {
      label: "Run FHE Search",
      done: searchDone,
      to: "/experiments",
      detail: searchDone ? "a search completed" : "no completed search",
    },
    {
      label: "Calibrate & Compile",
      done: versions.length > 0,
      to: "/bundles",
      detail: versions.length ? `${versions.length} bundle version(s)` : "no bundle registered",
    },
    {
      label: "Promote",
      done: Boolean(production),
      to: "/registry",
      detail: production ? `production = ${production}` : "no production alias",
    },
    {
      label: "Upload Evaluation Key",
      done: keyDone,
      to: "/keys",
      detail: keyDone ? "public key bound to this task" : "no key uploaded",
    },
  ];

  return (
    <ol className="step-list" style={{ listStyle: "none", paddingLeft: 0 }}>
      {steps.map((step, index) => (
        <li key={step.label} style={{ display: "flex", alignItems: "center", gap: 8 }}>
          <Badge tone={step.done ? "ok" : "muted"}>{step.done ? "done" : index + 1}</Badge>
          <Link to={step.to}>{step.label}</Link>
          <span className="muted">— {step.detail}</span>
        </li>
      ))}
    </ol>
  );
}

export default function Dashboard() {
  const { task } = useTask();
  const { status } = useAuth();
  const online = useHealth();
  const ready = useReady();
  const tasksQ = useQuery({
    queryKey: ["tasks"],
    queryFn: () => listTasks({ silent: true }),
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: false,
  });
  const jobsQ = useQuery({
    queryKey: ["jobs"],
    queryFn: () => listJobs(),
    retry: false,
    refetchInterval: 10_000,
    refetchOnWindowFocus: false,
  });
  const modelsQ = useQuery({
    queryKey: ["registry-models"],
    queryFn: () => registryModels({ silent: true }),
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: false,
  });
  const tasks = tasksQ.data?.tasks ?? [];
  const pinQueries = useQueries({
    queries: tasks.map((name) => ({
      queryKey: ["registry-task", name],
      queryFn: () => registryTask(name, { silent: true }),
      retry: false,
      refetchInterval: 15_000,
      refetchOnWindowFocus: false,
    })),
  });

  const jobs = jobsQ.data?.jobs ?? [];
  const counts = {
    total: jobs.length,
    running: jobs.filter((job) => job.status === "running" || job.status === "queued").length,
    completed: jobs.filter((job) => job.status === "completed").length,
    failed: jobs.filter((job) => job.status === "failed").length,
  };
  const models = modelsQ.data?.models ?? [];
  const compiled = models.filter((model) => !model.error);
  const pins: Array<{ task: string; version: string }> = [];
  pinQueries.forEach((query, index) => {
    const data = query.data as RegistryTaskResponse | undefined;
    const version = data?.aliases?.production;
    if (version) pins.push({ task: tasks[index], version });
  });
  const events = jobs
    .filter((job) => EVENT_KINDS.has(job.kind))
    .sort((a, b) => b.created_at.localeCompare(a.created_at))
    .slice(0, 12);
  const concreteMl = ready?.environment?.packages?.["concrete-ml"] ?? null;

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Dashboard</h1>
        </div>
        <p className="page-desc">
          Cross-task overview of the HESurrogate control plane. Jobs run plaintext search and
          simulated FHE evaluation; compiled bundle counts come from the registry.
        </p>
      </div>

      <div className="grid cols-4">
        <Stat
          label="API"
          value={online === null ? "checking…" : online ? "online" : "offline"}
          tone={online === false ? "err" : online ? "ok" : undefined}
          sub={online ? `HESurrogate ${ready?.version ?? ""}`.trim() : "no response from /api/health"}
        />
        <Stat
          label="Concrete ML"
          value={concreteMl ?? "—"}
          sub={ready ? `${ready.environment.target?.arch ?? ""} · ${String(ready.environment.target?.device ?? "").toUpperCase()}` : "ready probe unavailable"}
        />
        <Stat
          label="Jobs (all tasks)"
          value={fmtNum(counts.total)}
          sub={`${counts.running} active · ${counts.completed} completed · ${counts.failed} failed`}
        />
        <Stat
          label="Compiled bundles"
          value={fmtNum(compiled.length)}
          tone={compiled.length ? "ok" : undefined}
          sub={`${models.length - compiled.length} unloadable · ${pins.length} serving pin(s)`}
        />
      </div>

      {jobsQ.isError && <ErrorNote error={jobsQ.error} />}

      <div className="grid cols-2">
        <Card
          title="Getting started"
          sub={task ? `Workflow checklist for task “${task}”` : "Select a task in the top bar"}
        >
          <GettingStarted task={task} />
        </Card>

        <Card
          title="Active FHE serving pins"
          sub="Registry production aliases across tasks (the record a serving host serves by default)"
        >
          {!tasks.length && <div className="muted">No tasks registered yet.</div>}
          {tasks.length > 0 && !pins.length && (
            <div className="muted">No task has a production alias yet.</div>
          )}
          {pins.length > 0 && (
            <Table
              columns={["Task", "Version", ""]}
              rows={pins}
              keyOf={(pin) => pin.task}
              render={(pin) => [
                <td key="t">{pin.task}</td>,
                <td key="v" className="mono-cell">
                  {pin.version}
                </td>,
                <td key="l">
                  <Link to="/registry">Registry</Link>
                </td>,
              ]}
            />
          )}
        </Card>
      </div>

      <Card
        title="Recent compilation & gate events"
        sub="Search and compilation jobs across tasks. Gate evaluations run synchronously on the Quality Gates page and are not persisted as job events."
      >
        {jobsQ.isLoading && <div className="muted">Loading jobs…</div>}
        {events.length > 0 && (
          <Table<JobRecord>
            columns={["Task", "Event", "Status", "Verdict", "When", "Job"]}
            rows={events}
            keyOf={(job) => job.job_id}
            render={(job) => {
              const verdict = jobVerdict(job);
              return [
                <td key="task">{job.task_name}</td>,
                <td key="kind">
                  <Badge tone="info">{job.kind}</Badge>
                </td>,
                <td key="status">
                  <StatusBadge status={job.status} />
                </td>,
                <td key="verdict">
                  <Badge tone={verdict.tone}>{verdict.label}</Badge>
                </td>,
                <td key="when" className="mono-cell">
                  {job.created_at}
                </td>,
                <td key="job">
                  <Link to={`/jobs?job=${encodeURIComponent(job.job_id)}`}>Details</Link>
                </td>,
              ];
            }}
          />
        )}
        {!jobsQ.isLoading && events.length === 0 && (
          <div className="muted">No search or compilation jobs recorded yet.</div>
        )}
      </Card>

      <Card title="Workspace" sub="Pipeline stages and the resources each page manages">
        <div className="grid cols-4">
          {[
            { to: "/datasets", title: "1. Datasets", desc: "Upload CSV partitions, inspect types, target, PII scan" },
            { to: "/preprocessing", title: "Data Preprocessing", desc: "EDA, drift, reports and immutable transforms" },
            { to: "/features", title: "Feature Analysis", desc: "Sobol / Morris sensitivity and correlation pruning" },
            { to: "/design", title: "Experiment Design", desc: "Latin hypercube and GP-LCB next-point design" },
            { to: "/experiments", title: "2. Experiments", desc: "FHE-aware estimator search with budgets" },
            { to: "/bundles", title: "Model Bundles", desc: "Calibrate, compile and inspect split bundles" },
            { to: "/quality-gates", title: "3. Quality Gates", desc: "Predictive and FHE release gates" },
            { to: "/registry", title: "Registry & Deployment", desc: "Promotion, aliases, architecture guard" },
          ].map((entry) => (
            <Link key={entry.to} to={entry.to} className="card" style={{ color: "inherit" }}>
              <h3 style={{ margin: "0 0 4px", fontSize: 14 }}>{entry.title}</h3>
              <div className="muted" style={{ fontSize: 12 }}>
                {entry.desc}
              </div>
            </Link>
          ))}
        </div>
      </Card>

      {status?.auth_enforced && (
        <div className="muted" style={{ fontSize: 12 }}>
          Authentication is enforced on this server.
        </div>
      )}
    </div>
  );
}

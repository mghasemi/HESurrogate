/**
 * Shared UI primitives: badges, stat tiles, cards, tables, tabs, loading and
 * empty/error states. Page-specific components live next to their page.
 */

import type { ReactNode } from "react";
import { AlertTriangle, Inbox, Loader2 } from "lucide-react";

import type { JobStatus } from "../api";

export function Badge({
  tone = "muted",
  children,
  title,
}: {
  tone?: "ok" | "warn" | "err" | "info" | "muted";
  children: ReactNode;
  title?: string;
}) {
  return (
    <span className={`badge${tone === "muted" ? "" : ` ${tone}`}`} title={title}>
      {children}
    </span>
  );
}

export function Loading({ label = "Loading…" }: { label?: string }) {
  return (
    <div className="loading">
      <Loader2 size={16} className="spin" />
      {label}
    </div>
  );
}

export function ErrorNote({ error }: { error: unknown }) {
  const message = error instanceof Error ? error.message : String(error);
  return (
    <div className="error-note" role="alert">
      <AlertTriangle size={15} />
      <span>{message}</span>
    </div>
  );
}

export function EmptyState({ title, hint }: { title: string; hint?: string }) {
  return (
    <div className="empty">
      <Inbox size={26} />
      <div>
        <strong>{title}</strong>
        {hint && <div className="muted">{hint}</div>}
      </div>
    </div>
  );
}

export function Card({
  title,
  sub,
  actions,
  children,
  className = "",
}: {
  title?: string;
  sub?: string;
  actions?: ReactNode;
  children: ReactNode;
  className?: string;
}) {
  return (
    <section className={`card ${className}`.trim()}>
      {(title || actions) && (
        <header className="card-head">
          <div>
            {title && <h3>{title}</h3>}
            {sub && <div className="card-sub muted">{sub}</div>}
          </div>
          {actions && <div className="card-actions">{actions}</div>}
        </header>
      )}
      {children}
    </section>
  );
}

export function Stat({
  label,
  value,
  sub,
  tone,
}: {
  label: string;
  value: ReactNode;
  sub?: ReactNode;
  tone?: "ok" | "warn" | "err";
}) {
  return (
    <div className="stat-tile">
      <div className="stat-label muted">{label}</div>
      <div className={`stat-value${tone ? ` ${tone}` : ""}`}>{value}</div>
      {sub && <div className="stat-sub muted">{sub}</div>}
    </div>
  );
}

/** Render a number with a readable precision; `null`/`undefined` becomes an em dash. */
export function fmtNum(value: unknown, digits = 4): string {
  if (value === null || value === undefined || value === "") return "—";
  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "—";
    if (value !== 0 && Math.abs(value) < 1e-3) return value.toExponential(2);
    if (Number.isInteger(value)) return String(value);
    return value.toFixed(digits);
  }
  if (typeof value === "boolean") return value ? "yes" : "no";
  return String(value);
}

/** Scientific notation for near-zero quantities (residuals, tolerances, p-values). */
export function fmtSci(value: unknown, digits = 2): string {
  if (typeof value !== "number" || !Number.isFinite(value)) return "—";
  if (value === 0) return "0";
  if (Math.abs(value) >= 1e-2 && Math.abs(value) < 1e3) return value.toFixed(digits);
  return value.toExponential(digits);
}

const STATUS_TONE: Record<JobStatus, "ok" | "warn" | "err" | "info" | "muted"> = {
  queued: "info",
  running: "info",
  paused: "warn",
  cancelled: "muted",
  interrupted: "warn",
  timed_out: "err",
  completed: "ok",
  failed: "err",
};

export function StatusBadge({ status }: { status: JobStatus | string }) {
  const tone = STATUS_TONE[status as JobStatus] ?? "muted";
  return <Badge tone={tone}>{status}</Badge>;
}

export function Table<T>({
  columns,
  rows,
  keyOf,
  render,
  empty,
}: {
  columns: string[];
  rows: T[];
  keyOf: (row: T, index: number) => string;
  render: (row: T, index: number) => ReactNode[];
  empty?: ReactNode;
}) {
  if (!rows.length) {
    return <div className="muted table-empty">{empty ?? "No rows."}</div>;
  }
  return (
    <div className="table-wrap">
      <table className="data-table">
        <thead>
          <tr>
            {columns.map((column) => (
              <th key={column}>{column}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => (
            <tr key={keyOf(row, index)}>{render(row, index)}</tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

export function Tabs({
  tabs,
  active,
  onChange,
}: {
  tabs: Array<{ id: string; label: string }>;
  active: string;
  onChange: (id: string) => void;
}) {
  return (
    <div className="tabs" role="tablist">
      {tabs.map((tab) => (
        <button
          key={tab.id}
          type="button"
          role="tab"
          aria-selected={tab.id === active}
          className={`tab${tab.id === active ? " active" : ""}`}
          onClick={() => onChange(tab.id)}
        >
          {tab.label}
        </button>
      ))}
    </div>
  );
}

/** Small key/value list for metadata blocks. */
export function KeyValues({ rows }: { rows: Array<[string, ReactNode]> }) {
  return (
    <dl className="kv">
      {rows.map(([key, value]) => (
        <div key={key} className="kv-row">
          <dt className="muted">{key}</dt>
          <dd>{value}</dd>
        </div>
      ))}
    </dl>
  );
}

/** Trigger a browser download for a Blob with the given filename. */
export function downloadBlob(filename: string, blob: Blob) {
  const url = URL.createObjectURL(blob);
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = filename;
  document.body.appendChild(anchor);
  anchor.click();
  anchor.remove();
  URL.revokeObjectURL(url);
}

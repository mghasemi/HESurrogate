/**
 * Small shared UI primitives (badges, loading, error note, empty state).
 * Page-specific components arrive with their pages.
 */

import type { ReactNode } from "react";
import { AlertTriangle, Inbox, Loader2 } from "lucide-react";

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

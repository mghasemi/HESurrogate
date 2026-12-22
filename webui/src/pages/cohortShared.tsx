/**
 * Shared UI components for the cohort-EDA pages (Compare, Linkage, Cohort
 * Report). Pure helpers live in `cohortHelpers.ts`.
 */

import type { ReactNode } from "react";

import type { PartitionInfo } from "../api";
import { Badge, fmtNum } from "../components/ui";

export function PlaintextBanner({ children }: { children?: ReactNode }) {
  return (
    <div className="warn-note" style={{ marginBottom: 14 }}>
      <strong>Plaintext, client-side EDA.</strong> Nothing is compiled, encrypted or sent
      across the FHE boundary and no FHE claim is implied.
      {children ? <> {children}</> : null}
    </div>
  );
}

export function PartitionMultiSelect({
  partitions,
  selected,
  onChange,
  label,
}: {
  partitions: PartitionInfo[];
  selected: string[];
  onChange: (next: string[]) => void;
  label: string;
}) {
  const toggle = (name: string, checked: boolean) => {
    const wanted = new Set(selected);
    if (checked) wanted.add(name);
    else wanted.delete(name);
    onChange(partitions.map((partition) => partition.name).filter((entry) => wanted.has(entry)));
  };
  return (
    <div className="field">
      <label>{label}</label>
      <div className="check-list" role="group" aria-label={label}>
        {partitions.map((partition) => (
          <label key={partition.name}>
            <input
              type="checkbox"
              checked={selected.includes(partition.name)}
              onChange={(event) => toggle(partition.name, event.target.checked)}
              aria-label={`${partition.name} (${partition.rows} rows)`}
            />
            <span>{partition.name}</span>
            <span className="muted">({fmtNum(partition.rows)} rows)</span>
          </label>
        ))}
      </div>
    </div>
  );
}

export function FlagBadges({ flags }: { flags?: string[] | null }) {
  if (!flags || flags.length === 0) return <span className="muted">—</span>;
  return (
    <span style={{ display: "inline-flex", flexWrap: "wrap", gap: 4 }}>
      {flags.map((flag) => (
        <Badge
          key={flag}
          tone={flag.includes("major") || flag.includes("medium") ? "err" : "warn"}
        >
          {flag}
        </Badge>
      ))}
    </span>
  );
}

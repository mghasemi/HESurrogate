/**
 * Pure helpers for the cohort-EDA pages: partition loading/defaults, number
 * formatting, flags, key parsing, downloads and the keyed cell helper used by
 * the shared `Table` render callbacks.
 */

import { Fragment, createElement, useMemo } from "react";
import type { ReactNode } from "react";
import { useQuery } from "@tanstack/react-query";

import { describeTask } from "../api";
import type { PartitionInfo } from "../api";
import { downloadBlob, fmtNum } from "../components/ui";
import { useTask } from "../layout/tasks";

export function cells(...nodes: ReactNode[]): ReactNode[] {
  return nodes.map((node, index) => createElement(Fragment, { key: index }, node));
}

export function useCohortPartitions() {
  const { task } = useTask();
  const query = useQuery({
    queryKey: ["task-description", task],
    queryFn: () => describeTask(task),
    enabled: Boolean(task),
    retry: false,
  });
  const partitions = useMemo(() => query.data?.partitions ?? [], [query.data?.partitions]);
  const target = query.data?.config?.target ?? "";
  return { task, query, partitions, target };
}

/** Default selection: train + the next partition, or the first two available. */
export function defaultCohortSelection(partitions: PartitionInfo[]): string[] {
  if (partitions.length === 0) return [];
  const names = partitions.map((partition) => partition.name);
  if (names.includes("train")) {
    const preferred = ["validation", "val", "calibration", "test"].find(
      (name) => name !== "train" && names.includes(name),
    );
    const other = preferred ?? names.find((name) => name !== "train");
    return other ? ["train", other] : ["train"];
  }
  return names.slice(0, 2);
}

export function hasMajorFlag(flags?: string[] | null): boolean {
  return Boolean(flags?.some((flag) => flag.includes("major") || flag.includes("medium")));
}

export function fmtShare(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  return `${(value * 100).toFixed(1)}%`;
}

export function fmtP(value: number | null | undefined): string {
  if (value === null || value === undefined || !Number.isFinite(value)) return "—";
  if (value !== 0 && (Math.abs(value) < 0.001 || Math.abs(value) >= 1e5)) {
    return value.toExponential(3);
  }
  return fmtNum(value);
}

export function shortHash(value: string | null | undefined): string {
  return value ? value.slice(0, 12) : "—";
}

export function downloadText(filename: string, text: string, mime = "text/markdown") {
  downloadBlob(filename, new Blob([text], { type: mime }));
}

export function parseKeyValue(value: string): string | string[] {
  const parts = value
    .split(",")
    .map((part) => part.trim())
    .filter(Boolean);
  if (parts.length === 0) return "";
  return parts.length === 1 ? parts[0] : parts;
}

export function asRecord(value: unknown): Record<string, unknown> {
  return value && typeof value === "object" ? (value as Record<string, unknown>) : {};
}

export function scalarText(value: unknown): string {
  if (value === null || value === undefined) return "—";
  if (typeof value === "number") return fmtP(value);
  if (typeof value === "boolean") return value ? "yes" : "no";
  return String(value);
}

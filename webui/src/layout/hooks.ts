/**
 * Polling hooks for the top bar. Every polling query passes `silent` so a
 * transient outage shows in the online indicator instead of a toast every few
 * seconds.
 */

import { useQuery } from "@tanstack/react-query";

import { health, listActiveJobs, listTasks, ready, registryTask } from "../api";
import type { ReadyResponse, RegistryTaskResponse } from "../api";

/** Poll `/api/health` every 10 s. `null` while unknown, then true/false. */
export function useHealth(): boolean | null {
  const query = useQuery({
    queryKey: ["health"],
    queryFn: () => health({ silent: true }),
    retry: false,
    refetchInterval: 10_000,
    refetchOnWindowFocus: false,
  });
  if (query.isError) return false;
  return query.data ? true : null;
}

/** `/api/ready` (versions, target hardware, linker) refreshed every 60 s. */
export function useReady(): ReadyResponse | null {
  const query = useQuery({
    queryKey: ["ready"],
    queryFn: () => ready({ silent: true }),
    retry: false,
    refetchInterval: 60_000,
    refetchOnWindowFocus: false,
  });
  return query.data ?? null;
}

/** Live job count from `/api/jobs/active`, polled every 4 s. */
export function useActiveJobs(enabled: boolean): number | null {
  const query = useQuery({
    queryKey: ["jobs-active"],
    queryFn: () => listActiveJobs(undefined, { silent: true }),
    enabled,
    retry: false,
    refetchInterval: 4_000,
    refetchOnWindowFocus: false,
  });
  return query.data?.count ?? null;
}

/** Known tasks from `/api/tasks`, refreshed every 15 s. */
export function useTaskList(enabled: boolean) {
  return useQuery({
    queryKey: ["tasks"],
    queryFn: () => listTasks({ silent: true }),
    enabled,
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: false,
  });
}

/**
 * The model currently pinned for FHE serving on this task.
 *
 * The control plane has no dedicated pin endpoint yet: "pinned" is the
 * registry's `production` lifecycle alias (the record a serving host serves by
 * default). P6.2's Serving Pin card will write through the registry.
 */
export function useServingPin(task: string): { task: string; version: string } | null {
  const query = useQuery({
    queryKey: ["registry-task", task],
    queryFn: () => registryTask(task, { silent: true }),
    enabled: !!task,
    retry: false,
    refetchInterval: 15_000,
    refetchOnWindowFocus: false,
  });
  return productionPin(task, query.data);
}

export function productionPin(
  task: string,
  data: RegistryTaskResponse | undefined,
): { task: string; version: string } | null {
  const version = data?.aliases?.production;
  return task && version ? { task, version } : null;
}

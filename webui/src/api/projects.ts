/** Research-project endpoints (`/api/projects`): questions, hypotheses, evidence trail. */

import { get, patch, post } from "./client";
import type {
  EvidenceAppend,
  EvidenceEntry,
  Project,
  ProjectCreate,
  ProjectPatch,
} from "./types";

function seg(value: string): string {
  return encodeURIComponent(value);
}

export const createProject = (body: ProjectCreate) => post<Project>("/api/projects", body);

export const listProjects = (status?: string) =>
  get<{ projects: Project[] }>("/api/projects", { query: { status } });

export const getProject = (projectId: string) =>
  get<Project>(`/api/projects/${seg(projectId)}`);

export const updateProject = (projectId: string, body: ProjectPatch) =>
  patch<Project & { changed: string[] }>(`/api/projects/${seg(projectId)}`, body);

export const appendEvidence = (projectId: string, body: EvidenceAppend) =>
  post<{ project_id: string; evidence: EvidenceEntry; count: number }>(
    `/api/projects/${seg(projectId)}/evidence`,
    body,
  );

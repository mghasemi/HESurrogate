/**
 * Identity endpoints (`/api/auth`): browser sessions, per-user API keys and admin user
 * management. `/status` and `/login` are anonymous; everything else needs a principal.
 */

import { del, get, patch, post } from "./client";
import type { ApiKeyRecord, AuthStatus, Principal, PublicUser } from "./types";

export const authStatus = () => get<AuthStatus>("/api/auth/status");

export const login = (username: string, password: string) =>
  post<{ user: PublicUser; expires_in: number }>("/api/auth/login", { username, password }, { silent: true });

export const logout = () => post<{ ok: boolean }>("/api/auth/logout");

export const me = () => get<Principal>("/api/auth/me", { silent: true });

export const changePassword = (current_password: string, new_password: string) =>
  post<{ ok: boolean; sessions_revoked: boolean }>("/api/auth/password", {
    current_password,
    new_password,
  });

export const listApiKeys = () => get<{ keys: ApiKeyRecord[] }>("/api/auth/keys");

export const createApiKey = (name: string) =>
  post<{ key: string; record: ApiKeyRecord }>("/api/auth/keys", { name });

export const revokeApiKey = (keyId: number) =>
  del<{ revoked: ApiKeyRecord }>(`/api/auth/keys/${encodeURIComponent(String(keyId))}`);

export const listUsers = () => get<{ users: PublicUser[] }>("/api/auth/users");

export const createUser = (body: { username: string; password: string; is_admin?: boolean }) =>
  post<{ user: PublicUser }>("/api/auth/users", body);

export const updateUser = (
  userId: number,
  body: { is_active?: boolean; is_admin?: boolean; password?: string },
) => patch<{ user: PublicUser }>(`/api/auth/users/${encodeURIComponent(String(userId))}`, body);

export const logoutUser = (userId: number) =>
  post<{ sessions_revoked: number }>(`/api/auth/users/${encodeURIComponent(String(userId))}/logout`);

export const authAudit = (limit?: number) =>
  get<{ events: Array<Record<string, unknown>>; count: number }>("/api/auth/audit", {
    query: { limit },
  });

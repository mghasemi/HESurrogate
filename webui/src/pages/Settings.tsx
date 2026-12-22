/**
 * P7.3 — Settings / Audit: browser-local API settings, account security, sharing, admin
 * users and the append-only audit trail.
 */

import { useMemo, useState } from "react";
import { useMutation, useQuery, useQueryClient } from "@tanstack/react-query";

import {
  authAudit,
  authStatus,
  changePassword,
  createApiKey,
  createUser,
  getApiBase,
  getApiKey,
  getEffectiveApiBase,
  grantTaskShare,
  listApiKeys,
  listTasks,
  listUsers,
  logoutUser,
  me,
  revokeApiKey,
  revokeTaskShare,
  setApiBase,
  setApiKey,
  taskShares,
  updateUser,
} from "../api";
import type { ApiKeyRecord, PublicUser, TaskShare } from "../api";
import {
  Badge,
  Card,
  EmptyState,
  ErrorNote,
  Loading,
  Stat,
  Table,
} from "../components/ui";
import { useTask } from "../layout/tasks";

function auditDetail(event: Record<string, unknown>): string {
  const skip = new Set([
    "timestamp",
    "event",
    "outcome",
    "username",
    "user_id",
    "source",
    "alias",
    "task",
    "version",
    "model_version",
    "key_uid",
    "prefix",
  ]);
  const rest: Record<string, unknown> = {};
  Object.entries(event).forEach(([key, value]) => {
    if (!skip.has(key) && value !== undefined && value !== null) rest[key] = value;
  });
  return Object.keys(rest).length ? JSON.stringify(rest) : "—";
}

export default function Settings() {
  const { task: selectedTopTask } = useTask();
  const queryClient = useQueryClient();

  // ---- browser-local API settings
  const [apiBase, setApiBaseInput] = useState(() => getApiBase());
  const [apiKey, setApiKeyInput] = useState(() => getApiKey());
  const [apiSaved, setApiSaved] = useState<string | null>(null);

  // ---- password change
  const [currentPassword, setCurrentPassword] = useState("");
  const [newPassword, setNewPassword] = useState("");
  const [confirmPassword, setConfirmPassword] = useState("");
  const [passwordNote, setPasswordNote] = useState<string | null>(null);
  const [passwordError, setPasswordError] = useState<string | null>(null);

  // ---- per-user API keys
  const [keyName, setKeyName] = useState("default");
  const [createdSecret, setCreatedSecret] = useState<string | null>(null);

  // ---- task sharing
  const [shareTask, setShareTask] = useState("");
  const [shareUsername, setShareUsername] = useState("");
  const [shareRole, setShareRole] = useState<"viewer" | "editor" | "owner">("viewer");

  // ---- admin users
  const [newUsername, setNewUsername] = useState("");
  const [newUserPassword, setNewUserPassword] = useState("");
  const [newUserAdmin, setNewUserAdmin] = useState(false);
  const [resetPasswords, setResetPasswords] = useState<Record<number, string>>({});

  const meQ = useQuery({ queryKey: ["auth-me"], queryFn: () => me(), retry: false });
  const statusQ = useQuery({ queryKey: ["auth-status"], queryFn: () => authStatus(), retry: false });
  const keysQ = useQuery({ queryKey: ["auth-keys"], queryFn: () => listApiKeys(), retry: false });
  const tasksQ = useQuery({ queryKey: ["tasks"], queryFn: () => listTasks(), retry: false });
  const usersQ = useQuery({ queryKey: ["auth-users"], queryFn: () => listUsers(), retry: false });
  const auditQ = useQuery({
    queryKey: ["auth-audit"],
    queryFn: () => authAudit(200),
    retry: false,
  });

  const tasks = tasksQ.data?.tasks ?? [];
  const effectiveShareTask =
    shareTask && tasks.includes(shareTask)
      ? shareTask
      : selectedTopTask && tasks.includes(selectedTopTask)
        ? selectedTopTask
        : (tasks[0] ?? "");
  const sharesQ = useQuery({
    queryKey: ["task-shares", effectiveShareTask],
    queryFn: () => taskShares(effectiveShareTask),
    enabled: !!effectiveShareTask,
    retry: false,
  });

  const changePasswordMutation = useMutation({
    mutationFn: () => changePassword(currentPassword, newPassword),
    onSuccess: (result) => {
      setCurrentPassword("");
      setNewPassword("");
      setConfirmPassword("");
      setPasswordNote(
        `Password changed; other sessions revoked = ${String(result.sessions_revoked)}.`,
      );
      setPasswordError(null);
    },
    onError: (error) => {
      setPasswordNote(null);
      setPasswordError(error instanceof Error ? error.message : String(error));
    },
  });

  const createKeyMutation = useMutation({
    mutationFn: () => createApiKey(keyName.trim() || "default"),
    onSuccess: (result) => {
      setCreatedSecret(result.key);
      void queryClient.invalidateQueries({ queryKey: ["auth-keys"] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });
  const revokeKeyMutation = useMutation({
    mutationFn: (keyId: number) => revokeApiKey(keyId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["auth-keys"] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });

  const grantShareMutation = useMutation({
    mutationFn: () =>
      grantTaskShare(effectiveShareTask, {
        username: shareUsername.trim(),
        role: shareRole,
      }),
    onSuccess: () => {
      setShareUsername("");
      void queryClient.invalidateQueries({ queryKey: ["task-shares", effectiveShareTask] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });
  const revokeShareMutation = useMutation({
    mutationFn: (userId: number) => revokeTaskShare(effectiveShareTask, userId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["task-shares", effectiveShareTask] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });

  const createUserMutation = useMutation({
    mutationFn: () =>
      createUser({
        username: newUsername.trim(),
        password: newUserPassword,
        is_admin: newUserAdmin,
      }),
    onSuccess: () => {
      setNewUsername("");
      setNewUserPassword("");
      setNewUserAdmin(false);
      void queryClient.invalidateQueries({ queryKey: ["auth-users"] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });
  const updateUserMutation = useMutation({
    mutationFn: (args: { userId: number; body: { is_active?: boolean; is_admin?: boolean; password?: string } }) =>
      updateUser(args.userId, args.body),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["auth-users"] });
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });
  const logoutUserMutation = useMutation({
    mutationFn: (userId: number) => logoutUser(userId),
    onSuccess: () => {
      void queryClient.invalidateQueries({ queryKey: ["auth-audit"] });
    },
  });

  const auditEvents = auditQ.data?.events ?? [];
  const principal = meQ.data;
  const authEnforced = statusQ.data?.auth_enforced ?? principal?.auth_enforced ?? false;
  const hasUserAccount = principal?.user_id !== null && principal?.user_id !== undefined;
  const apiKeyRecords: ApiKeyRecord[] = keysQ.data?.keys ?? [];
  const users: PublicUser[] = usersQ.data?.users ?? [];
  const shares: TaskShare[] = sharesQ.data?.shares ?? [];
  const sharesEnforced = sharesQ.data?.auth_enforced ?? authEnforced;

  const apiKeyCopy = async () => {
    if (!createdSecret) return;
    try {
      await navigator.clipboard.writeText(createdSecret);
    } catch {
      /* clipboard unavailable */
    }
  };

  const saveApiSetting = () => {
    setApiBase(apiBase.trim());
    setApiKey(apiKey.trim());
    setApiSaved(
      `Saved in this browser. Effective API base: ${apiBase.trim() || window.location.origin} · API key ${
        apiKey.trim() ? "set" : "empty"
      }.`,
    );
  };

  const auditColumns = useMemo(
    () => ["Timestamp", "Event", "Outcome", "User", "Alias", "Task", "Version", "Key / prefix", "Details"],
    [],
  );

  return (
    <div className="stack">
      <div>
        <div className="page-head">
          <h1>Settings / Audit</h1>
          {authEnforced ? <Badge tone="warn">authentication enforced</Badge> : <Badge tone="muted">open mode</Badge>}
        </div>
        <p className="page-desc">
          Browser-local API configuration, account security, task sharing/roles, admin user
          management and the append-only audit trail (including evaluation-key and API-key
          events).
        </p>
      </div>

      <Card
        title="Browser API settings"
        sub="Stored in localStorage of this browser only: hesurrogate_api_base and hesurrogate_api_key. Empty base means same-origin API."
      >
        <div className="row">
          <div className="field" style={{ flex: "1 1 300px" }}>
            <label htmlFor="st-api-base">API Base URL</label>
            <input
              id="st-api-base"
              value={apiBase}
              onChange={(event) => setApiBaseInput(event.target.value)}
              placeholder="(empty = same origin)"
            />
          </div>
          <div className="field" style={{ flex: "1 1 300px" }}>
            <label htmlFor="st-api-key">API Key (sent as X-API-Key / WS api_key)</label>
            <input
              id="st-api-key"
              type="password"
              value={apiKey}
              onChange={(event) => setApiKeyInput(event.target.value)}
              placeholder="optional in open mode"
              autoComplete="off"
            />
          </div>
          <button type="button" className="btn primary" style={{ alignSelf: "flex-end" }} onClick={saveApiSetting}>
            Save browser settings
          </button>
          <button
            type="button"
            className="btn small"
            style={{ alignSelf: "flex-end" }}
            onClick={() => {
              setApiBaseInput("");
              setApiKeyInput("");
              setApiBase("");
              setApiKey("");
              setApiSaved("Cleared browser API settings; using same-origin defaults.");
            }}
          >
            Clear
          </button>
        </div>
        {apiSaved && <div className="ok-text" style={{ marginTop: 8 }}>{apiSaved}</div>}
        <div className="grid cols-4" style={{ marginTop: 8 }}>
          <Stat label="Effective API base" value={getEffectiveApiBase()} sub="downloads & WebSocket" />
          <Stat label="Auth posture" value={authEnforced ? "enforced" : "open"} sub={`login available: ${String(statusQ.data?.login_available ?? "—")}`} />
          <Stat label="Principal" value={principal?.username ?? "—"} sub={`source ${principal?.source ?? "—"} · admin ${String(principal?.is_admin ?? false)}`} />
          <Stat label="Session" value={statusQ.data ? `${statusQ.data.session_ttl_seconds} s TTL` : "—"} sub="cookie HttpOnly, SameSite=Strict" />
        </div>
      </Card>

      <Card title="Password change" sub="Changes the signed-in account's password and revokes the account's other sessions (the current session is kept).">
        {!hasUserAccount && (
          <div className="warn-note" style={{ marginBottom: 8 }}>
            The current principal has no account password (shared key or open-mode anonymous
            access). Sign in as a user account to change a password.
          </div>
        )}
        <div className="row">
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="st-cur-pass">current password</label>
            <input
              id="st-cur-pass"
              type="password"
              value={currentPassword}
              onChange={(event) => setCurrentPassword(event.target.value)}
              autoComplete="current-password"
            />
          </div>
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="st-new-pass">new password</label>
            <input
              id="st-new-pass"
              type="password"
              value={newPassword}
              onChange={(event) => setNewPassword(event.target.value)}
              autoComplete="new-password"
            />
          </div>
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="st-conf-pass">confirm new password</label>
            <input
              id="st-conf-pass"
              type="password"
              value={confirmPassword}
              onChange={(event) => setConfirmPassword(event.target.value)}
              autoComplete="new-password"
            />
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={changePasswordMutation.isPending || !currentPassword || !newPassword || !hasUserAccount}
            onClick={() => {
              if (newPassword !== confirmPassword) {
                setPasswordNote(null);
                setPasswordError("New password and confirmation do not match.");
                return;
              }
              changePasswordMutation.mutate();
            }}
          >
            {changePasswordMutation.isPending ? "Changing…" : "Change password"}
          </button>
        </div>
        {passwordError && <ErrorNote error={passwordError} />}
        {changePasswordMutation.isError && <ErrorNote error={changePasswordMutation.error} />}
        {passwordNote && <div className="ok-text" style={{ marginTop: 8 }}>{passwordNote}</div>}
      </Card>

      <Card title="User API keys" sub="Per-user API keys for programmatic clients and the MCP server. A key's secret is shown once at creation; later lists carry the prefix only.">
        {!hasUserAccount && (
          <div className="warn-note" style={{ marginBottom: 8 }}>
            No signed-in account: per-user API keys need a user account (the shared break-glass
            key cannot own keys).
          </div>
        )}
        <div className="row">
          <div className="field" style={{ flex: "1 1 220px" }}>
            <label htmlFor="st-key-name">new key name</label>
            <input id="st-key-name" value={keyName} onChange={(event) => setKeyName(event.target.value)} />
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={createKeyMutation.isPending || !hasUserAccount}
            onClick={() => createKeyMutation.mutate()}
          >
            {createKeyMutation.isPending ? "Creating…" : "Create API key"}
          </button>
          <button
            type="button"
            className="btn small"
            style={{ alignSelf: "flex-end" }}
            onClick={() => void keysQ.refetch()}
          >
            Refresh keys
          </button>
        </div>
        {createKeyMutation.isError && <ErrorNote error={createKeyMutation.error} />}
        {createdSecret && (
          <div className="ok-text" style={{ marginTop: 8 }}>
            New API key (copy now; it will not be shown again):{" "}
            <span className="mono-cell">{createdSecret}</span>{" "}
            <button type="button" className="btn small" onClick={() => void apiKeyCopy()}>
              Copy
            </button>
          </div>
        )}
        {keysQ.isLoading && <Loading label="Loading API keys…" />}
        {keysQ.isError && <ErrorNote error={keysQ.error} />}
        {revokeKeyMutation.isError && <ErrorNote error={revokeKeyMutation.error} />}
        <Table<ApiKeyRecord>
          columns={["Name", "Prefix", "Created", "Last used", "Actions"]}
          rows={apiKeyRecords}
          keyOf={(record) => String(record.id)}
          empty="No API keys for this account."
          render={(record) => [
            <td key="n">{record.name}</td>,
            <td key="p" className="mono-cell">
              {record.prefix}…
            </td>,
            <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
              {record.created_at}
            </td>,
            <td key="l" className="mono-cell" style={{ fontSize: 11 }}>
              {record.last_used_at ?? "never"}
            </td>,
            <td key="a">
              <button
                type="button"
                className="btn small"
                disabled={revokeKeyMutation.isPending}
                onClick={() => revokeKeyMutation.mutate(record.id)}
              >
                Revoke
              </button>
            </td>,
          ]}
        />
      </Card>

      <Card title="Task sharing & ownership roles" sub="Roles are ordered viewer < editor < owner. Owners and admins manage grants; an owner can read, edit, share and delete, an editor can mutate, a viewer is read-only.">
        <div className="row">
          <div className="field" style={{ flex: "0 1 240px" }}>
            <label htmlFor="st-share-task">task</label>
            <select
              id="st-share-task"
              value={effectiveShareTask}
              onChange={(event) => setShareTask(event.target.value)}
            >
              {tasks.length === 0 && <option value="">— no tasks —</option>}
              {tasks.map((name) => (
                <option key={name} value={name}>
                  {name}
                </option>
              ))}
            </select>
          </div>
          <div className="field" style={{ flex: "1 1 200px" }}>
            <label htmlFor="st-share-user">username</label>
            <input
              id="st-share-user"
              value={shareUsername}
              onChange={(event) => setShareUsername(event.target.value)}
              placeholder="existing account username"
            />
          </div>
          <div className="field" style={{ flex: "0 1 140px" }}>
            <label htmlFor="st-share-role">role</label>
            <select
              id="st-share-role"
              value={shareRole}
              onChange={(event) => setShareRole(event.target.value as "viewer" | "editor" | "owner")}
            >
              <option value="viewer">viewer</option>
              <option value="editor">editor</option>
              <option value="owner">owner</option>
            </select>
          </div>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={grantShareMutation.isPending || !effectiveShareTask || !shareUsername.trim()}
            onClick={() => grantShareMutation.mutate()}
          >
            {grantShareMutation.isPending ? "Granting…" : "Grant / update role"}
          </button>
        </div>
        {!sharesEnforced && (
          <div className="warn-note" style={{ marginTop: 8 }}>
            Authentication is disabled (open mode): every caller is treated as owner and the ACL
            is bypassed. Grants recorded here become effective once authentication is enforced.
          </div>
        )}
        <div className="hint">
          The last owner of a task cannot be removed (409); grant another owner first. Grants are
          written as <span className="mono-cell">task.share</span> /{" "}
          <span className="mono-cell">task.unshare</span> audit events.
        </div>
        {sharesQ.isLoading && <Loading label="Loading shares…" />}
        {sharesQ.isError && <ErrorNote error={sharesQ.error} />}
        {grantShareMutation.isError && <ErrorNote error={grantShareMutation.error} />}
        {revokeShareMutation.isError && <ErrorNote error={revokeShareMutation.error} />}
        <Table<TaskShare>
          columns={["User", "Role", "Active", "Granted by", "Created at", "Actions"]}
          rows={shares}
          keyOf={(share) => String(share.user_id)}
          empty="No explicit grants for this task (open mode or unshared)."
          render={(share) => [
            <td key="u">
              {share.username ?? `user #${share.user_id}`}
              <span className="muted mono-cell" style={{ fontSize: 11 }}>
                {" "}
                #{share.user_id}
              </span>
            </td>,
            <td key="r">
              <Badge tone={share.role === "owner" ? "ok" : share.role === "editor" ? "info" : "muted"}>
                {share.role}
              </Badge>
            </td>,
            <td key="a">{share.is_active ? "yes" : "no"}</td>,
            <td key="g" className="mono-cell">
              {share.granted_by ?? "—"}
            </td>,
            <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
              {share.created_at}
            </td>,
            <td key="x">
              <button
                type="button"
                className="btn small"
                disabled={revokeShareMutation.isPending}
                onClick={() => revokeShareMutation.mutate(share.user_id)}
              >
                Remove
              </button>
            </td>,
          ]}
        />
      </Card>

      <Card title="Admin user management" sub="Admin-only account endpoints. Create users, activate/deactivate, grant or remove admin, reset a password and revoke sessions.">
        <div className="row">
          <div className="field" style={{ flex: "0 1 190px" }}>
            <label htmlFor="st-user-name">username</label>
            <input
              id="st-user-name"
              value={newUsername}
              onChange={(event) => setNewUsername(event.target.value)}
            />
          </div>
          <div className="field" style={{ flex: "0 1 220px" }}>
            <label htmlFor="st-user-pass">password</label>
            <input
              id="st-user-pass"
              type="password"
              value={newUserPassword}
              onChange={(event) => setNewUserPassword(event.target.value)}
              autoComplete="new-password"
            />
          </div>
          <label className="radio-row" style={{ margin: 0, alignSelf: "flex-end" }}>
            <input
              type="checkbox"
              checked={newUserAdmin}
              onChange={(event) => setNewUserAdmin(event.target.checked)}
            />
            administrator
          </label>
          <button
            type="button"
            className="btn primary"
            style={{ alignSelf: "flex-end" }}
            disabled={createUserMutation.isPending || !newUsername.trim() || !newUserPassword}
            onClick={() => createUserMutation.mutate()}
          >
            {createUserMutation.isPending ? "Creating…" : "Create user"}
          </button>
          <button
            type="button"
            className="btn small"
            style={{ alignSelf: "flex-end" }}
            onClick={() => void usersQ.refetch()}
          >
            Refresh users
          </button>
        </div>
        {usersQ.isLoading && <Loading label="Loading users…" />}
        {usersQ.isError && <ErrorNote error={usersQ.error} />}
        {createUserMutation.isError && <ErrorNote error={createUserMutation.error} />}
        {updateUserMutation.isError && <ErrorNote error={updateUserMutation.error} />}
        {logoutUserMutation.isError && <ErrorNote error={logoutUserMutation.error} />}
        {!usersQ.isError && (
          <Table<PublicUser>
            columns={["User", "Active", "Admin", "Created", "Reset password", "Actions"]}
            rows={users}
            keyOf={(user) => String(user.user_id)}
            empty="No accounts exist yet (open mode or before bootstrap)."
            render={(user) => [
              <td key="u">
                {user.username}
                <span className="muted mono-cell" style={{ fontSize: 11 }}>
                  {" "}
                  #{user.user_id}
                </span>
              </td>,
              <td key="a">
                <Badge tone={user.is_active ? "ok" : "muted"}>
                  {user.is_active ? "active" : "inactive"}
                </Badge>
              </td>,
              <td key="ad">
                <Badge tone={user.is_admin ? "info" : "muted"}>
                  {user.is_admin ? "admin" : "user"}
                </Badge>
              </td>,
              <td key="c" className="mono-cell" style={{ fontSize: 11 }}>
                {user.created_at}
              </td>,
              <td key="p">
                <div className="row" style={{ gap: 4, flexWrap: "nowrap" }}>
                  <input
                    type="password"
                    value={resetPasswords[user.user_id] ?? ""}
                    onChange={(event) =>
                      setResetPasswords((current) => ({
                        ...current,
                        [user.user_id]: event.target.value,
                      }))
                    }
                    placeholder="new password"
                    style={{ minWidth: 120 }}
                  />
                  <button
                    type="button"
                    className="btn small"
                    disabled={!resetPasswords[user.user_id]}
                    onClick={() => {
                      const value = resetPasswords[user.user_id];
                      if (!value) return;
                      updateUserMutation.mutate({ userId: user.user_id, body: { password: value } });
                      setResetPasswords((current) => ({ ...current, [user.user_id]: "" }));
                    }}
                  >
                    Set
                  </button>
                </div>
              </td>,
              <td key="x">
                <div className="row" style={{ gap: 4, flexWrap: "wrap" }}>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() =>
                      updateUserMutation.mutate({
                        userId: user.user_id,
                        body: { is_active: !user.is_active },
                      })
                    }
                  >
                    {user.is_active ? "Deactivate" : "Activate"}
                  </button>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() =>
                      updateUserMutation.mutate({
                        userId: user.user_id,
                        body: { is_admin: !user.is_admin },
                      })
                    }
                  >
                    {user.is_admin ? "Remove admin" : "Make admin"}
                  </button>
                  <button
                    type="button"
                    className="btn small"
                    onClick={() => logoutUserMutation.mutate(user.user_id)}
                  >
                    Revoke sessions
                  </button>
                </div>
              </td>,
            ]}
          />
        )}
      </Card>

      <Card
        title="Audit log"
        sub="Append-only identity, key-management and sharing events, newest first. Secrets are never recorded (only key prefixes and evaluation-key UIDs/sizes/digests)."
      >
        <div className="row" style={{ alignItems: "center", marginBottom: 8 }}>
          <Stat
            label="Events shown"
            value={String(auditEvents.length)}
            sub={`${auditQ.data?.count ?? 0} returned · limit 200`}
          />
          <button type="button" className="btn small" onClick={() => void auditQ.refetch()}>
            Refresh audit
          </button>
        </div>
        {auditQ.isLoading && <Loading label="Loading audit log…" />}
        {auditQ.isError && <ErrorNote error={auditQ.error} />}
        <Table<Record<string, unknown>>
          columns={auditColumns}
          rows={auditEvents}
          keyOf={(event, index) =>
            `${String(event.timestamp ?? "")}-${String(event.event ?? "")}-${index}`
          }
          empty="No audit events recorded yet."
          render={(event) => [
            <td key="t" className="mono-cell" style={{ fontSize: 11 }}>
              {String(event.timestamp ?? "—")}
            </td>,
            <td key="e">
              <Badge
                tone={
                  String(event.event ?? "").startsWith("evaluation_key")
                    ? "info"
                    : String(event.event ?? "").startsWith("task.")
                      ? "warn"
                      : "muted"
                }
              >
                {String(event.event ?? "—")}
              </Badge>
            </td>,
            <td key="o">{String(event.outcome ?? "—")}</td>,
            <td key="u">{String(event.username ?? "—")}</td>,
            <td key="al" className="mono-cell">
              {String(event.alias ?? "—")}
            </td>,
            <td key="tk" className="mono-cell">
              {String(event.task ?? event.task_name ?? "—")}
            </td>,
            <td key="v" className="mono-cell">
              {String(event.version ?? event.model_version ?? "—")}
            </td>,
            <td key="k" className="mono-cell" style={{ fontSize: 11 }}>
              {String(event.key_uid ?? event.prefix ?? "—")}
            </td>,
            <td key="d" className="mono-cell" style={{ fontSize: 11 }}>
              {auditDetail(event)}
            </td>,
          ]}
        />
      </Card>

      {(tasksQ.isError || auditQ.isError) && (
        <EmptyState
          title="Some settings sections need a signed-in account"
          hint="Admin endpoints answer 403 for non-admin principals; sign in as an administrator or enable authentication."
        />
      )}
    </div>
  );
}

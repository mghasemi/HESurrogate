/**
 * Sign-in screen rendered above every route when the API enforces
 * authentication and the caller has no valid session or API key.
 *
 * Two ways in:
 * - username + password — the API sets an HttpOnly session cookie;
 * - an API key (personal key or the shared break-glass key) saved in
 *   `localStorage` and sent as `X-API-Key`.
 *
 * With no accounts yet the form cannot succeed; the server's bootstrap
 * instructions (environment variables) are shown instead.
 */

import { useState } from "react";

import { me as fetchMe, setApiKey } from "../api";
import { useAuth } from "./auth";

export default function LoginPage() {
  const { login, status, refresh } = useAuth();
  const [username, setUsername] = useState("");
  const [password, setPassword] = useState("");
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);
  const [apiKey, setApiKeyDraft] = useState("");
  const [keyBusy, setKeyBusy] = useState(false);
  const [keyError, setKeyError] = useState<string | null>(null);

  const submit = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy(true);
    setError(null);
    try {
      await login(username.trim(), password);
    } catch (err) {
      const message = err instanceof Error ? err.message : String(err);
      setError(
        message.includes("429")
          ? "Too many failed attempts — wait a few minutes before trying again."
          : "Invalid username or password.",
      );
    } finally {
      setBusy(false);
    }
  };

  const submitKey = async (event: React.FormEvent) => {
    event.preventDefault();
    const key = apiKey.trim();
    if (!key) return;
    setKeyBusy(true);
    setKeyError(null);
    setApiKey(key);
    try {
      const principal = await fetchMe();
      if (principal.source === "anonymous") {
        setApiKey("");
        setKeyError("The API key was not accepted.");
      } else {
        await refresh();
      }
    } catch {
      setApiKey("");
      setKeyError("The API key was not accepted.");
    } finally {
      setKeyBusy(false);
    }
  };

  const bootstrap = status?.bootstrap_required ?? false;

  return (
    <div className="login-page">
      <div className="card login-card">
        <div className="brand">
          <div className="logo">HE</div>
          <div>
            <div className="name">HESurrogate</div>
            <div className="sub muted">Control Plane</div>
          </div>
        </div>

        <h2>Sign in</h2>
        <p className="muted">
          This deployment requires an account. Sessions are kept in an HttpOnly cookie and can
          be revoked by an administrator.
        </p>

        {bootstrap ? (
          <div className="warn-note">
            <p>
              <strong>No accounts exist yet.</strong> Create the first administrator on the
              server by starting the API once with these environment variables set, then
              reload this page:
            </p>
            <pre className="mono">
              HESURROGATE_ADMIN_USERNAME=you{"\n"}HESURROGATE_ADMIN_PASSWORD=…{"\n"}
              HESURROGATE_REQUIRE_AUTH=1
            </pre>
            <p>
              Alternatively, set a shared <code>HESURROGATE_API_KEY</code> on the server and
              use it in the API-key field below.
            </p>
          </div>
        ) : (
          <form onSubmit={submit}>
            <div className="field">
              <label htmlFor="login-username">Username</label>
              <input
                id="login-username"
                value={username}
                onChange={(event) => setUsername(event.target.value)}
                autoComplete="username"
                autoFocus
                required
              />
            </div>
            <div className="field">
              <label htmlFor="login-password">Password</label>
              <input
                id="login-password"
                type="password"
                value={password}
                onChange={(event) => setPassword(event.target.value)}
                autoComplete="current-password"
                required
              />
            </div>
            {error && (
              <p className="error-note" role="alert">
                {error}
              </p>
            )}
            <button className="btn primary" type="submit" disabled={busy || !username || !password}>
              {busy ? "Signing in…" : "Sign in"}
            </button>
          </form>
        )}

        <hr className="divider" />

        <form onSubmit={submitKey} aria-label="API key sign-in">
          <div className="field">
            <label htmlFor="login-api-key">API key (personal key or shared break-glass key)</label>
            <input
              id="login-api-key"
              type="password"
              value={apiKey}
              onChange={(event) => setApiKeyDraft(event.target.value)}
              autoComplete="off"
              placeholder="hsk_…"
            />
          </div>
          {keyError && (
            <p className="error-note" role="alert">
              {keyError}
            </p>
          )}
          <button className="btn" type="submit" disabled={keyBusy || !apiKey.trim()}>
            {keyBusy ? "Checking key…" : "Use API key"}
          </button>
        </form>
      </div>
    </div>
  );
}

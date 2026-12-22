/**
 * Top bar: page title, shared task picker, live active-jobs pill, serving pin
 * pill, API online/offline indicator, hardware badge and the identity menu.
 */

import { useState } from "react";
import { Link, useLocation } from "react-router-dom";
import { Menu } from "lucide-react";

import { Badge } from "../components/ui";
import { useAuth, useUsername } from "./auth";
import { useActiveJobs, useHealth, useReady, useServingPin, useTaskList } from "./hooks";
import { PAGE_TITLES } from "./navigation";
import { useTask } from "./tasks";

/** Sentinel option value for "add a new task" in the task dropdown. */
const NEW_TASK_VALUE = "__new_task__";

function TaskPicker() {
  const { task, setTask } = useTask();
  const tasksQuery = useTaskList(true);
  const [addingNew, setAddingNew] = useState(false);
  const [draft, setDraft] = useState("");

  const known = tasksQuery.data?.tasks ?? [];
  const options = task && !known.includes(task) ? [...known, task] : known;

  const commitNewTask = () => {
    const name = draft.trim();
    setAddingNew(false);
    setDraft("");
    if (name) setTask(name);
  };

  return (
    <label className="task-picker">
      Task
      {addingNew ? (
        <input
          autoFocus
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
          onBlur={commitNewTask}
          onKeyDown={(event) => {
            if (event.key === "Enter") commitNewTask();
            else if (event.key === "Escape") {
              setAddingNew(false);
              setDraft("");
            }
          }}
          placeholder="new task name, press Enter"
          spellCheck={false}
          aria-label="New task name"
        />
      ) : (
        <select
          value={task || ""}
          aria-label="Task"
          onChange={(event) => {
            if (event.target.value === NEW_TASK_VALUE) setAddingNew(true);
            else setTask(event.target.value);
          }}
        >
          <option value="">— select a task —</option>
          {options.map((name) => (
            <option key={name} value={name}>
              {name}
            </option>
          ))}
          <option value={NEW_TASK_VALUE}>+ Add new task…</option>
        </select>
      )}
    </label>
  );
}

function ActiveJobsPill() {
  const count = useActiveJobs(true);
  if (count === null || count === 0) return null;
  return (
    <Link to="/jobs" className="pill pill-jobs" aria-label={`${count} jobs active`}>
      {count} jobs active
    </Link>
  );
}

function ServingPill() {
  const { task } = useTask();
  const pin = useServingPin(task);
  if (!pin) return null;
  return (
    <Link
      to="/registry"
      className="pill pill-serving"
      title="Registry production alias pinned for FHE serving"
    >
      Serving {pin.version} · {pin.task}
    </Link>
  );
}

function ApiStatus() {
  const online = useHealth();
  return (
    <span className={`health-dot${online ? " ok" : online === false ? " down" : ""}`}>
      <span className="dot" />
      {online === null ? "checking…" : online ? "API online" : "API offline"}
    </span>
  );
}

function HardwareBadge() {
  const ready = useReady();
  const target = ready?.environment?.target;
  if (!target) return null;
  return (
    <Badge tone="muted" title={`${target.os ?? ""} ${target.machine ?? ""}`.trim()}>
      {target.arch} · {String(target.device).toUpperCase()}
    </Badge>
  );
}

function IdentityMenu() {
  const { me, status, logout } = useAuth();
  const username = useUsername();
  if (!status) return null;
  if (!status.auth_enforced) {
    return (
      <Badge tone="warn" title="The API is running with authentication disabled">
        no auth
      </Badge>
    );
  }
  if (!me || me.source === "anonymous") return null;
  return (
    <details className="menu">
      <summary className="btn small">
        {username}
        {me.is_admin ? " · admin" : ""}
      </summary>
      <div className="menu-panel">
        <div className="menu-meta muted">
          {me.source === "api_key" ? "API key" : me.source === "static" ? "shared key" : "session"}
        </div>
        <Link to="/settings" className="menu-item">
          Settings / Audit
        </Link>
        <button type="button" className="menu-item" onClick={() => void logout()}>
          Sign out
        </button>
      </div>
    </details>
  );
}

export default function Topbar({ onMenu }: { onMenu: () => void }) {
  const location = useLocation();
  const title = PAGE_TITLES[location.pathname] ?? "HESurrogate";

  return (
    <header className="topbar">
      <button type="button" className="btn icon-btn menu-btn" onClick={onMenu} aria-label="Toggle navigation">
        <Menu size={16} />
      </button>
      <span className="title">{title}</span>
      <span className="spacer" />
      <TaskPicker />
      <ActiveJobsPill />
      <ServingPill />
      <ApiStatus />
      <HardwareBadge />
      <IdentityMenu />
    </header>
  );
}

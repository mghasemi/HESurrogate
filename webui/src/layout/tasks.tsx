/**
 * Shared task selection, persisted across pages (`localStorage` key
 * `hesurrogate_task`). The task picker in the top bar writes it; pages read it.
 */

import { createContext, useContext, useState } from "react";
import type { ReactNode } from "react";

const KEY = "hesurrogate_task";

interface TaskContextValue {
  task: string;
  setTask: (task: string) => void;
}

const TaskContext = createContext<TaskContextValue>({ task: "", setTask: () => {} });

export function TaskProvider({ children }: { children: ReactNode }) {
  const [task, setTaskState] = useState<string>(() => localStorage.getItem(KEY) ?? "");
  const setTask = (next: string) => {
    setTaskState(next);
    if (next) localStorage.setItem(KEY, next);
    else localStorage.removeItem(KEY);
  };
  return <TaskContext.Provider value={{ task, setTask }}>{children}</TaskContext.Provider>;
}

export function useTask(): TaskContextValue {
  return useContext(TaskContext);
}

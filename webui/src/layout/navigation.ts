/** Sidebar navigation model: the six groups and page titles (Web UI plan §2 Phase 0 item 3). */

import {
  ArrowLeftRight,
  Boxes,
  ClipboardCheck,
  Cpu,
  Database,
  Eraser,
  FileText,
  FlaskConical,
  FolderKanban,
  Gauge,
  GitCompare,
  KeyRound,
  LayoutDashboard,
  Lightbulb,
  LineChart,
  ListChecks,
  Network,
  Ruler,
  ScrollText,
  Settings2,
  Sigma,
} from "lucide-react";

export interface NavEntry {
  to: string;
  label: string;
  icon: typeof LayoutDashboard;
}

export const NAV_GROUPS: Array<{ label: string; items: NavEntry[] }> = [
  {
    label: "Overview",
    items: [
      { to: "/", label: "Dashboard", icon: LayoutDashboard },
      { to: "/projects", label: "Projects", icon: FolderKanban },
    ],
  },
  {
    label: "1. Data",
    items: [
      { to: "/datasets", label: "Datasets", icon: Database },
      { to: "/compare", label: "Dataset Compare", icon: GitCompare },
      { to: "/linkage", label: "Dataset Linkage", icon: ArrowLeftRight },
      { to: "/cohort-report", label: "Cohort Report", icon: FileText },
      { to: "/preprocessing", label: "Data Preprocessing", icon: Eraser },
      { to: "/features", label: "Feature Analysis", icon: Sigma },
      { to: "/design", label: "Experiment Design", icon: Ruler },
    ],
  },
  {
    label: "2. Model",
    items: [
      { to: "/experiments", label: "Experiments", icon: FlaskConical },
      { to: "/evaluation", label: "Evaluation", icon: LineChart },
      { to: "/explain", label: "Explain", icon: Lightbulb },
      { to: "/bundles", label: "Model Bundles", icon: Boxes },
      { to: "/federation", label: "Federation", icon: Network },
    ],
  },
  {
    label: "3. Release",
    items: [
      { to: "/quality-gates", label: "Quality Gates", icon: ClipboardCheck },
      { to: "/registry", label: "Registry & Deployment", icon: Gauge },
    ],
  },
  {
    label: "4. Operate",
    items: [
      { to: "/keys", label: "Evaluation Keys", icon: KeyRound },
      { to: "/inference", label: "Encrypted Inference", icon: Cpu },
    ],
  },
  {
    label: "System",
    items: [
      { to: "/jobs", label: "Jobs", icon: ListChecks },
      { to: "/logs", label: "Logs", icon: ScrollText },
      { to: "/settings", label: "Settings / Audit", icon: Settings2 },
    ],
  },
];

export const PAGE_TITLES: Record<string, string> = Object.fromEntries(
  NAV_GROUPS.flatMap((group) => group.items.map((item) => [item.to, item.label])),
);

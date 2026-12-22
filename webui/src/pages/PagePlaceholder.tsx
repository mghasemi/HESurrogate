/**
 * Honest placeholder for a page whose plan item has not landed yet. It names
 * the page and the plan item that will replace it; it never fakes data.
 */

import { Badge } from "../components/ui";

export function PagePlaceholder({
  title,
  phase,
  summary,
}: {
  title: string;
  phase: string;
  summary: string;
}) {
  return (
    <div className="page">
      <header className="page-head">
        <h1>{title}</h1>
        <Badge tone="info">planned · {phase}</Badge>
      </header>
      <p className="muted">{summary}</p>
    </div>
  );
}

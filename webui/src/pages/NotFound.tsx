import type { ReactNode } from "react";

export default function NotFound({ back }: { back: ReactNode }) {
  return (
    <main style={{ padding: 24 }}>
      <h1 style={{ fontSize: 18, margin: "0 0 8px" }}>Page not found</h1>
      <p style={{ color: "var(--muted)" }}>{back}</p>
    </main>
  );
}

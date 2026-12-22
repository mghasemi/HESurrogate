/**
 * Placeholder Dashboard (P0.1 scaffold).
 *
 * The real cross-task dashboard (KPIs, getting-started checklist, recent
 * compilation & gate events) lands in P1.1; the auth gate and app shell land
 * in P0.3. This page exists so the Vite workspace and route-level lazy
 * splitting can be built and exercised end to end.
 */
export default function Dashboard() {
  return (
    <main style={{ padding: 24, maxWidth: 720 }}>
      <h1 style={{ fontSize: 20, margin: "0 0 8px" }}>HESurrogate Control Plane</h1>
      <p style={{ color: "var(--muted)" }}>
        Web UI scaffold (P0.1). Pages, the auth gate, and the API client land in
        the next plan items.
      </p>
    </main>
  );
}

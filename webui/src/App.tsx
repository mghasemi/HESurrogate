import { lazy, Suspense } from "react";
import { BrowserRouter, Link, Route, Routes } from "react-router-dom";

// Route-level code splitting: each page is its own chunk so the initial load
// only pays for the shell plus the first route. Real pages land in later
// plan items (P0.3 onward); the two placeholders below prove the split.
const DashboardPage = lazy(() => import("./pages/Dashboard"));
const NotFoundPage = lazy(() => import("./pages/NotFound"));

export default function App() {
  return (
    <BrowserRouter>
      <Suspense fallback={<p style={{ padding: 24 }}>Loading…</p>}>
        <Routes>
          <Route path="/" element={<DashboardPage />} />
          <Route path="/jobs" element={<DashboardPage />} />
          <Route
            path="*"
            element={<NotFoundPage back={<Link to="/">Dashboard</Link>} />}
          />
        </Routes>
      </Suspense>
    </BrowserRouter>
  );
}

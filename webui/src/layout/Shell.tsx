/**
 * Auth gate + app shell.
 *
 * The gate sits above every route: while the status/identity probe is in
 * flight it shows a loading note; with authentication enforced and no session
 * or API key it renders the sign-in screen and mounts no page. Otherwise it
 * renders the sidebar, top bar, the matched page (`Outlet`) and the
 * notification region.
 */

import { Suspense, lazy, useState } from "react";
import { Outlet } from "react-router-dom";

import { Loading } from "../components/ui";
import NotificationRegion from "./NotificationRegion";
import Sidebar from "./Sidebar";
import Topbar from "./Topbar";
import { useAuth } from "./auth";

const LoginPage = lazy(() => import("./Login"));

export default function Shell() {
  const [navOpen, setNavOpen] = useState(false);
  const { loading, needsLogin } = useAuth();

  if (loading) {
    return <Loading label="Checking session…" />;
  }
  if (needsLogin) {
    return (
      <Suspense fallback={<Loading label="Loading…" />}>
        <LoginPage />
      </Suspense>
    );
  }

  return (
    <div className={`shell${navOpen ? " nav-open" : ""}`}>
      {navOpen && <div className="scrim" onClick={() => setNavOpen(false)} />}
      <Sidebar onNavigate={() => setNavOpen(false)} />
      <div className="main">
        <Topbar onMenu={() => setNavOpen((open) => !open)} />
        <main className="content">
          <Suspense fallback={<Loading label="Loading page…" />}>
            <Outlet />
          </Suspense>
        </main>
      </div>
      <NotificationRegion />
    </div>
  );
}

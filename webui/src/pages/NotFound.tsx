import { Link } from "react-router-dom";

export default function NotFound() {
  return (
    <div className="page">
      <header className="page-head">
        <h1>Page not found</h1>
      </header>
      <p className="muted">
        No page lives at this address. <Link to="/">Go to the Dashboard</Link>.
      </p>
    </div>
  );
}

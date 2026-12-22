/** Responsive sidebar rendering the grouped control-plane sections. */

import { NavLink } from "react-router-dom";

import { NAV_GROUPS } from "./navigation";

export default function Sidebar({ onNavigate }: { onNavigate: () => void }) {
  return (
    <aside className="sidebar" aria-label="Sections">
      <div className="brand">
        <div className="logo">HE</div>
        <div>
          <div className="name">HESurrogate</div>
          <div className="sub">Control Plane</div>
        </div>
      </div>
      {NAV_GROUPS.map((group) => (
        <nav key={group.label}>
          <div className="nav-group-label">{group.label}</div>
          {group.items.map(({ to, label, icon: Icon }) => (
            <NavLink
              key={to}
              to={to}
              end={to === "/"}
              onClick={onNavigate}
              className={({ isActive }) => `nav-item${isActive ? " active" : ""}`}
            >
              <Icon size={16} />
              {label}
            </NavLink>
          ))}
        </nav>
      ))}
    </aside>
  );
}

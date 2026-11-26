
import { useState } from "react";

const navigationItems = [
  { id: "dashboard", label: "Dashboard", icon: "◫" },
  { id: "prediction", label: "New Prediction", icon: "＋" },
  { id: "models", label: "ML Models", icon: "◈" },
  { id: "evaluation", label: "Model Evaluation", icon: "▥" },
];

export default function Sidebar({ activePage, onNavigate }) {
  const [collapsed, setCollapsed] = useState(false);

  return (
    <aside className={`sidebar ${collapsed ? "collapsed" : ""}`}>
      <div className="sidebar-header">
        <div className="brand-icon">TH</div>

        {!collapsed && (
          <div className="brand-text">
            <h2>THE HEALTHY</h2>
            <span>MACHINE</span>
          </div>
        )}
      </div>

      <div className="sidebar-section">
        {!collapsed && <span className="section-label">WORKSPACE</span>}

        <nav className="sidebar-navigation">
          {navigationItems.map((item) => (
            <button
              key={item.id}
              className={`nav-item ${
                activePage === item.id ? "active" : ""
              }`}
              onClick={() => onNavigate(item.id)}
              title={collapsed ? item.label : undefined}
            >
              <span className="nav-icon">{item.icon}</span>

              {!collapsed && <span>{item.label}</span>}
            </button>
          ))}
        </nav>
      </div>

      <div className="sidebar-bottom">
        <div className="system-status">
          <span className="status-indicator" />
          {!collapsed && (
            <div>
              <strong>System Online</strong>
              <small>Local environment</small>
            </div>
          )}
        </div>

        <button
          className="collapse-button"
          onClick={() => setCollapsed(!collapsed)}
        >
          {collapsed ? "→" : "←"}
          {!collapsed && " Collapse sidebar"}
        </button>
      </div>
    </aside>
  );
}

import React from "react";
import {
  Activity,
  BarChart3,
  CopyCheck,
  Cpu,
  Database,
  FileSearch,
  FileText,
  FolderKanban,
  Grid,
  Image as ImageIcon,
  LayoutDashboard,
  Search,
  Settings,
} from "lucide-react";
import { NavPage } from "../api/client";

interface SidebarProps {
  activePage: NavPage;
  onSelect: (page: NavPage) => void;
}

const NAV_GROUPS: { label: string; items: { id: NavPage; label: string; icon: React.ReactNode }[] }[] = [
  {
    label: "Workspace",
    items: [
      { id: "dashboard", label: "Dashboard", icon: <LayoutDashboard size={16} /> },
      { id: "collections", label: "Collections", icon: <FolderKanban size={16} /> },
      { id: "models", label: "Model Library", icon: <Cpu size={16} /> },
    ],
  },
  {
    label: "Semantic Search",
    items: [
      { id: "image-search", label: "Semantic Image Search", icon: <Search size={16} /> },
      { id: "similar-search", label: "Similar Image Search", icon: <ImageIcon size={16} /> },
      { id: "doc-search", label: "Document Search", icon: <FileSearch size={16} /> },
    ],
  },
  {
    label: "Analysis & Quality",
    items: [
      { id: "duplicates", label: "Duplicate Finder", icon: <CopyCheck size={16} /> },
      { id: "explorer", label: "Collection Explorer", icon: <Grid size={16} /> },
      { id: "monitor", label: "Index Monitor", icon: <Activity size={16} /> },
      { id: "evaluation", label: "Evaluation Studio", icon: <BarChart3 size={16} /> },
    ],
  },
  {
    label: "System",
    items: [
      { id: "reports", label: "Reports", icon: <FileText size={16} /> },
      { id: "settings", label: "Settings", icon: <Settings size={16} /> },
    ],
  },
];

export const Sidebar: React.FC<SidebarProps> = ({ activePage, onSelect }) => {
  return (
    <aside className="sidebar">
      <div className="brand-block">
        <svg width="38" height="38" viewBox="0 0 256 256" fill="none" aria-label="Studio Logo">
          <rect x="12" y="12" width="232" height="232" rx="52" fill="#1C3023" stroke="#294536" strokeWidth="8" />
          <path d="M158 158L204 204" stroke="#22C55E" strokeWidth="22" strokeLinecap="round" />
          <circle cx="114" cy="114" r="62" fill="#0D1410" stroke="#22C55E" strokeWidth="14" />
          <path d="M84 118L114 82L144 106L116 144L84 118Z" stroke="#4ADE80" strokeWidth="6" fill="#15803D" fillOpacity="0.4" />
          <circle cx="114" cy="82" r="9" fill="#F0FDF4" />
          <circle cx="84" cy="118" r="8" fill="#4ADE80" />
          <circle cx="144" cy="106" r="8" fill="#4ADE80" />
          <circle cx="116" cy="144" r="8" fill="#22C55E" />
        </svg>
        <div>
          <div className="brand-title">Semantic Search Studio</div>
          <div className="brand-sub">100% Local · Emerald AI</div>
        </div>
      </div>

      <nav className="nav-scroll">
        {NAV_GROUPS.map((grp) => (
          <div key={grp.label}>
            <div className="nav-group-label">{grp.label}</div>
            {grp.items.map((item) => (
              <button
                key={item.id}
                className={`nav-item ${activePage === item.id ? "active" : ""}`}
                onClick={() => onSelect(item.id)}
              >
                {item.icon}
                <span>{item.label}</span>
              </button>
            ))}
          </div>
        ))}
      </nav>

      <div className="card-elevated" style={{ marginTop: 12, padding: "10px 12px" }}>
        <div style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 12, fontWeight: 600 }}>
          <Database size={14} color="#4ADE80" />
          <span>Localhost Privacy Mode</span>
        </div>
        <div style={{ fontSize: 11, color: "var(--text-secondary)", marginTop: 4 }}>
          Zero cloud calls · No telemetry · User-selected folders only
        </div>
      </div>
    </aside>
  );
};

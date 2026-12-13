import React from "react";
import { Cpu, HardDrive, RefreshCw, ShieldCheck } from "lucide-react";

interface TopBarProps {
  hardware: any;
  onRefresh: () => void;
}

export const TopBar: React.FC<TopBarProps> = ({ hardware, onRefresh }) => {
  const cuda = hardware?.cuda_available;
  const gpuLabel = cuda
    ? `${hardware.gpu_name} · ${Math.round(hardware.vram_available_mb)} / ${Math.round(hardware.vram_total_mb)} MB VRAM free`
    : "CPU Inference Mode";

  return (
    <header className="topbar">
      <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
        <span className={`badge ${cuda ? "badge-emerald" : "badge-warn"}`}>
          <Cpu size={12} />
          {gpuLabel}
        </span>
        {hardware && (
          <span className="badge">
            <HardDrive size={12} />
            RAM: {hardware.ram_available_gb} / {hardware.ram_total_gb} GB free
          </span>
        )}
        <span className="badge badge-emerald">
          <ShieldCheck size={12} />
          127.0.0.1 Local Only
        </span>
      </div>

      <button className="btn btn-sm" onClick={onRefresh} title="Refresh hardware & studio state">
        <RefreshCw size={13} />
        Refresh Telemetry
      </button>
    </header>
  );
};

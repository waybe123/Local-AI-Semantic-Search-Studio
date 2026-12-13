import React, { useEffect, useState } from "react";
import { Activity, RefreshCw, StopCircle } from "lucide-react";
import { api } from "../api/client";

export const IndexMonitor: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [jobs, setJobs] = useState<any[]>([]);
  const [liveMap, setLiveMap] = useState<Record<string, any>>({});

  const refresh = async () => {
    const [cols, jobList] = await Promise.all([api.listCollections(), api.listJobs()]);
    setCollections(cols);
    setJobs(jobList);
    const liveEntries: Record<string, any> = {};
    for (const c of cols) {
      liveEntries[c.id] = await api.getIndexProgress(c.id);
    }
    setLiveMap(liveEntries);
  };

  useEffect(() => {
    refresh();
    const timer = setInterval(refresh, 1500);
    return () => clearInterval(timer);
  }, []);

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Indexing Monitor &amp; Performance Telemetry</h1>
          <p className="page-subtitle">
            Real-time queue status, throughput (files/sec, images/sec, chunks/sec), peak VRAM/RAM, and failed file logs.
          </p>
        </div>
        <button className="btn btn-sm" onClick={refresh}>
          <RefreshCw size={13} /> Refresh
        </button>
      </div>

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(320px, 1fr))", gap: 14, marginBottom: 20 }}>
        {collections.map((c) => {
          const live = liveMap[c.id] || {};
          const running = live.status === "running" || live.status === "queued";
          const pct = live.total_files > 0 ? Math.min(100, Math.round((live.processed_files / live.total_files) * 100)) : c.index_status === "ready" ? 100 : 0;
          return (
            <div key={c.id} className="card">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span style={{ fontWeight: 700 }}>{c.name}</span>
                <span className={`badge ${running ? "badge-emerald" : ""}`}>{live.status || c.index_status}</span>
              </div>
              <div className="progress-track" style={{ marginBottom: 8 }}>
                <div className="progress-fill" style={{ width: `${pct}%` }} />
              </div>
              <div className="mono muted" style={{ fontSize: 11, marginBottom: 10 }}>
                {live.processed_files ?? 0}/{live.total_files ?? c.total_files} files · {live.files_per_sec ?? 0} files/s · Peak VRAM {live.peak_vram_mb ?? 0} MB
              </div>
              <div style={{ display: "flex", gap: 8 }}>
                {running ? (
                  <button className="btn btn-danger btn-sm" onClick={() => api.cancelIndexing(c.id)}>
                    <StopCircle size={13} /> Cancel
                  </button>
                ) : (
                  <>
                    <button className="btn btn-sm btn-primary" onClick={() => api.startIndexing(c.id, "incremental")}>
                      <Activity size={13} /> Run Incremental
                    </button>
                    {c.failed_count > 0 && (
                      <button className="btn btn-sm" onClick={() => api.startIndexing(c.id, "retry_failed")}>
                        Retry Failed ({c.failed_count})
                      </button>
                    )}
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>

      <div className="card">
        <h3 style={{ margin: "0 0 12px", fontSize: 16 }}>Completed &amp; Active Indexing Jobs</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Job ID</th>
                <th>Status</th>
                <th>Indexed / Skipped / Failed</th>
                <th>Duration</th>
                <th>Files/s</th>
                <th>Images/s</th>
                <th>Chunks/s</th>
                <th>Peak VRAM / RAM</th>
                <th>Device</th>
              </tr>
            </thead>
            <tbody>
              {jobs.map((j) => (
                <tr key={j.id}>
                  <td className="mono">{j.id}</td>
                  <td><span className={`badge ${j.status === "completed" ? "badge-emerald" : j.status === "failed" ? "badge-danger" : "badge-warn"}`}>{j.status}</span></td>
                  <td className="mono">{j.indexed_files} / {j.skipped_files} / {j.failed_files}</td>
                  <td className="mono">{j.duration_sec}s</td>
                  <td className="mono">{j.files_per_sec}</td>
                  <td className="mono">{j.images_per_sec}</td>
                  <td className="mono">{j.chunks_per_sec}</td>
                  <td className="mono">{j.peak_vram_mb} MB / {j.peak_ram_mb} MB</td>
                  <td><span className="badge">{j.device_used}</span></td>
                </tr>
              ))}
              {jobs.length === 0 && (
                <tr><td colSpan={9} className="muted">No indexing jobs recorded yet.</td></tr>
              )}
            </tbody>
          </table>
        </div>
      </div>
    </div>
  );
};

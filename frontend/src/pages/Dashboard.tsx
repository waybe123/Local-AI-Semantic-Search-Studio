import React, { useState } from "react";
import { Cpu, Database, FolderPlus, Play, Search, Sparkles } from "lucide-react";
import { api, formatBytes, NavPage } from "../api/client";

interface DashboardProps {
  dashboard: any;
  onNavigate: (page: NavPage) => void;
  onReload: () => void;
}

export const Dashboard: React.FC<DashboardProps> = ({ dashboard, onNavigate, onReload }) => {
  const [busy, setBusy] = useState(false);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const hw = dashboard?.hardware;
  const summary = dashboard?.summary;
  const settings = dashboard?.settings;
  const collections = dashboard?.collections || [];
  const recentSearches = dashboard?.recent_searches || [];

  const handleSetupSample = async () => {
    setBusy(true);
    setStatusMsg("Generating synthetic sample collection (40 images + 24 docs)...");
    try {
      const res = await api.setupSampleCollection();
      await api.startIndexing(res.collection.id, "incremental");
      setStatusMsg("Sample collection created & indexing started! Check Index Monitor or Collections.");
      onReload();
    } catch (err: any) {
      setStatusMsg(`Notice: ${err.message}`);
    } finally {
      setBusy(false);
    }
  };

  const handleProfile = async (profile: string) => {
    setBusy(true);
    try {
      await api.applyProfile(profile);
      onReload();
    } finally {
      setBusy(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Local AI Semantic Search Studio</h1>
          <p className="page-subtitle">
            Private multimodal image &amp; document retrieval powered by local OpenCLIP, SigLIP, and FAISS.
          </p>
        </div>
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap" }}>
          <button className="btn" onClick={() => onNavigate("image-search")}>
            <Search size={15} />
            Image Search
          </button>
          <button className="btn btn-primary" onClick={handleSetupSample} disabled={busy}>
            <Sparkles size={15} />
            {busy ? "Preparing..." : "Load & Index Sample Dataset"}
          </button>
        </div>
      </div>

      {statusMsg && (
        <div className="emerald-banner" style={{ marginBottom: 16 }}>
          <Play size={16} color="#4ADE80" />
          <span>{statusMsg}</span>
        </div>
      )}

      <div className="kpi-grid">
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Collections</span>
            <FolderPlus size={15} color="#4ADE80" />
          </div>
          <div className="kpi-value">{summary?.collections_count ?? 0}</div>
          <div className="kpi-hint">Isolated local indexes</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Indexed Images</span>
            <Database size={15} color="#4ADE80" />
          </div>
          <div className="kpi-value">{summary?.total_images ?? 0}</div>
          <div className="kpi-hint">Multimodal vision vectors</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Indexed Documents</span>
            <Database size={15} color="#4ADE80" />
          </div>
          <div className="kpi-value">{summary?.total_documents ?? 0}</div>
          <div className="kpi-hint">Dense + BM25 chunks</div>
        </div>
        <div className="kpi-card">
          <div className="kpi-label">
            <span>Total Stored Vectors</span>
            <Cpu size={15} color="#4ADE80" />
          </div>
          <div className="kpi-value">{summary?.total_vectors ?? 0}</div>
          <div className="kpi-hint">{summary?.installed_models ?? 0} local model(s) ready</div>
        </div>
      </div>

      <div className="two-col" style={{ marginBottom: 20 }}>
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <h3 style={{ margin: 0, fontSize: 16 }}>Hardware &amp; VRAM Telemetry</h3>
            <span className={`badge ${hw?.cuda_available ? "badge-emerald" : "badge-warn"}`}>
              {hw?.cuda_available ? "CUDA Ready" : "CPU Fallback"}
            </span>
          </div>
          {hw ? (
            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, fontSize: 13 }}>
              <div className="card-elevated">
                <div className="muted" style={{ fontSize: 11 }}>GPU / Accelerator</div>
                <div style={{ fontWeight: 600, marginTop: 2 }}>{hw.gpu_name || "No CUDA GPU"}</div>
                <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                  VRAM: {Math.round(hw.vram_used_mb)} / {Math.round(hw.vram_total_mb)} MB
                </div>
              </div>
              <div className="card-elevated">
                <div className="muted" style={{ fontSize: 11 }}>CPU &amp; System Memory</div>
                <div style={{ fontWeight: 600, marginTop: 2 }}>{hw.cpu_name}</div>
                <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                  {hw.cpu_physical_cores}C/{hw.cpu_logical_threads}T · RAM {hw.ram_available_gb}/{hw.ram_total_gb} GB
                </div>
              </div>
              <div className="card-elevated">
                <div className="muted" style={{ fontSize: 11 }}>Recommended Setup</div>
                <div style={{ fontWeight: 600, marginTop: 2 }}>
                  {hw.recommended_device.toUpperCase()} · {hw.recommended_precision} · batch {hw.recommended_batch_size}
                </div>
                <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>
                  Model: {hw.recommended_multimodal_model}
                </div>
              </div>
              <div className="card-elevated">
                <div className="muted" style={{ fontSize: 11 }}>Disk &amp; Adaptive Profile</div>
                <div style={{ fontWeight: 600, marginTop: 2 }}>{hw.disk_free_gb} GB free</div>
                <div style={{ display: "flex", gap: 4, marginTop: 6, flexWrap: "wrap" }}>
                  {(["low_memory", "balanced", "high_throughput"] as const).map((p) => (
                    <button
                      key={p}
                      className={`btn btn-sm ${settings?.inference_profile === p ? "btn-primary" : ""}`}
                      onClick={() => handleProfile(p)}
                      disabled={busy}
                    >
                      {p.replace("_", " ")}
                    </button>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="muted">Detecting hardware...</div>
          )}
        </div>

        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
            <h3 style={{ margin: 0, fontSize: 16 }}>Recent Searches</h3>
            <button className="btn btn-sm" onClick={() => onNavigate("image-search")}>
              Open Search
            </button>
          </div>
          {recentSearches.length === 0 ? (
            <div className="muted" style={{ fontSize: 13 }}>
              No searches recorded yet. Index a collection or load the sample dataset to start searching.
            </div>
          ) : (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Type</th>
                    <th>Query</th>
                    <th>Hits</th>
                    <th>Latency</th>
                  </tr>
                </thead>
                <tbody>
                  {recentSearches.slice(0, 6).map((s: any) => (
                    <tr key={s.id}>
                      <td><span className="badge">{s.search_type}</span></td>
                      <td style={{ maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {s.query_text}
                      </td>
                      <td className="mono">{s.result_count}</td>
                      <td className="mono">{s.latency_ms} ms</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          )}
        </div>
      </div>

      <div className="card">
        <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
          <h3 style={{ margin: 0, fontSize: 16 }}>Collections Overview</h3>
          <button className="btn btn-sm" onClick={() => onNavigate("collections")}>
            Manage Collections
          </button>
        </div>
        {collections.length === 0 ? (
          <div className="muted" style={{ fontSize: 13 }}>
            No collections created yet. Create a collection and explicitly select folders or files to index.
          </div>
        ) : (
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Images</th>
                  <th>Documents</th>
                  <th>Vectors</th>
                  <th>Size</th>
                  <th>Models</th>
                </tr>
              </thead>
              <tbody>
                {collections.map((c: any) => (
                  <tr key={c.id}>
                    <td style={{ fontWeight: 600 }}>{c.name}</td>
                    <td>
                      <span className={`badge ${c.index_status === "ready" ? "badge-emerald" : c.reindex_required ? "badge-warn" : ""}`}>
                        {c.index_status}
                      </span>
                    </td>
                    <td className="mono">{c.image_count}</td>
                    <td className="mono">{c.document_count}</td>
                    <td className="mono">{c.total_vectors}</td>
                    <td className="mono">{formatBytes(c.total_bytes)}</td>
                    <td className="mono">{c.multimodal_model_id} / {c.text_model_id}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
};

import React, { useEffect, useState } from "react";
import { Save, ShieldCheck } from "lucide-react";
import { api } from "../api/client";

export const Settings: React.FC<{ onSaved: () => void }> = ({ onSaved }) => {
  const [settings, setSettings] = useState<any>(null);
  const [savedMsg, setSavedMsg] = useState<string | null>(null);

  useEffect(() => {
    api.getSettings().then(setSettings);
  }, []);

  if (!settings) return <div className="muted">Loading settings...</div>;

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    const res = await api.updateSettings(settings);
    setSettings(res);
    setSavedMsg("Settings persisted locally.");
    onSaved();
  };

  const applyProfile = async (p: string) => {
    const res = await api.applyProfile(p);
    setSettings(res);
    setSavedMsg(`Applied adaptive profile: ${p.replace("_", " ")}`);
    onSaved();
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Adaptive Inference &amp; Privacy Settings</h1>
          <p className="page-subtitle">
            Tune GPU/CPU execution, memory profiles, chunking, vector index backend, and export privacy defaults.
          </p>
        </div>
      </div>

      {savedMsg && <div className="emerald-banner" style={{ marginBottom: 16 }}>{savedMsg}</div>}

      <form className="card" onSubmit={handleSave}>
        <div style={{ display: "flex", gap: 8, marginBottom: 16, flexWrap: "wrap", alignItems: "center" }}>
          <span className="muted" style={{ fontSize: 13 }}>Quick Adaptive Profiles:</span>
          <button type="button" className={`btn btn-sm ${settings.inference_profile === "low_memory" ? "btn-primary" : ""}`} onClick={() => applyProfile("low_memory")}>Low Memory</button>
          <button type="button" className={`btn btn-sm ${settings.inference_profile === "balanced" ? "btn-primary" : ""}`} onClick={() => applyProfile("balanced")}>Balanced (6 GB RTX)</button>
          <button type="button" className={`btn btn-sm ${settings.inference_profile === "high_throughput" ? "btn-primary" : ""}`} onClick={() => applyProfile("high_throughput")}>High Throughput</button>
        </div>

        <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))", gap: 14 }}>
          <label style={{ fontSize: 12 }}>
            Execution Device
            <select className="select" style={{ width: "100%", marginTop: 4 }} value={settings.device_preference} onChange={(e) => setSettings({ ...settings, device_preference: e.target.value })}>
              <option value="auto">Auto (CUDA with CPU Fallback)</option>
              <option value="cuda">NVIDIA CUDA GPU</option>
              <option value="cpu">CPU Only</option>
            </select>
          </label>
          <label style={{ fontSize: 12 }}>
            Precision
            <select className="select" style={{ width: "100%", marginTop: 4 }} value={settings.precision} onChange={(e) => setSettings({ ...settings, precision: e.target.value })}>
              <option value="fp16">FP16 (Half Precision)</option>
              <option value="fp32">FP32 (Full Precision)</option>
            </select>
          </label>
          <label style={{ fontSize: 12 }}>
            Batch Size
            <input className="input" type="number" style={{ width: "100%", marginTop: 4 }} value={settings.batch_size} onChange={(e) => setSettings({ ...settings, batch_size: Number(e.target.value) })} />
          </label>
          <label style={{ fontSize: 12 }}>
            CPU Threads
            <input className="input" type="number" style={{ width: "100%", marginTop: 4 }} value={settings.cpu_threads} onChange={(e) => setSettings({ ...settings, cpu_threads: Number(e.target.value) })} />
          </label>
          <label style={{ fontSize: 12 }}>
            Document Chunk Size (chars)
            <input className="input" type="number" style={{ width: "100%", marginTop: 4 }} value={settings.chunk_size} onChange={(e) => setSettings({ ...settings, chunk_size: Number(e.target.value) })} />
          </label>
          <label style={{ fontSize: 12 }}>
            Chunk Overlap (chars)
            <input className="input" type="number" style={{ width: "100%", marginTop: 4 }} value={settings.chunk_overlap} onChange={(e) => setSettings({ ...settings, chunk_overlap: Number(e.target.value) })} />
          </label>
          <label style={{ fontSize: 12 }}>
            Vector Index Backend
            <select className="select" style={{ width: "100%", marginTop: 4 }} value={settings.vector_index_backend} onChange={(e) => setSettings({ ...settings, vector_index_backend: e.target.value })}>
              <option value="auto">Auto (Exact &lt;10k, HNSW &ge;10k)</option>
              <option value="faiss_flat">FAISS Exact FlatIP</option>
              <option value="faiss_hnsw">FAISS HNSW Approximate</option>
              <option value="numpy_flat">NumPy Exact Cosine</option>
            </select>
          </label>
          <label style={{ fontSize: 12 }}>
            Upload Size Limit (MB)
            <input className="input" type="number" style={{ width: "100%", marginTop: 4 }} value={settings.max_upload_mb} onChange={(e) => setSettings({ ...settings, max_upload_mb: Number(e.target.value) })} />
          </label>
        </div>

        <div style={{ display: "flex", gap: 20, marginTop: 16, flexWrap: "wrap" }}>
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
            <input type="checkbox" checked={settings.keep_model_in_memory} onChange={(e) => setSettings({ ...settings, keep_model_in_memory: e.target.checked })} />
            Keep active embedding models cached in memory
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 8, fontSize: 13 }}>
            <input type="checkbox" checked={settings.redact_paths_in_exports} onChange={(e) => setSettings({ ...settings, redact_paths_in_exports: e.target.checked })} />
            <ShieldCheck size={14} color="#4ADE80" /> Redact local file paths in exports by default
          </label>
        </div>

        <div style={{ marginTop: 18 }}>
          <button className="btn btn-primary" type="submit">
            <Save size={15} /> Save Settings
          </button>
        </div>
      </form>
    </div>
  );
};

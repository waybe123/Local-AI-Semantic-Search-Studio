import React, { useEffect, useState } from "react";
import { CheckCircle2, Download, FolderInput, ShieldCheck, Trash2 } from "lucide-react";
import { api } from "../api/client";

export const ModelLibrary: React.FC = () => {
  const [models, setModels] = useState<any[]>([]);
  const [verifyMap, setVerifyMap] = useState<Record<string, any>>({});
  const [importOpen, setImportOpen] = useState(false);
  const [impDir, setImpDir] = useState("");
  const [impId, setImpId] = useState("");
  const [impName, setImpName] = useState("");
  const [impDim, setImpDim] = useState(384);
  const [msg, setMsg] = useState<string | null>(null);

  const loadModels = async () => {
    setModels(await api.listModels());
  };

  useEffect(() => {
    loadModels();
    const timer = setInterval(loadModels, 2500);
    return () => clearInterval(timer);
  }, []);

  const handleDownload = async (id: string) => {
    setMsg(null);
    await api.downloadModel(id);
    await loadModels();
  };

  const handleVerify = async (id: string) => {
    const res = await api.verifyModel(id);
    setVerifyMap((prev) => ({ ...prev, [id]: res }));
  };

  const handleImport = async (e: React.FormEvent) => {
    e.preventDefault();
    setMsg(null);
    try {
      await api.importModel({
        source_dir: impDir,
        model_id: impId,
        display_name: impName,
        dimension: Number(impDim),
        modalities: ["text"],
        family: "sentence_transformers",
      });
      setImportOpen(false);
      setImpDir("");
      setImpId("");
      setImpName("");
      setMsg("Local safetensors model imported & verified.");
      await loadModels();
    } catch (err: any) {
      setMsg(`Import blocked: ${err.message}`);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Embedding Model Library</h1>
          <p className="page-subtitle">
            Manage open-weight multimodal and text embedding models locally with SHA-256 verification and safe safetensors import.
          </p>
        </div>
        <button className="btn" onClick={() => setImportOpen(!importOpen)}>
          <FolderInput size={15} />
          Import Local Model
        </button>
      </div>

      {msg && (
        <div className="emerald-banner" style={{ marginBottom: 16 }}>
          <span>{msg}</span>
        </div>
      )}

      {importOpen && (
        <form className="card" onSubmit={handleImport} style={{ marginBottom: 18 }}>
          <h3 style={{ margin: "0 0 10px", fontSize: 15 }}>Import Local SafeTensors / ONNX Model</h3>
          <div style={{ display: "grid", gridTemplateColumns: "2fr 1fr 1fr 100px auto", gap: 10 }}>
            <input className="input" placeholder="Local model folder path" value={impDir} onChange={(e) => setImpDir(e.target.value)} required />
            <input className="input" placeholder="Model ID (e.g. custom-e5)" value={impId} onChange={(e) => setImpId(e.target.value)} required />
            <input className="input" placeholder="Display Name" value={impName} onChange={(e) => setImpName(e.target.value)} required />
            <input className="input" type="number" value={impDim} onChange={(e) => setImpDim(Number(e.target.value))} required />
            <button className="btn btn-primary" type="submit">Import</button>
          </div>
        </form>
      )}

      <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(340px, 1fr))", gap: 16 }}>
        {models.map((m) => {
          const dl = m.download_state || {};
          const isBusy = dl.status === "downloading" || dl.status === "verifying";
          const ver = verifyMap[m.model_id];
          return (
            <div key={m.model_id} className="card" style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 8 }}>
                <div>
                  <div style={{ fontWeight: 700, fontSize: 15 }}>{m.display_name}</div>
                  <div className="mono muted" style={{ fontSize: 11 }}>{m.model_id} · {m.family}</div>
                </div>
                <span className={`badge ${m.installed ? "badge-emerald" : ""}`}>
                  {m.installed ? "Installed" : "Available"}
                </span>
              </div>

              <div className="muted" style={{ fontSize: 12, lineHeight: 1.45 }}>{m.description}</div>

              <div style={{ display: "flex", gap: 6, flexWrap: "wrap" }}>
                <span className="badge badge-emerald">{m.modalities.join(" + ")}</span>
                <span className="badge mono">{m.dimension}-dim</span>
                <span className="badge">{m.license}</span>
                <span className="badge">~{m.approx_size_mb} MB</span>
                <span className="badge">Min VRAM {m.min_vram_mb} MB</span>
              </div>

              <div className="muted" style={{ fontSize: 11 }}>
                Languages: {m.languages.join(", ")} {m.installed && `· Disk: ${m.disk_size_mb} MB`}
              </div>

              {isBusy && (
                <div>
                  <div className="progress-track">
                    <div className="progress-fill" style={{ width: `${Math.round((dl.progress || 0.1) * 100)}%` }} />
                  </div>
                  <div className="muted" style={{ fontSize: 11, marginTop: 4 }}>{dl.message}</div>
                </div>
              )}

              {ver && (
                <div className="muted mono" style={{ fontSize: 11, color: ver.valid ? "var(--accent-secondary)" : "#FCA5A5" }}>
                  {ver.valid ? <CheckCircle2 size={12} /> : null} {ver.reason} ({ver.checked_files} files)
                </div>
              )}

              <div style={{ display: "flex", gap: 8, marginTop: "auto", paddingTop: 6 }}>
                {!m.installed ? (
                  <button className="btn btn-primary btn-sm" style={{ flex: 1 }} onClick={() => handleDownload(m.model_id)} disabled={isBusy}>
                    <Download size={13} />
                    {isBusy ? "Downloading..." : "Download Weights"}
                  </button>
                ) : (
                  <>
                    <button className="btn btn-sm" style={{ flex: 1 }} onClick={() => handleVerify(m.model_id)}>
                      <ShieldCheck size={13} />
                      Verify SHA-256
                    </button>
                    <button
                      className="btn btn-danger btn-sm"
                      onClick={async () => {
                        await api.removeModel(m.model_id);
                        await loadModels();
                      }}
                    >
                      <Trash2 size={13} />
                    </button>
                  </>
                )}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
};

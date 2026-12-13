import React, { useEffect, useState } from "react";
import { AlertTriangle, CheckCircle2, FilePlus, FolderPlus, Play, RefreshCw, ShieldCheck, Trash2 } from "lucide-react";
import { api, formatBytes } from "../api/client";

interface CollectionsProps {
  onChanged: () => void;
}

export const Collections: React.FC<CollectionsProps> = ({ onChanged }) => {
  const [collections, setCollections] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [selectedId, setSelectedId] = useState<string>("");
  const [detail, setDetail] = useState<any>(null);
  const [validation, setValidation] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  // Create form
  const [newName, setNewName] = useState("");
  const [newDesc, setNewDesc] = useState("");
  const [newModality, setNewModality] = useState<"mixed" | "image" | "document">("mixed");
  const [newMmModel, setNewMmModel] = useState("openclip-vit-b-32");
  const [newTxtModel, setNewTxtModel] = useState("all-minilm-l6-v2");
  const [sourcePath, setSourcePath] = useState("");

  const loadAll = async () => {
    const [cols, mods] = await Promise.all([api.listCollections(), api.listModels()]);
    setCollections(cols);
    setModels(mods);
    if (!selectedId && cols.length > 0) {
      setSelectedId(cols[0].id);
    } else if (selectedId && !cols.some((c: any) => c.id === selectedId)) {
      setSelectedId(cols[0]?.id || "");
    }
  };

  useEffect(() => {
    loadAll();
  }, []);

  useEffect(() => {
    if (!selectedId) {
      setDetail(null);
      return;
    }
    api.getCollection(selectedId).then(setDetail).catch((e) => setError(e.message));
    setValidation(null);
  }, [selectedId]);

  const handleCreate = async (e: React.FormEvent) => {
    e.preventDefault();
    setError(null);
    try {
      const created = await api.createCollection({
        name: newName,
        description: newDesc,
        modality: newModality,
        multimodal_model_id: newMmModel,
        text_model_id: newTxtModel,
      });
      setNewName("");
      setNewDesc("");
      setSelectedId(created.id);
      await loadAll();
      onChanged();
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleBrowseFolder = async () => {
    const res = await api.browseFolder();
    if (res.path && selectedId) {
      try {
        await api.addSource(selectedId, res.path, "folder");
        setDetail(await api.getCollection(selectedId));
      } catch (err: any) {
        setError(err.message);
      }
    }
  };

  const handleBrowseFiles = async () => {
    const res = await api.browseFiles();
    if (res.paths.length > 0 && selectedId) {
      try {
        for (const p of res.paths) {
          await api.addSource(selectedId, p, "file");
        }
        setDetail(await api.getCollection(selectedId));
      } catch (err: any) {
        setError(err.message);
      }
    }
  };

  const handleAddManualSource = async () => {
    if (!selectedId || !sourcePath.trim()) return;
    setError(null);
    try {
      await api.addSource(selectedId, sourcePath.trim(), "folder");
      setSourcePath("");
      setDetail(await api.getCollection(selectedId));
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleIndex = async (mode: "incremental" | "reindex" | "retry_failed") => {
    if (!selectedId) return;
    setError(null);
    try {
      await api.startIndexing(selectedId, mode);
      setTimeout(async () => {
        await loadAll();
        setDetail(await api.getCollection(selectedId));
        onChanged();
      }, 600);
    } catch (err: any) {
      setError(err.message);
    }
  };

  const handleDeleteCollection = async () => {
    if (!selectedId) return;
    await api.deleteCollection(selectedId);
    setSelectedId("");
    await loadAll();
    onChanged();
  };

  const handleModelChange = async (mmId: string, txtId: string) => {
    if (!selectedId) return;
    const updated = await api.updateCollectionModels(selectedId, {
      multimodal_model_id: mmId,
      text_model_id: txtId,
    });
    setDetail({ ...detail, ...updated });
    await loadAll();
  };

  const mmModels = models.filter((m) => m.modalities.includes("image"));
  const txtModels = models.filter((m) => m.modalities.includes("text") && !m.modalities.includes("image"));

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Collection Manager</h1>
          <p className="page-subtitle">
            Create isolated collections from explicitly selected folders or files. Deleting an index never modifies original files.
          </p>
        </div>
      </div>

      {error && (
        <div className="alert-banner" style={{ marginBottom: 16 }}>
          <AlertTriangle size={16} />
          <span>{error}</span>
        </div>
      )}

      <div className="two-col" style={{ alignItems: "start" }}>
        {/* Left: Create + Collection List */}
        <div style={{ display: "flex", flexDirection: "column", gap: 16 }}>
          <form className="card" onSubmit={handleCreate}>
            <h3 style={{ margin: "0 0 12px", fontSize: 15 }}>Create New Collection</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 10 }}>
              <input
                className="input"
                placeholder="Collection name (e.g., Product Images, Research Papers)"
                value={newName}
                onChange={(e) => setNewName(e.target.value)}
                required
              />
              <input
                className="input"
                placeholder="Description (optional)"
                value={newDesc}
                onChange={(e) => setNewDesc(e.target.value)}
              />
              <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr 1fr", gap: 8 }}>
                <select className="select" value={newModality} onChange={(e) => setNewModality(e.target.value as any)}>
                  <option value="mixed">Images + Docs</option>
                  <option value="image">Images Only</option>
                  <option value="document">Docs Only</option>
                </select>
                <select className="select" value={newMmModel} onChange={(e) => setNewMmModel(e.target.value)}>
                  {mmModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>{m.display_name}</option>
                  ))}
                </select>
                <select className="select" value={newTxtModel} onChange={(e) => setNewTxtModel(e.target.value)}>
                  {txtModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>{m.display_name}</option>
                  ))}
                </select>
              </div>
              <button className="btn btn-primary" type="submit">
                <FolderPlus size={15} />
                Create Collection
              </button>
            </div>
          </form>

          <div className="card">
            <h3 style={{ margin: "0 0 12px", fontSize: 15 }}>Your Collections ({collections.length})</h3>
            <div style={{ display: "flex", flexDirection: "column", gap: 8 }}>
              {collections.map((c) => (
                <button
                  key={c.id}
                  onClick={() => setSelectedId(c.id)}
                  className="card-elevated"
                  style={{
                    textAlign: "left",
                    cursor: "pointer",
                    borderColor: selectedId === c.id ? "var(--accent-primary)" : "var(--border-subtle)",
                    background: selectedId === c.id ? "var(--bg-hover)" : "var(--bg-elevated)",
                  }}
                >
                  <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
                    <span style={{ fontWeight: 600, color: "var(--text-primary)" }}>{c.name}</span>
                    <span className={`badge ${c.index_status === "ready" ? "badge-emerald" : c.reindex_required ? "badge-warn" : ""}`}>
                      {c.index_status}
                    </span>
                  </div>
                  <div className="muted" style={{ fontSize: 12, marginTop: 4 }}>
                    {c.image_count} images · {c.document_count} docs · {c.total_vectors} vectors
                  </div>
                </button>
              ))}
              {collections.length === 0 && <div className="muted" style={{ fontSize: 13 }}>No collections yet.</div>}
            </div>
          </div>
        </div>

        {/* Right: Selected Collection Details */}
        {detail && (
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "flex-start", gap: 12, marginBottom: 14 }}>
              <div>
                <h2 style={{ margin: 0, fontSize: 19 }}>{detail.name}</h2>
                <div className="muted" style={{ fontSize: 12, marginTop: 3 }}>
                  {detail.description || "Isolated multimodal collection"} · Index size: {formatBytes(detail.index_meta?.total_index_bytes || 0)}
                </div>
              </div>
              <button className="btn btn-danger btn-sm" onClick={handleDeleteCollection}>
                <Trash2 size={13} />
                Delete Index
              </button>
            </div>

            {detail.reindex_required === 1 && (
              <div className="alert-banner" style={{ marginBottom: 14 }}>
                <AlertTriangle size={16} />
                <span>
                  Re-indexing required: {detail.reindex_reason || "Embedding model changed. Re-index to avoid mixing incompatible vectors."}
                </span>
              </div>
            )}

            <div style={{ display: "grid", gridTemplateColumns: "1fr 1fr", gap: 10, marginBottom: 14 }}>
              <div>
                <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>Multimodal Vision Model</div>
                <select
                  className="select"
                  style={{ width: "100%" }}
                  value={detail.multimodal_model_id}
                  onChange={(e) => handleModelChange(e.target.value, detail.text_model_id)}
                >
                  {mmModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>{m.display_name} ({m.dimension}d)</option>
                  ))}
                </select>
              </div>
              <div>
                <div className="muted" style={{ fontSize: 11, marginBottom: 4 }}>Document Text Model</div>
                <select
                  className="select"
                  style={{ width: "100%" }}
                  value={detail.text_model_id}
                  onChange={(e) => handleModelChange(detail.multimodal_model_id, e.target.value)}
                >
                  {txtModels.map((m) => (
                    <option key={m.model_id} value={m.model_id}>{m.display_name} ({m.dimension}d)</option>
                  ))}
                </select>
              </div>
            </div>

            <div className="card-elevated" style={{ marginBottom: 14 }}>
              <div style={{ fontWeight: 600, fontSize: 13, marginBottom: 8 }}>Selected Sources (User-Approved Only)</div>
              <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 10 }}>
                <button className="btn btn-sm" onClick={handleBrowseFolder}>
                  <FolderPlus size={13} />
                  Browse Folder
                </button>
                <button className="btn btn-sm" onClick={handleBrowseFiles}>
                  <FilePlus size={13} />
                  Browse Files
                </button>
                <input
                  className="input"
                  style={{ flex: 1, minWidth: 180 }}
                  placeholder="Or paste folder / file path..."
                  value={sourcePath}
                  onChange={(e) => setSourcePath(e.target.value)}
                />
                <button className="btn btn-sm btn-primary" onClick={handleAddManualSource}>Add Path</button>
              </div>
              {(detail.sources || []).map((s: any) => (
                <div key={s.id} style={{ display: "flex", justifyContent: "space-between", alignItems: "center", padding: "6px 0", borderTop: "1px solid var(--border-subtle)" }}>
                  <span className="mono" style={{ fontSize: 12, wordBreak: "break-all" }}>[{s.source_type}] {s.source_path}</span>
                  <button
                    className="btn btn-sm"
                    onClick={async () => {
                      await api.removeSource(detail.id, s.id);
                      setDetail(await api.getCollection(detail.id));
                    }}
                  >
                    Remove
                  </button>
                </div>
              ))}
              {(detail.sources || []).length === 0 && (
                <div className="muted" style={{ fontSize: 12 }}>No folders or files added yet.</div>
              )}
            </div>

            <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginBottom: 14 }}>
              <button className="btn btn-primary" onClick={() => handleIndex("incremental")}>
                <Play size={14} />
                Incremental Index
              </button>
              <button className="btn" onClick={() => handleIndex("reindex")}>
                <RefreshCw size={14} />
                Full Re-Index
              </button>
              <button
                className="btn"
                onClick={async () => setValidation(await api.validateCollection(detail.id))}
              >
                <ShieldCheck size={14} />
                Validate Consistency
              </button>
            </div>

            {validation && (
              <div className="emerald-banner" style={{ marginBottom: 14 }}>
                <CheckCircle2 size={16} color="#4ADE80" />
                <span className="mono">
                  Images: {validation.images.consistent ? "OK" : validation.images.issues.join(", ")} ({validation.images.vector_count} vecs) |
                  Docs: {validation.documents.consistent ? "OK" : validation.documents.issues.join(", ")} ({validation.documents.vector_count} vecs)
                </span>
              </div>
            )}

            <h4 style={{ margin: "12px 0 8px", fontSize: 13 }}>Indexed Files ({(detail.files || []).length})</h4>
            <div className="table-wrap" style={{ maxHeight: 280, overflowY: "auto" }}>
              <table className="data-table">
                <thead>
                  <tr>
                    <th>File</th>
                    <th>Type</th>
                    <th>Status</th>
                    <th>Size</th>
                    <th>Action</th>
                  </tr>
                </thead>
                <tbody>
                  {(detail.files || []).slice(0, 100).map((f: any) => (
                    <tr key={f.id}>
                      <td title={f.file_path} style={{ maxWidth: 220, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>
                        {f.file_name}
                      </td>
                      <td><span className="badge">{f.modality}</span></td>
                      <td>
                        <span className={`badge ${f.status === "indexed" ? "badge-emerald" : "badge-danger"}`}>
                          {f.status}
                        </span>
                      </td>
                      <td className="mono">{formatBytes(f.file_size)}</td>
                      <td>
                        <button
                          className="btn btn-sm"
                          onClick={async () => {
                            await api.removeIndexedFile(detail.id, f.id);
                            setDetail(await api.getCollection(detail.id));
                            onChanged();
                          }}
                        >
                          Unindex
                        </button>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </div>
    </div>
  );
};

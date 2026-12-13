import React, { useEffect, useState } from "react";
import { FolderOpen, Image as ImageIcon, Upload } from "lucide-react";
import { api, formatBytes } from "../api/client";
import { ImageCard } from "../components/ImageCard";

export const SimilarImageSearch: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [collectionId, setCollectionId] = useState("");
  const [refFile, setRefFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  const [topK, setTopK] = useState(12);
  const [minScore, setMinScore] = useState(0.5);
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<any>(null);
  const [compareItem, setCompareItem] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listCollections().then((cols) => {
      setCollections(cols);
      const ready = cols.find((c: any) => c.image_vector_count > 0) || cols[0];
      if (ready) setCollectionId(ready.id);
    });
  }, []);

  const handleFilePick = (file: File | null) => {
    setRefFile(file);
    if (previewUrl) URL.revokeObjectURL(previewUrl);
    setPreviewUrl(file ? URL.createObjectURL(file) : null);
  };

  const runSearch = async () => {
    if (!refFile || !collectionId) return;
    setLoading(true);
    setError(null);
    try {
      const fd = new FormData();
      fd.append("collection_id", collectionId);
      fd.append("top_k", String(topK));
      fd.append("min_score", String(minScore));
      fd.append("file", refFile);
      const res = await api.searchImageToImage(fd);
      setResponse(res);
      if (res.results?.length > 0) setCompareItem(res.results[0]);
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Image-to-Image Visual Similarity</h1>
          <p className="page-subtitle">
            Upload a reference image to find visually similar images using real multimodal vision embeddings.
          </p>
        </div>
      </div>

      <div className="search-hero">
        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "center" }}>
          <label className="btn" style={{ cursor: "pointer" }}>
            <Upload size={15} />
            Choose Reference Image
            <input
              type="file"
              accept=".jpg,.jpeg,.png,.webp,.bmp"
              style={{ display: "none" }}
              onChange={(e) => handleFilePick(e.target.files?.[0] || null)}
            />
          </label>
          <select className="select" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.image_count} imgs)</option>
            ))}
          </select>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
            Top-K:
            <input className="input" type="number" style={{ width: 64 }} value={topK} min={1} max={100} onChange={(e) => setTopK(Number(e.target.value))} />
          </label>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
            Min Cosine ({minScore.toFixed(2)}):
            <input type="range" min={0} max={0.95} step={0.02} value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} />
          </label>
          <button className="btn btn-primary" onClick={runSearch} disabled={!refFile || !collectionId || loading}>
            <ImageIcon size={15} />
            {loading ? "Comparing..." : "Find Similar Images"}
          </button>
        </div>
      </div>

      {error && <div className="alert-banner" style={{ marginBottom: 16 }}>{error}</div>}

      {(previewUrl || compareItem) && (
        <div className="card" style={{ marginBottom: 18 }}>
          <h3 style={{ margin: "0 0 12px", fontSize: 15 }}>Side-by-Side Comparison</h3>
          <div className="two-col">
            <div className="card-elevated">
              <div className="muted" style={{ fontSize: 11, marginBottom: 6 }}>Reference Query Image</div>
              {previewUrl && (
                <img src={previewUrl} alt="Reference" style={{ width: "100%", maxHeight: 240, objectFit: "contain", borderRadius: 8, background: "var(--bg-canvas)" }} />
              )}
              <div className="mono" style={{ fontSize: 12, marginTop: 8 }}>{refFile?.name}</div>
            </div>
            {compareItem && (
              <div className="card-elevated">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 6 }}>
                  <span className="muted" style={{ fontSize: 11 }}>Selected Match</span>
                  <span className="badge badge-emerald mono">cos {compareItem.similarity_score.toFixed(4)}</span>
                </div>
                <img src={compareItem.thumbnail_url} alt={compareItem.file_name} style={{ width: "100%", maxHeight: 240, objectFit: "contain", borderRadius: 8, background: "var(--bg-canvas)" }} />
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginTop: 8 }}>
                  <div className="mono" style={{ fontSize: 12 }}>
                    {compareItem.file_name} ({compareItem.width}×{compareItem.height}, {formatBytes(compareItem.file_size)})
                  </div>
                  <button className="btn btn-sm" onClick={() => api.revealFile(compareItem.file_id)}>
                    <FolderOpen size={12} /> Open Location
                  </button>
                </div>
              </div>
            )}
          </div>
        </div>
      )}

      {response?.results && (
        <div>
          <div style={{ marginBottom: 12, display: "flex", gap: 10 }}>
            <span className="badge badge-emerald">{response.results.length} visual matches</span>
            <span className="badge mono">{response.latency_ms} ms ({response.device})</span>
          </div>
          <div className="image-grid">
            {response.results.map((item: any) => (
              <div key={item.file_id} onClick={() => setCompareItem(item)} style={{ cursor: "pointer" }}>
                <ImageCard item={item} />
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

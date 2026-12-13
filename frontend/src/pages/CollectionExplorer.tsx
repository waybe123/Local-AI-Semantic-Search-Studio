import React, { useEffect, useState } from "react";
import { Filter, Info, Sparkles } from "lucide-react";
import { api, formatBytes } from "../api/client";
import { ImageCard } from "../components/ImageCard";

export const CollectionExplorer: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [collectionId, setCollectionId] = useState("");
  const [extension, setExtension] = useState("");
  const [minWidth, setMinWidth] = useState(0);
  const [data, setData] = useState<any>(null);
  const [selectedItem, setSelectedItem] = useState<any>(null);
  const [suggestions, setSuggestions] = useState<any[]>([]);

  useEffect(() => {
    api.listCollections().then((cols) => {
      setCollections(cols);
      const ready = cols.find((c: any) => c.image_count > 0) || cols[0];
      if (ready) setCollectionId(ready.id);
    });
  }, []);

  const loadExplorer = async (cid: string) => {
    if (!cid) return;
    const params = new URLSearchParams();
    if (extension) params.set("extension", extension);
    if (minWidth > 0) params.set("min_width", String(minWidth));
    const res = await api.exploreCollection(cid, params);
    setData(res);
  };

  useEffect(() => {
    if (collectionId) loadExplorer(collectionId);
  }, [collectionId, extension, minWidth]);

  const inspectItem = async (item: any) => {
    setSelectedItem(item);
    const sims = await api.getSimilarSuggestions(collectionId, item.file_id);
    setSuggestions(sims);
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Visual Collection Explorer</h1>
          <p className="page-subtitle">
            Browse visual embeddings, filter by file type or resolution, inspect nearest neighbors, and view 2D PCA projections.
          </p>
        </div>
        <div style={{ display: "flex", gap: 8, alignItems: "center" }}>
          <Filter size={15} color="#4ADE80" />
          <select className="select" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>{c.name}</option>
            ))}
          </select>
          <select className="select" value={extension} onChange={(e) => setExtension(e.target.value)}>
            <option value="">All Formats</option>
            <option value="png">PNG</option>
            <option value="jpg">JPG</option>
            <option value="webp">WEBP</option>
            <option value="bmp">BMP</option>
          </select>
          <input
            className="input"
            type="number"
            style={{ width: 95 }}
            placeholder="Min W"
            value={minWidth}
            onChange={(e) => setMinWidth(Number(e.target.value))}
          />
        </div>
      </div>

      {data && (
        <div className="two-col" style={{ marginBottom: 20, alignItems: "start" }}>
          {/* 2D PCA Embedding Map */}
          <div className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
              <h3 style={{ margin: 0, fontSize: 15 }}>2D PCA Embedding Projection ({data.pca_sample_count} samples)</h3>
              <span className="badge mono">
                Var: {((data.pca_explained_variance_ratio?.[0] || 0) * 100).toFixed(1)}% / {((data.pca_explained_variance_ratio?.[1] || 0) * 100).toFixed(1)}%
              </span>
            </div>
            <svg viewBox="-115 -115 230 230" style={{ width: "100%", height: 280, background: "var(--bg-canvas)", borderRadius: 10, border: "1px solid var(--border-subtle)" }}>
              <line x1="-110" y1="0" x2="110" y2="0" stroke="#294536" strokeDasharray="3 3" strokeWidth="0.7" />
              <line x1="0" y1="-110" x2="0" y2="110" stroke="#294536" strokeDasharray="3 3" strokeWidth="0.7" />
              {(data.pca_points || []).map((pt: any) => {
                const isSelected = selectedItem?.file_id === pt.file_id;
                return (
                  <g key={pt.file_id} style={{ cursor: "pointer" }} onClick={() => {
                    const found = data.items.find((x: any) => x.file_id === pt.file_id);
                    if (found) inspectItem(found);
                  }}>
                    <circle
                      cx={pt.x * 95}
                      cy={-pt.y * 95}
                      r={isSelected ? 6 : 4}
                      fill={isSelected ? "#F0FDF4" : "#22C55E"}
                      stroke={isSelected ? "#4ADE80" : "#0D1410"}
                      strokeWidth={isSelected ? 2 : 1}
                    >
                      <title>{pt.file_name}</title>
                    </circle>
                  </g>
                );
              })}
            </svg>
            <div className="muted" style={{ fontSize: 11, marginTop: 8, display: "flex", gap: 6, alignItems: "flex-start" }}>
              <Info size={13} style={{ flexShrink: 0, marginTop: 2 }} />
              <span>{data.pca_disclaimer}</span>
            </div>
          </div>

          {/* Selected Image & Similar Suggestions */}
          <div className="card">
            <h3 style={{ margin: "0 0 10px", fontSize: 15 }}>
              <Sparkles size={14} color="#4ADE80" /> Selected Image &amp; Similar Suggestions
            </h3>
            {selectedItem ? (
              <div>
                <div style={{ display: "flex", gap: 12, marginBottom: 12 }}>
                  <img src={selectedItem.thumbnail_url} alt={selectedItem.file_name} style={{ width: 110, height: 84, objectFit: "cover", borderRadius: 8 }} />
                  <div style={{ fontSize: 12 }}>
                    <div style={{ fontWeight: 700, fontSize: 14 }}>{selectedItem.file_name}</div>
                    <div className="muted">{selectedItem.width}×{selectedItem.height} · {formatBytes(selectedItem.file_size)}</div>
                    <div className="mono muted" style={{ fontSize: 11, marginTop: 4 }}>pHash: {selectedItem.phash}</div>
                  </div>
                </div>
                <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(110px, 1fr))", gap: 8 }}>
                  {suggestions.map((s) => (
                    <div key={s.file_id} className="card-elevated" style={{ padding: 6 }}>
                      <img src={s.thumbnail_url} alt={s.file_name} style={{ width: "100%", height: 70, objectFit: "cover", borderRadius: 6 }} />
                      <div className="mono" style={{ fontSize: 10, color: "var(--accent-secondary)", marginTop: 4 }}>
                        cos {s.similarity_score.toFixed(3)}
                      </div>
                      <div style={{ fontSize: 11, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{s.file_name}</div>
                    </div>
                  ))}
                </div>
              </div>
            ) : (
              <div className="muted" style={{ fontSize: 13 }}>
                Click any PCA point or image card below to inspect metadata and nearest neighbors.
              </div>
            )}
          </div>
        </div>
      )}

      {data && (
        <div className="image-grid">
          {data.items.map((item: any) => (
            <ImageCard key={item.file_id} item={item} onInspectSimilar={inspectItem} />
          ))}
        </div>
      )}
    </div>
  );
};

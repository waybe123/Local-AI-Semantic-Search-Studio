import React, { useEffect, useState } from "react";
import { Clock, Search, SlidersHorizontal, XCircle } from "lucide-react";
import { api } from "../api/client";
import { ImageCard } from "../components/ImageCard";

const SAMPLE_QUERIES = [
  "A red sports car on a mountain road",
  "Modern architecture with glass windows",
  "A sunset over the ocean",
  "A forest covered in snow",
  "An airplane flying above clouds",
];

interface Props {
  onPickSimilar?: (item: any) => void;
}

export const SemanticImageSearch: React.FC<Props> = ({ onPickSimilar }) => {
  const [collections, setCollections] = useState<any[]>([]);
  const [collectionId, setCollectionId] = useState("");
  const [query, setQuery] = useState("A red sports car on a mountain road");
  const [topK, setTopK] = useState(18);
  const [minScore, setMinScore] = useState(0.0);
  const [extFilter, setExtFilter] = useState("");
  const [minWidth, setMinWidth] = useState(0);
  const [loading, setLoading] = useState(false);
  const [activeSearchId, setActiveSearchId] = useState<string | null>(null);
  const [response, setResponse] = useState<any>(null);
  const [history, setHistory] = useState<any[]>([]);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listCollections().then((cols) => {
      setCollections(cols);
      const ready = cols.find((c: any) => c.image_vector_count > 0) || cols[0];
      if (ready) setCollectionId(ready.id);
    });
    api.getSearchHistory(12).then((h) => setHistory(h.filter((x: any) => x.search_type === "text_to_image")));
  }, []);

  const runSearch = async (overrideQuery?: string) => {
    const q = (overrideQuery ?? query).trim();
    if (!collectionId || !q) return;
    const sid = `s-${Date.now()}`;
    setActiveSearchId(sid);
    setLoading(true);
    setError(null);
    try {
      const res = await api.searchTextToImage({
        collection_id: collectionId,
        query: q,
        top_k: topK,
        min_score: minScore,
        extensions: extFilter ? [extFilter] : null,
        min_width: minWidth,
        search_id: sid,
      });
      setResponse(res);
      api.getSearchHistory(12).then((h) => setHistory(h.filter((x: any) => x.search_type === "text_to_image")));
    } catch (err: any) {
      setError(err.message);
    } finally {
      setLoading(false);
      setActiveSearchId(null);
    }
  };

  const handleCancel = async () => {
    if (activeSearchId) {
      await api.cancelSearch(activeSearchId);
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Semantic Text-to-Image Search</h1>
          <p className="page-subtitle">
            Search your visual collections in natural language using aligned multimodal embeddings. Scores reflect cosine similarity, not accuracy percentages.
          </p>
        </div>
      </div>

      <div className="search-hero">
        <div className="search-bar-row">
          <div className="search-input-wrap">
            <Search size={18} />
            <input
              className="search-input"
              placeholder="Describe the image you are looking for (e.g., A sunset over the ocean)..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && runSearch()}
            />
          </div>
          <select className="select" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.image_count} imgs)</option>
            ))}
          </select>
          {loading ? (
            <button className="btn btn-danger" onClick={handleCancel}>
              <XCircle size={15} />
              Cancel
            </button>
          ) : (
            <button className="btn btn-primary" onClick={() => runSearch()} disabled={!collectionId}>
              <Search size={15} />
              Search Images
            </button>
          )}
        </div>

        <div style={{ display: "flex", gap: 8, flexWrap: "wrap", marginTop: 12 }}>
          {SAMPLE_QUERIES.map((sq) => (
            <button
              key={sq}
              className="btn btn-sm"
              onClick={() => {
                setQuery(sq);
                runSearch(sq);
              }}
            >
              {sq}
            </button>
          ))}
        </div>

        <div style={{ display: "flex", gap: 16, flexWrap: "wrap", alignItems: "center", marginTop: 14, paddingTop: 12, borderTop: "1px solid var(--border-subtle)", fontSize: 12 }}>
          <span style={{ display: "inline-flex", alignItems: "center", gap: 6, color: "var(--accent-secondary)", fontWeight: 600 }}>
            <SlidersHorizontal size={13} /> Filters:
          </span>
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Top-K:
            <input className="input" type="number" style={{ width: 68 }} value={topK} min={1} max={100} onChange={(e) => setTopK(Number(e.target.value))} />
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 8 }}>
            Min Cosine Threshold ({minScore.toFixed(2)}):
            <input type="range" min={-0.2} max={0.6} step={0.02} value={minScore} onChange={(e) => setMinScore(Number(e.target.value))} />
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Format:
            <select className="select" value={extFilter} onChange={(e) => setExtFilter(e.target.value)}>
              <option value="">All</option>
              <option value="png">PNG</option>
              <option value="jpg">JPG</option>
              <option value="webp">WEBP</option>
            </select>
          </label>
          <label style={{ display: "flex", alignItems: "center", gap: 6 }}>
            Min Width:
            <input className="input" type="number" style={{ width: 78 }} value={minWidth} min={0} onChange={(e) => setMinWidth(Number(e.target.value))} />
          </label>
        </div>
      </div>

      {error && <div className="alert-banner" style={{ marginBottom: 16 }}>{error}</div>}

      {response && (
        <div style={{ marginBottom: 14, display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <span className="badge badge-emerald">{response.results.length} matches</span>
          <span className="badge mono">Total: {response.latency_ms} ms</span>
          <span className="badge mono">Model: {response.model_id} ({response.device})</span>
          <span className="badge mono">Index: {response.vector_backend}</span>
        </div>
      )}

      {response?.results?.length > 0 ? (
        <div className="image-grid">
          {response.results.map((item: any) => (
            <ImageCard key={item.file_id} item={item} onInspectSimilar={onPickSimilar} />
          ))}
        </div>
      ) : response ? (
        <div className="card muted">No matching images above the current similarity threshold.</div>
      ) : null}

      {history.length > 0 && (
        <div className="card" style={{ marginTop: 22 }}>
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 10, fontSize: 14, fontWeight: 600 }}>
            <Clock size={14} color="#4ADE80" />
            Recent Image Queries
          </div>
          <div style={{ display: "flex", gap: 8, flexWrap: "wrap" }}>
            {history.slice(0, 8).map((h) => (
              <button key={h.id} className="btn btn-sm" onClick={() => { setQuery(h.query_text); runSearch(h.query_text); }}>
                {h.query_text} <span className="mono muted">({h.latency_ms}ms)</span>
              </button>
            ))}
          </div>
        </div>
      )}
    </div>
  );
};

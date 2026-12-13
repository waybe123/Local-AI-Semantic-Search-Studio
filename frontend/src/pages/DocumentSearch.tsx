import React, { useEffect, useState } from "react";
import { FileSearch, FolderOpen, Search } from "lucide-react";
import { api } from "../api/client";

export const DocumentSearch: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [collectionId, setCollectionId] = useState("");
  const [query, setQuery] = useState("How does Reciprocal Rank Fusion combine dense and BM25 rankings?");
  const [mode, setMode] = useState<"hybrid" | "semantic" | "bm25">("hybrid");
  const [topK, setTopK] = useState(10);
  const [loading, setLoading] = useState(false);
  const [response, setResponse] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.listCollections().then((cols) => {
      setCollections(cols);
      const ready = cols.find((c: any) => c.document_chunk_count > 0) || cols[0];
      if (ready) setCollectionId(ready.id);
    });
  }, []);

  const runSearch = async () => {
    if (!collectionId || !query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const res = await api.searchDocuments({
        collection_id: collectionId,
        query: query.trim(),
        mode,
        top_k: topK,
      });
      setResponse(res);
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
          <h1 className="page-title">Semantic Document Search</h1>
          <p className="page-subtitle">
            Retrieve exact document sections using Dense Semantic Embeddings, BM25 Keyword Scoring, or Hybrid Reciprocal Rank Fusion (RRF).
          </p>
        </div>
      </div>

      <div className="search-hero">
        <div className="search-bar-row">
          <div className="search-input-wrap">
            <FileSearch size={18} />
            <input
              className="search-input"
              placeholder="Ask a natural language query across TXT, Markdown, PDF, and DOCX documents..."
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              onKeyDown={(e) => e.key === "Enter" && runSearch()}
            />
          </div>
          <select className="select" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.document_count} docs)</option>
            ))}
          </select>
          <select className="select" value={mode} onChange={(e) => setMode(e.target.value as any)}>
            <option value="hybrid">Hybrid (Dense + BM25 RRF)</option>
            <option value="semantic">Dense Semantic Only</option>
            <option value="bm25">BM25 Keyword Only</option>
          </select>
          <input className="input" type="number" style={{ width: 66 }} value={topK} min={1} max={50} onChange={(e) => setTopK(Number(e.target.value))} />
          <button className="btn btn-primary" onClick={runSearch} disabled={!collectionId || loading}>
            <Search size={15} />
            {loading ? "Searching..." : "Search Docs"}
          </button>
        </div>
      </div>

      {error && <div className="alert-banner" style={{ marginBottom: 16 }}>{error}</div>}

      {response && (
        <div style={{ marginBottom: 14, display: "flex", gap: 10, flexWrap: "wrap" }}>
          <span className="badge badge-emerald">{response.results.length} excerpts</span>
          <span className="badge mono">Mode: {response.mode}</span>
          <span className="badge mono">Latency: {response.latency_ms} ms</span>
          <span className="badge mono">Model: {response.model_id}</span>
        </div>
      )}

      <div style={{ display: "flex", flexDirection: "column", gap: 12 }}>
        {(response?.results || []).map((r: any, idx: number) => (
          <div key={r.chunk_id} className="card">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, marginBottom: 8 }}>
              <div style={{ display: "flex", alignItems: "center", gap: 8, flexWrap: "wrap" }}>
                <span className="badge badge-emerald mono">#{idx + 1}</span>
                <span style={{ fontWeight: 700, fontSize: 15 }}>{r.file_name}</span>
                {r.page_number && <span className="badge">Page {r.page_number}</span>}
                <span className="badge mono">Score: {r.score}</span>
                {r.dense_rank && <span className="badge mono">Dense #{r.dense_rank} ({r.dense_score})</span>}
                {r.bm25_rank && <span className="badge mono">BM25 #{r.bm25_rank} ({r.bm25_score})</span>}
              </div>
              <button className="btn btn-sm" onClick={() => api.revealFile(r.file_id)}>
                <FolderOpen size={12} />
                Open Location
              </button>
            </div>
            <div style={{ fontSize: 13.5, lineHeight: 1.6, color: "var(--text-primary)", background: "var(--bg-canvas)", padding: "12px 14px", borderRadius: 8, border: "1px solid var(--border-subtle)" }}>
              {r.excerpt}
            </div>
            <div className="mono muted" style={{ fontSize: 11, marginTop: 8 }} title={r.file_path}>
              .../{r.file_path.split(/[\\/]/).slice(-3).join("/")}
            </div>
          </div>
        ))}
      </div>
    </div>
  );
};

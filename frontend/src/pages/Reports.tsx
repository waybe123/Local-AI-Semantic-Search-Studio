import React, { useEffect, useState } from "react";
import { Download, EyeOff, FileText } from "lucide-react";
import { api } from "../api/client";

export const Reports: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [evals, setEvals] = useState<any[]>([]);
  const [history, setHistory] = useState<any[]>([]);
  const [redactPaths, setRedactPaths] = useState(true);
  const [format, setFormat] = useState<"markdown" | "html" | "json" | "csv">("html");
  const [kind, setKind] = useState<"collection_stats" | "search_history" | "benchmark">("collection_stats");
  const [exported, setExported] = useState<any>(null);

  useEffect(() => {
    Promise.all([api.listCollections(), api.listEvaluations(), api.getSearchHistory(50)]).then(([c, e, h]) => {
      setCollections(c);
      setEvals(e);
      setHistory(h);
    });
  }, []);

  const handleGenerate = async () => {
    let payload: any = {};
    let title = "Studio Report";
    if (kind === "collection_stats") {
      title = "Collection Statistics Report";
      payload = { collections };
    } else if (kind === "search_history") {
      title = "Search History & Latency Report";
      payload = { results: history };
    } else {
      title = "Retrieval Benchmark Report";
      payload = evals[0] || { message: "No evaluation runs recorded yet" };
    }
    const res = await api.exportReport({
      report_kind: kind,
      title,
      format,
      redact_paths: redactPaths,
      payload,
    });
    setExported(res);
  };

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Reports &amp; Shareable Exports</h1>
          <p className="page-subtitle">
            Export collection statistics, search results, duplicate reports, and retrieval benchmarks in CSV, JSON, Markdown, or Emerald HTML.
          </p>
        </div>
      </div>

      <div className="card" style={{ marginBottom: 18 }}>
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
          <select className="select" value={kind} onChange={(e) => setKind(e.target.value as any)}>
            <option value="collection_stats">Collection Statistics</option>
            <option value="search_history">Search Results &amp; History</option>
            <option value="benchmark">Retrieval Benchmark Report</option>
          </select>
          <select className="select" value={format} onChange={(e) => setFormat(e.target.value as any)}>
            <option value="html">Emerald HTML Report</option>
            <option value="markdown">Markdown (.md)</option>
            <option value="json">JSON (.json)</option>
            <option value="csv">CSV (.csv)</option>
          </select>
          <label style={{ display: "flex", alignItems: "center", gap: 6, fontSize: 13 }}>
            <input type="checkbox" checked={redactPaths} onChange={(e) => setRedactPaths(e.target.checked)} />
            <EyeOff size={14} color="#4ADE80" />
            Redact private local file paths
          </label>
          <button className="btn btn-primary" onClick={handleGenerate}>
            <Download size={15} />
            Generate Export
          </button>
        </div>
      </div>

      {exported && (
        <div className="card">
          <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 10 }}>
            <div style={{ display: "flex", alignItems: "center", gap: 8, fontWeight: 600 }}>
              <FileText size={16} color="#4ADE80" />
              <span>{exported.file_name}</span>
            </div>
            <span className="badge badge-emerald mono">{exported.file_path}</span>
          </div>
          <pre style={{ background: "var(--bg-canvas)", border: "1px solid var(--border-subtle)", borderRadius: 8, padding: 14, maxHeight: 380, overflow: "auto", fontSize: 12, color: "var(--text-secondary)" }}>
            {exported.content.slice(0, 6000)}
          </pre>
        </div>
      )}
    </div>
  );
};

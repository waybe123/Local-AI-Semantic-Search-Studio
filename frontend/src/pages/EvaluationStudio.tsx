import React, { useEffect, useState } from "react";
import { BarChart3, Download, Info, Play } from "lucide-react";
import { api } from "../api/client";

export const EvaluationStudio: React.FC = () => {
  const [runs, setRuns] = useState<any[]>([]);
  const [models, setModels] = useState<any[]>([]);
  const [category, setCategory] = useState("text_to_image");
  const [mmModel, setMmModel] = useState("openclip-vit-b-32");
  const [txtModel, setTxtModel] = useState("all-minilm-l6-v2");
  const [running, setRunning] = useState(false);
  const [activeRun, setActiveRun] = useState<any>(null);
  const [error, setError] = useState<string | null>(null);

  const loadAll = async () => {
    const [ev, mods] = await Promise.all([api.listEvaluations(), api.listModels()]);
    setRuns(ev);
    setModels(mods);
    if (!activeRun && ev.length > 0) setActiveRun(ev[0]);
  };

  useEffect(() => {
    loadAll();
  }, []);

  const handleRun = async () => {
    setRunning(true);
    setError(null);
    try {
      const res = await api.runEvaluation({
        category,
        multimodal_model_id: mmModel,
        text_model_id: txtModel,
      });
      setActiveRun(res);
      await loadAll();
    } catch (err: any) {
      setError(err.message);
    } finally {
      setRunning(false);
    }
  };

  const handleExport = async (fmt: "json" | "csv") => {
    if (!activeRun) return;
    await api.exportReport({
      report_kind: "retrieval_benchmark",
      title: `Evaluation Benchmark — ${activeRun.name}`,
      format: fmt,
      payload: activeRun,
    });
  };

  const mmModels = models.filter((m) => m.modalities.includes("image"));
  const txtModels = models.filter((m) => m.modalities.includes("text") && !m.modalities.includes("image"));

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Retrieval Evaluation Studio</h1>
          <p className="page-subtitle">
            Reproducible retrieval evaluation on ground-truth labeled synthetic benchmarks (Precision@K, Recall@K, MRR, Hit Rate, NDCG@5, latency, VRAM).
          </p>
        </div>
        {activeRun && (
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn btn-sm" onClick={() => handleExport("json")}><Download size={13} /> JSON</button>
            <button className="btn btn-sm" onClick={() => handleExport("csv")}><Download size={13} /> CSV</button>
          </div>
        )}
      </div>

      <div className="emerald-banner" style={{ marginBottom: 16 }}>
        <Info size={16} color="#4ADE80" />
        <span>
          Evaluations run on the privacy-safe synthetic benchmark collection (40 images, 24 documents, 30 ground-truth queries). Controlled synthetic metrics do not claim unconstrained real-world photo accuracy, and failed queries are never hidden.
        </span>
      </div>

      <div className="search-hero">
        <div style={{ display: "flex", gap: 10, flexWrap: "wrap", alignItems: "center" }}>
          <select className="select" value={category} onChange={(e) => setCategory(e.target.value)}>
            <option value="text_to_image">Text-to-Image Retrieval (12 queries)</option>
            <option value="image_to_image">Image-to-Image Retrieval (6 queries)</option>
            <option value="document_semantic">Document Semantic Retrieval (12 queries)</option>
            <option value="document_bm25">Document BM25 Keyword (12 queries)</option>
            <option value="document_hybrid">Document Hybrid RRF (12 queries)</option>
            <option value="duplicate_detection">Exact &amp; Near-Duplicate Detection</option>
          </select>
          <select className="select" value={mmModel} onChange={(e) => setMmModel(e.target.value)}>
            {mmModels.map((m) => <option key={m.model_id} value={m.model_id}>{m.display_name}</option>)}
          </select>
          <select className="select" value={txtModel} onChange={(e) => setTxtModel(e.target.value)}>
            {txtModels.map((m) => <option key={m.model_id} value={m.model_id}>{m.display_name}</option>)}
          </select>
          <button className="btn btn-primary" onClick={handleRun} disabled={running}>
            <Play size={15} />
            {running ? "Running Benchmark..." : "Run Real Evaluation"}
          </button>
        </div>
      </div>

      {error && <div className="alert-banner" style={{ marginBottom: 16 }}>{error}</div>}

      {runs.length > 0 && (
        <div className="card" style={{ marginBottom: 18 }}>
          <h3 style={{ margin: "0 0 12px", fontSize: 15 }}>
            <BarChart3 size={15} color="#4ADE80" /> Benchmark Comparison History ({runs.length} runs)
          </h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Run</th>
                  <th>Category</th>
                  <th>Model</th>
                  <th>P@1</th>
                  <th>P@5</th>
                  <th>Recall@5</th>
                  <th>MRR</th>
                  <th>NDCG@5</th>
                  <th>Mean Latency</th>
                  <th>Peak VRAM</th>
                </tr>
              </thead>
              <tbody>
                {runs.map((r) => (
                  <tr
                    key={r.id}
                    onClick={() => setActiveRun(r)}
                    style={{ cursor: "pointer", background: activeRun?.id === r.id ? "rgba(34, 197, 94, 0.12)" : undefined }}
                  >
                    <td style={{ fontWeight: 600 }}>{r.name}</td>
                    <td><span className="badge">{r.category}</span></td>
                    <td className="mono">{r.model_id}</td>
                    <td className="mono">{r.metrics["precision@1"] ?? r.metrics["exact_precision"] ?? "—"}</td>
                    <td className="mono">{r.metrics["precision@5"] ?? "—"}</td>
                    <td className="mono">{r.metrics["recall@5"] ?? r.metrics["exact_recall"] ?? "—"}</td>
                    <td className="mono" style={{ color: "var(--accent-secondary)", fontWeight: 700 }}>{r.metrics["mrr"] ?? "—"}</td>
                    <td className="mono">{r.metrics["ndcg@5"] ?? "—"}</td>
                    <td className="mono">{r.metrics["mean_latency_ms"] ?? r.metrics["search_latency_ms"] ?? "—"} ms</td>
                    <td className="mono">{r.metrics["peak_vram_mb"] ?? 0} MB</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      {activeRun && (
        <div className="card">
          <h3 style={{ margin: "0 0 12px", fontSize: 15 }}>Per-Query Breakdown: {activeRun.name}</h3>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginBottom: 14 }}>
            {Object.entries(activeRun.metrics).map(([k, v]) => (
              <div key={k} className="card-elevated" style={{ minWidth: 130, padding: "10px 14px" }}>
                <div className="muted" style={{ fontSize: 11 }}>{k}</div>
                <div className="mono" style={{ fontSize: 18, fontWeight: 700, color: "var(--accent-secondary)" }}>{String(v)}</div>
              </div>
            ))}
          </div>

          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Query ID</th>
                  <th>Query / Target</th>
                  <th>MRR</th>
                  <th>P@3</th>
                  <th>NDCG@5</th>
                  <th>Latency</th>
                  <th>Top Returned</th>
                </tr>
              </thead>
              <tbody>
                {(activeRun.per_query || []).map((pq: any) => (
                  <tr key={pq.query_id}>
                    <td className="mono">{pq.query_id}</td>
                    <td>{pq.query || "—"}</td>
                    <td className="mono">{pq.metrics?.mrr ?? "—"}</td>
                    <td className="mono">{pq.metrics?.["precision@3"] ?? "—"}</td>
                    <td className="mono">{pq.metrics?.["ndcg@5"] ?? "—"}</td>
                    <td className="mono">{pq.latency_ms ?? "—"} ms</td>
                    <td className="mono" style={{ fontSize: 11 }}>
                      {(pq.top_results || []).slice(0, 2).map((t: any) => `${t.file_name} (${t.score})`).join(", ")}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
};

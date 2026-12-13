import React, { useEffect, useState } from "react";
import { CopyCheck, Download, FolderOpen, Info } from "lucide-react";
import { api, formatBytes } from "../api/client";

export const DuplicateFinder: React.FC = () => {
  const [collections, setCollections] = useState<any[]>([]);
  const [collectionId, setCollectionId] = useState("");
  const [phashDist, setPhashDist] = useState(6);
  const [embThreshold, setEmbThreshold] = useState(0.93);
  const [loading, setLoading] = useState(false);
  const [report, setReport] = useState<any>(null);
  const [exportMsg, setExportMsg] = useState<string | null>(null);

  useEffect(() => {
    api.listCollections().then((cols) => {
      setCollections(cols);
      const ready = cols.find((c: any) => c.image_count > 0) || cols[0];
      if (ready) setCollectionId(ready.id);
    });
  }, []);

  const runScan = async () => {
    if (!collectionId) return;
    setLoading(true);
    setExportMsg(null);
    try {
      const res = await api.scanDuplicates({
        collection_id: collectionId,
        phash_max_distance: phashDist,
        embedding_threshold: embThreshold,
      });
      setReport(res);
    } finally {
      setLoading(false);
    }
  };

  const exportDupReport = async (fmt: "json" | "csv" | "html") => {
    if (!report) return;
    const res = await api.exportReport({
      report_kind: "duplicate_detection",
      title: "Duplicate & Near-Duplicate Analysis Report",
      format: fmt,
      payload: report,
    });
    setExportMsg(`Exported ${res.file_name} to ${res.file_path}`);
  };

  const renderGroups = (title: string, badgeClass: string, groups: any[]) => (
    <div className="card" style={{ marginBottom: 16 }}>
      <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 12 }}>
        <h3 style={{ margin: 0, fontSize: 16 }}>{title}</h3>
        <span className={`badge ${badgeClass}`}>{groups.length} group(s)</span>
      </div>
      {groups.length === 0 ? (
        <div className="muted" style={{ fontSize: 13 }}>No groups detected in this category.</div>
      ) : (
        <div style={{ display: "flex", flexDirection: "column", gap: 14 }}>
          {groups.map((g) => (
            <div key={g.group_id} className="card-elevated">
              <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", marginBottom: 8 }}>
                <span className="mono" style={{ fontSize: 12, color: "var(--accent-secondary)" }}>{g.group_id} · {g.match_type}</span>
                <span className="badge mono">Similarity {Number(g.similarity).toFixed(3)}</span>
              </div>
              <div className="muted" style={{ fontSize: 12, marginBottom: 10 }}>{g.explanation}</div>
              <div style={{ display: "grid", gridTemplateColumns: "repeat(auto-fill, minmax(220px, 1fr))", gap: 10 }}>
                {g.items.map((it: any) => (
                  <div key={it.file_id} className="card" style={{ padding: 10 }}>
                    {it.thumbnail_url && (
                      <img src={it.thumbnail_url} alt={it.file_name} style={{ width: "100%", height: 120, objectFit: "cover", borderRadius: 6, marginBottom: 8 }} />
                    )}
                    <div style={{ fontWeight: 600, fontSize: 12, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }}>{it.file_name}</div>
                    <div className="mono muted" style={{ fontSize: 11, marginTop: 3 }}>
                      {it.resolution} · {formatBytes(it.file_size)}
                    </div>
                    <div className="mono muted" style={{ fontSize: 10, marginTop: 2, overflow: "hidden", textOverflow: "ellipsis", whiteSpace: "nowrap" }} title={it.file_path}>
                      .../{it.file_path.split(/[\\/]/).slice(-3).join("/")}
                    </div>
                    <button className="btn btn-sm" style={{ width: "100%", marginTop: 8 }} onClick={() => api.revealFile(it.file_id)}>
                      <FolderOpen size={12} /> Open Location
                    </button>
                  </div>
                ))}
              </div>
            </div>
          ))}
        </div>
      )}
    </div>
  );

  return (
    <div>
      <div className="page-header">
        <div>
          <h1 className="page-title">Duplicate &amp; Near-Duplicate Finder</h1>
          <p className="page-subtitle">
            Inspect exact SHA-256 duplicates, perceptual hash near-duplicates, and semantically similar images separately. Original files are never auto-deleted.
          </p>
        </div>
        {report && (
          <div style={{ display: "flex", gap: 8 }}>
            <button className="btn btn-sm" onClick={() => exportDupReport("csv")}><Download size={13} /> CSV</button>
            <button className="btn btn-sm" onClick={() => exportDupReport("json")}><Download size={13} /> JSON</button>
            <button className="btn btn-sm" onClick={() => exportDupReport("html")}><Download size={13} /> HTML</button>
          </div>
        )}
      </div>

      <div className="search-hero">
        <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center" }}>
          <select className="select" value={collectionId} onChange={(e) => setCollectionId(e.target.value)}>
            {collections.map((c) => (
              <option key={c.id} value={c.id}>{c.name} ({c.image_count} imgs)</option>
            ))}
          </select>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
            pHash Max Hamming ({phashDist}):
            <input type="range" min={0} max={16} step={1} value={phashDist} onChange={(e) => setPhashDist(Number(e.target.value))} />
          </label>
          <label style={{ fontSize: 12, display: "flex", alignItems: "center", gap: 6 }}>
            Embedding Similarity ({embThreshold.toFixed(2)}):
            <input type="range" min={0.75} max={0.99} step={0.01} value={embThreshold} onChange={(e) => setEmbThreshold(Number(e.target.value))} />
          </label>
          <button className="btn btn-primary" onClick={runScan} disabled={!collectionId || loading}>
            <CopyCheck size={15} />
            {loading ? "Scanning..." : "Scan Collection"}
          </button>
        </div>
      </div>

      {exportMsg && <div className="emerald-banner" style={{ marginBottom: 14 }}>{exportMsg}</div>}

      <div className="emerald-banner" style={{ marginBottom: 16 }}>
        <Info size={16} color="#4ADE80" />
        <span>
          <strong>Exact SHA-256</strong> = byte-for-byte identical files. <strong>Perceptual pHash</strong> = resized/recompressed visual copies. <strong>Semantic Similarity</strong> = visually related scenes (NOT duplicates).
        </span>
      </div>

      {report && (
        <>
          <div className="kpi-grid">
            <div className="kpi-card">
              <div className="kpi-label">Exact Duplicate Groups</div>
              <div className="kpi-value">{report.summary.exact_duplicate_groups}</div>
              <div className="kpi-hint">Identical SHA-256 digest</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Perceptual Near-Duplicate Groups</div>
              <div className="kpi-value">{report.summary.perceptual_near_duplicate_groups}</div>
              <div className="kpi-hint">pHash Hamming &le; {report.phash_max_distance}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Semantically Similar Groups</div>
              <div className="kpi-value">{report.summary.semantic_similarity_groups}</div>
              <div className="kpi-hint">Cosine &ge; {report.embedding_threshold}</div>
            </div>
            <div className="kpi-card">
              <div className="kpi-label">Scan Latency</div>
              <div className="kpi-value">{report.latency_ms} ms</div>
              <div className="kpi-hint">{report.total_images_scanned} images inspected</div>
            </div>
          </div>

          {renderGroups("1. Exact File Duplicates (SHA-256)", "badge-danger", report.exact_groups)}
          {renderGroups("2. Perceptual Near-Duplicates (pHash)", "badge-warn", report.perceptual_groups)}
          {renderGroups("3. Semantically Similar Images (Embedding Cosine)", "badge-emerald", report.semantic_groups)}
        </>
      )}
    </div>
  );
};

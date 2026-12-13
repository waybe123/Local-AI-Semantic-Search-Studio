import React from "react";
import { FolderOpen, Sparkles } from "lucide-react";
import { api, formatBytes } from "../api/client";

interface ImageCardProps {
  item: {
    file_id: string;
    file_name: string;
    file_path: string;
    extension: string;
    width: number;
    height: number;
    file_size: number;
    similarity_score?: number;
    thumbnail_url: string;
  };
  onInspectSimilar?: (item: any) => void;
}

export const ImageCard: React.FC<ImageCardProps> = ({ item, onInspectSimilar }) => {
  const handleReveal = async (e: React.MouseEvent) => {
    e.stopPropagation();
    try {
      await api.revealFile(item.file_id);
    } catch {
      // ignore
    }
  };

  return (
    <div className="image-card">
      <div className="image-thumb-box">
        <img src={item.thumbnail_url} alt={item.file_name} loading="lazy" />
        {typeof item.similarity_score === "number" && (
          <div className="score-pill" title="Cosine similarity in normalized embedding space">
            cos {item.similarity_score.toFixed(3)}
          </div>
        )}
      </div>
      <div className="image-card-body">
        <div className="image-card-title" title={item.file_path}>
          {item.file_name}
        </div>
        <div className="image-card-meta">
          <span>
            {item.width}×{item.height} · {item.extension.replace(".", "").toUpperCase()}
          </span>
          <span>{formatBytes(item.file_size)}</span>
        </div>
        <div style={{ display: "flex", gap: 6, marginTop: 4 }}>
          <button className="btn btn-sm" style={{ flex: 1 }} onClick={handleReveal} title={item.file_path}>
            <FolderOpen size={12} />
            Open Location
          </button>
          {onInspectSimilar && (
            <button className="btn btn-sm" onClick={() => onInspectSimilar(item)} title="Find similar images">
              <Sparkles size={12} />
            </button>
          )}
        </div>
      </div>
    </div>
  );
};

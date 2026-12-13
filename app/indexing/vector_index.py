"""Persistent, collection-isolated vector index supporting FAISS Flat/HNSW and NumPy exact fallback."""

from __future__ import annotations

import json
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np

from app.config import get_indexes_dir

try:
    import faiss  # type: ignore
    _HAS_FAISS = True
except Exception:
    faiss = None  # type: ignore
    _HAS_FAISS = False


IndexKind = Literal["auto", "faiss_flat", "faiss_hnsw", "numpy_flat"]


def _normalize_rows(vecs: np.ndarray) -> np.ndarray:
    arr = np.asarray(vecs, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.shape[0] == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    return (arr / norms).astype(np.float32)


@dataclass
class VectorSearchHit:
    slot: int
    score: float


class PersistentVectorStore:
    """Manages one vector space (e.g., images or docs) for a single collection."""

    def __init__(self, collection_id: str, namespace: Literal["images", "docs"]) -> None:
        self.collection_id = collection_id
        self.namespace = namespace
        self.root = get_indexes_dir() / collection_id
        self.root.mkdir(parents=True, exist_ok=True)
        self.npy_path = self.root / f"{namespace}_vectors.npy"
        self.faiss_path = self.root / f"{namespace}.faiss"
        self.meta_path = self.root / f"{namespace}_meta.json"

    def load_meta(self) -> dict[str, Any]:
        if not self.meta_path.exists():
            return {}
        try:
            return json.loads(self.meta_path.read_text(encoding="utf-8"))
        except Exception:
            return {}

    def save(
        self,
        vectors: np.ndarray,
        model_id: str,
        dimension: int,
        backend: IndexKind = "auto",
    ) -> dict[str, Any]:
        self.root.mkdir(parents=True, exist_ok=True)
        normed = _normalize_rows(vectors) if vectors.size > 0 else np.zeros((0, dimension), dtype=np.float32)
        count = int(normed.shape[0])
        np.save(self.npy_path, normed)

        effective_backend = self._resolve_backend(backend, count)
        if effective_backend in {"faiss_flat", "faiss_hnsw"} and _HAS_FAISS and count > 0:
            if effective_backend == "faiss_hnsw":
                index = faiss.IndexHNSWFlat(dimension, 32, faiss.METRIC_INNER_PRODUCT)
                index.hnsw.efConstruction = 64
                index.hnsw.efSearch = 48
            else:
                index = faiss.IndexFlatIP(dimension)
            index.add(normed)
            faiss.write_index(index, str(self.faiss_path))
        elif self.faiss_path.exists():
            self.faiss_path.unlink()

        meta = {
            "collection_id": self.collection_id,
            "namespace": self.namespace,
            "model_id": model_id,
            "dimension": int(dimension),
            "vector_count": count,
            "backend_requested": backend,
            "backend_used": effective_backend,
            "faiss_available": _HAS_FAISS,
            "updated_at": time.time(),
            "index_bytes": self.get_size_bytes(),
        }
        self.meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
        return meta

    def append_vectors(
        self,
        new_vectors: np.ndarray,
        model_id: str,
        dimension: int,
        backend: IndexKind = "auto",
    ) -> tuple[int, dict[str, Any]]:
        """Append normalized vectors incrementally, returning starting slot index."""
        existing = self.load_vectors()
        meta = self.load_meta()
        if existing.shape[0] > 0:
            if meta.get("model_id") and meta["model_id"] != model_id:
                raise ValueError(
                    f"Model mismatch in vector index ({meta['model_id']} vs {model_id}). Re-index required."
                )
            if existing.shape[1] != dimension:
                raise ValueError(
                    f"Vector dimension mismatch ({existing.shape[1]} vs {dimension}). Re-index required."
                )
            start_slot = int(existing.shape[0])
            combined = np.vstack([existing, _normalize_rows(new_vectors)]).astype(np.float32)
        else:
            start_slot = 0
            combined = _normalize_rows(new_vectors)

        new_meta = self.save(combined, model_id=model_id, dimension=dimension, backend=backend)
        return start_slot, new_meta

    def load_vectors(self) -> np.ndarray:
        if not self.npy_path.exists():
            return np.zeros((0, 0), dtype=np.float32)
        arr = np.load(self.npy_path)
        return np.asarray(arr, dtype=np.float32)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int = 20,
        backend_override: IndexKind | None = None,
    ) -> tuple[list[VectorSearchHit], str]:
        meta = self.load_meta()
        count = int(meta.get("vector_count", 0))
        if count == 0:
            return [], "empty"

        q = _normalize_rows(query_vector)
        k = min(max(1, top_k), count)
        backend_used = meta.get("backend_used", "numpy_flat")
        if backend_override and backend_override != "auto":
            backend_used = backend_override

        if backend_used in {"faiss_flat", "faiss_hnsw"} and _HAS_FAISS and self.faiss_path.exists() and not backend_override:
            index = faiss.read_index(str(self.faiss_path))
            if backend_used == "faiss_hnsw" and hasattr(index, "hnsw"):
                index.hnsw.efSearch = max(48, k * 2)
            scores, indices = index.search(q, k)
            hits = [
                VectorSearchHit(slot=int(idx), score=float(sc))
                for idx, sc in zip(indices[0], scores[0])
                if idx >= 0
            ]
            return hits, backend_used

        # Exact NumPy or on-the-fly FAISS search
        vecs = self.load_vectors()
        if vecs.shape[0] == 0:
            return [], "empty"

        if backend_override in {"faiss_flat", "faiss_hnsw"} and _HAS_FAISS:
            dim = vecs.shape[1]
            if backend_override == "faiss_hnsw":
                idx = faiss.IndexHNSWFlat(dim, 32, faiss.METRIC_INNER_PRODUCT)
                idx.hnsw.efConstruction = 64
                idx.hnsw.efSearch = max(48, k * 2)
            else:
                idx = faiss.IndexFlatIP(dim)
            idx.add(vecs)
            scores, indices = idx.search(q, k)
            return [
                VectorSearchHit(slot=int(i), score=float(s))
                for i, s in zip(indices[0], scores[0])
                if i >= 0
            ], backend_override

        sims = (vecs @ q[0]).astype(np.float32)
        if k >= sims.shape[0]:
            order = np.argsort(-sims)
        else:
            part = np.argpartition(-sims, k - 1)[:k]
            order = part[np.argsort(-sims[part])]
        return [VectorSearchHit(slot=int(i), score=float(sims[i])) for i in order], "numpy_flat"

    def validate_consistency(self, expected_count: int, expected_model_id: str, expected_dim: int) -> dict[str, Any]:
        meta = self.load_meta()
        vecs = self.load_vectors()
        actual_count = int(vecs.shape[0]) if vecs.ndim == 2 else 0
        actual_dim = int(vecs.shape[1]) if (vecs.ndim == 2 and vecs.shape[0] > 0) else 0
        issues: list[str] = []
        if actual_count != expected_count:
            issues.append(f"Vector count ({actual_count}) != DB record count ({expected_count})")
        if actual_count > 0:
            if meta.get("model_id") != expected_model_id:
                issues.append(f"Indexed model ({meta.get('model_id')}) != collection model ({expected_model_id})")
            if actual_dim != expected_dim:
                issues.append(f"Vector dimension ({actual_dim}) != model dimension ({expected_dim})")
        return {
            "consistent": len(issues) == 0,
            "vector_count": actual_count,
            "expected_count": expected_count,
            "dimension": actual_dim,
            "model_id": meta.get("model_id"),
            "backend_used": meta.get("backend_used"),
            "issues": issues,
        }

    def get_size_bytes(self) -> int:
        total = 0
        for p in [self.npy_path, self.faiss_path, self.meta_path]:
            if p.exists():
                total += p.stat().st_size
        return total

    def clear(self) -> None:
        for p in [self.npy_path, self.faiss_path, self.meta_path]:
            if p.exists():
                p.unlink()

    @staticmethod
    def _resolve_backend(requested: IndexKind, count: int) -> str:
        if requested == "numpy_flat" or not _HAS_FAISS:
            return "numpy_flat"
        if requested == "auto":
            return "faiss_hnsw" if count >= 10000 else "faiss_flat"
        return requested


def delete_collection_index_files(collection_id: str) -> None:
    """Remove persisted index files for a collection without touching original user files."""
    idx_dir = get_indexes_dir() / collection_id
    if idx_dir.exists():
        shutil.rmtree(idx_dir)

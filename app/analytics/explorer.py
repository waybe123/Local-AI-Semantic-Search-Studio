"""Visual collection explorer with filtering, similarity suggestions, and 2D PCA projection."""

from __future__ import annotations

from typing import Any

import numpy as np

from app.indexing.vector_index import PersistentVectorStore
from app.storage.database import StudioDatabase


def explore_collection(
    db: StudioDatabase,
    collection_id: str,
    extension: str | None = None,
    min_width: int = 0,
    min_height: int = 0,
    date_from: float | None = None,
    date_to: float | None = None,
    max_pca_samples: int = 500,
) -> dict[str, Any]:
    """Return filtered visual items and an approximate 2D PCA projection of embeddings."""
    col = db.get_collection(collection_id)
    if not col:
        raise ValueError(f"Collection not found: {collection_id}")

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT f.*, iv.vector_slot
            FROM indexed_files f
            LEFT JOIN image_vectors iv ON iv.file_id = f.id
            WHERE f.collection_id = ? AND f.modality = 'image' AND f.status = 'indexed'
            ORDER BY f.indexed_at DESC
            """,
            (collection_id,),
        ).fetchall()

    items = []
    norm_ext = extension.lower().lstrip(".") if extension else None
    for r in rows:
        d = dict(r)
        if norm_ext and d["extension"].lower().lstrip(".") != norm_ext:
            continue
        if min_width and d["width"] < min_width:
            continue
        if min_height and d["height"] < min_height:
            continue
        if date_from is not None and d["mtime"] < date_from:
            continue
        if date_to is not None and d["mtime"] > date_to:
            continue
        items.append(d)

    # 2D PCA projection via NumPy SVD (safe sampled cap)
    store = PersistentVectorStore(collection_id, "images")
    vecs = store.load_vectors()
    pca_points: list[dict[str, Any]] = []
    explained_variance = [0.0, 0.0]

    valid_items = [
        it for it in items
        if it.get("vector_slot") is not None and vecs.ndim == 2 and int(it["vector_slot"]) < vecs.shape[0]
    ]
    if len(valid_items) >= 2:
        if len(valid_items) > max_pca_samples:
            step = max(1, len(valid_items) // max_pca_samples)
            sampled = valid_items[::step][:max_pca_samples]
        else:
            sampled = valid_items

        slots = [int(it["vector_slot"]) for it in sampled]
        sub = vecs[slots].astype(np.float64)
        centered = sub - sub.mean(axis=0, keepdims=True)
        u, s, _ = np.linalg.svd(centered, full_matrices=False)
        coords = u[:, :2] * s[:2]
        total_var = float(np.sum(s**2)) or 1.0
        if len(s) >= 1:
            explained_variance[0] = round(float((s[0] ** 2) / total_var), 4)
        if len(s) >= 2:
            explained_variance[1] = round(float((s[1] ** 2) / total_var), 4)

        # Normalize coordinates to [-1, 1] for stable UI rendering
        max_abs = float(np.max(np.abs(coords))) if coords.size > 0 else 1.0
        scale = max_abs if max_abs > 1e-9 else 1.0
        for idx, it in enumerate(sampled):
            x_val = float(coords[idx, 0] / scale) if coords.shape[1] >= 1 else 0.0
            y_val = float(coords[idx, 1] / scale) if coords.shape[1] >= 2 else 0.0
            pca_points.append(
                {
                    "file_id": it["id"],
                    "file_name": it["file_name"],
                    "extension": it["extension"],
                    "x": round(x_val, 4),
                    "y": round(y_val, 4),
                    "thumbnail_url": f"/api/files/{it['id']}/thumbnail",
                }
            )

    grid = [
        {
            "file_id": it["id"],
            "file_name": it["file_name"],
            "file_path": it["file_path"],
            "extension": it["extension"],
            "width": it["width"],
            "height": it["height"],
            "file_size": it["file_size"],
            "mtime": it["mtime"],
            "phash": it["phash"],
            "thumbnail_url": f"/api/files/{it['id']}/thumbnail",
        }
        for it in items
    ]

    return {
        "collection_id": collection_id,
        "total_matching_images": len(grid),
        "pca_sample_count": len(pca_points),
        "pca_explained_variance_ratio": explained_variance,
        "pca_disclaimer": (
            "2D PCA projection is a linear approximation of the high-dimensional embedding space; "
            "2D proximity does not perfectly preserve true cosine distances."
        ),
        "items": grid,
        "pca_points": pca_points,
    }


def get_similar_image_suggestions(
    db: StudioDatabase,
    collection_id: str,
    file_id: str,
    top_k: int = 8,
) -> list[dict[str, Any]]:
    """Find top-k visually similar images inside the same collection using stored vectors."""
    with db.connect() as conn:
        row = conn.execute(
            "SELECT vector_slot FROM image_vectors WHERE collection_id = ? AND file_id = ?",
            (collection_id, file_id),
        ).fetchone()
        if not row:
            return []
        slot = int(row["vector_slot"])

    store = PersistentVectorStore(collection_id, "images")
    vecs = store.load_vectors()
    if vecs.ndim != 2 or slot >= vecs.shape[0]:
        return []

    hits, _ = store.search(vecs[slot], top_k=top_k + 1)
    hit_slots = [h for h in hits if h.slot != slot][:top_k]
    if not hit_slots:
        return []

    placeholders = ",".join("?" for _ in hit_slots)
    with db.connect() as conn:
        rows = conn.execute(
            f"""
            SELECT iv.vector_slot, f.*
            FROM image_vectors iv
            JOIN indexed_files f ON f.id = iv.file_id
            WHERE iv.collection_id = ? AND iv.vector_slot IN ({placeholders})
            """,
            [collection_id, *[h.slot for h in hit_slots]],
        ).fetchall()
    by_slot = {int(r["vector_slot"]): dict(r) for r in rows}

    suggestions = []
    for h in hit_slots:
        r = by_slot.get(h.slot)
        if not r:
            continue
        suggestions.append(
            {
                "file_id": r["id"],
                "file_name": r["file_name"],
                "file_path": r["file_path"],
                "width": r["width"],
                "height": r["height"],
                "similarity_score": round(float(h.score), 4),
                "thumbnail_url": f"/api/files/{r['id']}/thumbnail",
            }
        )
    return suggestions

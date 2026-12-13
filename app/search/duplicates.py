"""Exact SHA-256 duplicate, perceptual image hash, and embedding near-duplicate detection."""

from __future__ import annotations

import time
from collections import defaultdict
from typing import Any

import imagehash
import numpy as np

from app.indexing.vector_index import PersistentVectorStore
from app.storage.database import StudioDatabase


class _UnionFind:
    def __init__(self, items: list[str]) -> None:
        self.parent = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra

    def groups(self) -> list[list[str]]:
        buckets: dict[str, list[str]] = defaultdict(list)
        for k in self.parent:
            buckets[self.find(k)].append(k)
        return [v for v in buckets.values() if len(v) > 1]


def detect_duplicates(
    db: StudioDatabase,
    collection_id: str,
    phash_max_distance: int = 6,
    embedding_threshold: float = 0.93,
) -> dict[str, Any]:
    """Analyze exact duplicates, perceptual near-duplicates, and semantically similar images.

    Never deletes files or equates semantic similarity with exact file duplication.
    """
    t0 = time.perf_counter()
    col = db.get_collection(collection_id)
    if not col:
        raise ValueError(f"Collection not found: {collection_id}")

    files = db.list_files(collection_id, status="indexed")
    images = [f for f in files if f["modality"] == "image"]

    # 1. Exact SHA-256 duplicates (across all files in collection)
    sha_buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for f in files:
        if f["sha256"]:
            sha_buckets[f["sha256"]].append(f)

    exact_groups: list[dict[str, Any]] = []
    exact_file_ids: set[str] = set()
    for sha, members in sha_buckets.items():
        if len(members) > 1:
            for m in members:
                exact_file_ids.add(m["id"])
            exact_groups.append(
                {
                    "group_id": f"exact-{sha[:10]}",
                    "match_type": "exact_sha256_duplicate",
                    "explanation": "Byte-for-byte identical SHA-256 file hash.",
                    "sha256": sha,
                    "similarity": 1.0,
                    "items": [_fmt_item(m, 1.0) for m in members],
                }
            )

    # 2. Perceptual hash near-duplicates (visual crops/resizes/re-encodes)
    phash_groups: list[dict[str, Any]] = []
    if len(images) > 1:
        parsed_ph: dict[str, imagehash.ImageHash] = {}
        for im in images:
            if im["phash"]:
                try:
                    parsed_ph[im["id"]] = imagehash.hex_to_hash(im["phash"])
                except Exception:
                    pass

        img_by_id = {im["id"]: im for im in images}
        uf_ph = _UnionFind(list(parsed_ph.keys()))
        ph_pairs: dict[tuple[str, str], int] = {}
        ids = list(parsed_ph.keys())
        for i in range(len(ids)):
            h1 = parsed_ph[ids[i]]
            for j in range(i + 1, len(ids)):
                dist = int(h1 - parsed_ph[ids[j]])
                if dist <= phash_max_distance:
                    uf_ph.union(ids[i], ids[j])
                    ph_pairs[(ids[i], ids[j])] = dist

        for idx, grp in enumerate(uf_ph.groups(), start=1):
            # Skip if already purely an exact sha256 group
            shas = {img_by_id[gid]["sha256"] for gid in grp}
            if len(shas) == 1:
                continue
            dists = [
                ph_pairs.get((a, b), ph_pairs.get((b, a), 0))
                for i, a in enumerate(grp)
                for b in grp[i + 1 :]
                if (a, b) in ph_pairs or (b, a) in ph_pairs
            ]
            max_d = max(dists) if dists else 0
            ph_sim = round(1.0 - (max_d / 64.0), 4)
            phash_groups.append(
                {
                    "group_id": f"phash-{idx}",
                    "match_type": "perceptual_near_duplicate",
                    "explanation": f"Perceptual hash Hamming distance <= {phash_max_distance} (resizes, recompression, or minor edits; NOT byte-identical).",
                    "max_hamming_distance": max_d,
                    "similarity": ph_sim,
                    "items": [_fmt_item(img_by_id[gid], ph_sim) for gid in grp],
                }
            )

    # 3. Embedding cosine similarity groups
    semantic_groups: list[dict[str, Any]] = []
    store = PersistentVectorStore(collection_id, "images")
    vecs = store.load_vectors()
    if vecs.ndim == 2 and vecs.shape[0] > 1:
        with db.connect() as conn:
            iv_rows = conn.execute(
                """
                SELECT iv.vector_slot, f.*
                FROM image_vectors iv
                JOIN indexed_files f ON f.id = iv.file_id
                WHERE iv.collection_id = ?
                ORDER BY iv.vector_slot ASC
                """,
                (collection_id,),
            ).fetchall()
        slot_to_file = {int(r["vector_slot"]): dict(r) for r in iv_rows}
        valid_slots = sorted(s for s in slot_to_file if s < vecs.shape[0])
        if len(valid_slots) > 1:
            sub_vecs = vecs[valid_slots]
            sim_matrix = (sub_vecs @ sub_vecs.T).astype(np.float32)
            slot_ids = [slot_to_file[s]["id"] for s in valid_slots]
            uf_sem = _UnionFind(slot_ids)
            pair_sims: dict[tuple[str, str], float] = {}
            for i in range(len(valid_slots)):
                for j in range(i + 1, len(valid_slots)):
                    sim = float(sim_matrix[i, j])
                    if sim >= embedding_threshold:
                        a, b = slot_ids[i], slot_ids[j]
                        uf_sem.union(a, b)
                        pair_sims[(a, b)] = sim

            by_id = {slot_to_file[s]["id"]: slot_to_file[s] for s in valid_slots}
            for idx, grp in enumerate(uf_sem.groups(), start=1):
                shas = {by_id[gid]["sha256"] for gid in grp}
                if len(shas) == 1:
                    continue
                sims = [
                    pair_sims.get((a, b), pair_sims.get((b, a), embedding_threshold))
                    for i, a in enumerate(grp)
                    for b in grp[i + 1 :]
                    if (a, b) in pair_sims or (b, a) in pair_sims
                ]
                avg_sim = round(sum(sims) / len(sims), 4) if sims else embedding_threshold
                semantic_groups.append(
                    {
                        "group_id": f"semantic-{idx}",
                        "match_type": "semantic_similar",
                        "explanation": f"High embedding cosine similarity (>= {embedding_threshold:.2f}). Visually/semantically related images, NOT necessarily duplicates.",
                        "similarity": avg_sim,
                        "items": [_fmt_item(by_id[gid], avg_sim) for gid in grp],
                    }
                )

    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return {
        "collection_id": collection_id,
        "total_files_scanned": len(files),
        "total_images_scanned": len(images),
        "phash_max_distance": phash_max_distance,
        "embedding_threshold": embedding_threshold,
        "latency_ms": latency_ms,
        "summary": {
            "exact_duplicate_groups": len(exact_groups),
            "perceptual_near_duplicate_groups": len(phash_groups),
            "semantic_similarity_groups": len(semantic_groups),
        },
        "exact_groups": exact_groups,
        "perceptual_groups": phash_groups,
        "semantic_groups": semantic_groups,
    }


def _fmt_item(row: dict[str, Any], similarity: float) -> dict[str, Any]:
    return {
        "file_id": row["id"],
        "file_name": row["file_name"],
        "file_path": row["file_path"],
        "extension": row["extension"],
        "file_size": row["file_size"],
        "width": row["width"],
        "height": row["height"],
        "resolution": f"{row['width']}x{row['height']}" if row["width"] else "N/A",
        "sha256": row["sha256"],
        "phash": row["phash"],
        "similarity": similarity,
        "thumbnail_url": f"/api/files/{row['id']}/thumbnail" if row["modality"] == "image" else None,
    }

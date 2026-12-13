"""Text-to-image, image-to-image, and semantic/BM25/hybrid document search engine."""

from __future__ import annotations

import re
import threading
import time
from pathlib import Path
from typing import Any, Literal

from rank_bm25 import BM25Okapi

from app.config import RuntimeSettings, load_settings
from app.indexing.vector_index import PersistentVectorStore
from app.models.runtime import EmbeddingRuntime
from app.storage.database import StudioDatabase

TOKEN_RE = re.compile(r"[a-zA-Z0-9_ğüşöçıİĞÜŞÖÇ]+")


def tokenize_text(text: str) -> list[str]:
    return TOKEN_RE.findall(text.lower())


class SearchEngine:
    """Executes multimodal image retrieval and dense/BM25/RRF hybrid document search."""

    def __init__(self, db: StudioDatabase, runtime: EmbeddingRuntime) -> None:
        self.db = db
        self.runtime = runtime
        self._lock = threading.Lock()
        self._active_cancels: dict[str, threading.Event] = {}

    def register_search(self, search_id: str) -> threading.Event:
        with self._lock:
            ev = self._active_cancels.get(search_id)
            if ev is None:
                ev = threading.Event()
                self._active_cancels[search_id] = ev
            return ev

    def cancel_search(self, search_id: str) -> bool:
        with self._lock:
            ev = self._active_cancels.get(search_id)
            if ev:
                ev.set()
                return True
        return False

    def _cleanup_search(self, search_id: str) -> None:
        with self._lock:
            self._active_cancels.pop(search_id, None)

    def text_to_image(
        self,
        collection_id: str,
        query: str,
        top_k: int = 24,
        min_score: float = -1.0,
        extensions: list[str] | None = None,
        min_width: int = 0,
        min_height: int = 0,
        search_id: str | None = None,
        settings: RuntimeSettings | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        col = self.db.get_collection(collection_id)
        if not col:
            raise ValueError(f"Collection not found: {collection_id}")
        if not query.strip():
            raise ValueError("Search query cannot be empty.")

        cancel_ev = self.register_search(search_id) if search_id else None
        t0 = time.perf_counter()
        try:
            if cancel_ev and cancel_ev.is_set():
                return {"cancelled": True, "results": [], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}
            settings = settings or load_settings()
            qvecs, embed_stats = self.runtime.embed_texts(
                [query.strip()], col["multimodal_model_id"], settings, is_query=True
            )
            if cancel_ev and cancel_ev.is_set():
                return {"cancelled": True, "results": [], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

            store = PersistentVectorStore(collection_id, "images")
            # Fetch deeper pool when filters are applied
            fetch_k = max(top_k * 4, 80)
            hits, backend_used = store.search(qvecs[0], top_k=fetch_k, backend_override=col["vector_backend"])

            if cancel_ev and cancel_ev.is_set():
                return {"cancelled": True, "results": [], "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2)}

            results = self._hydrate_image_hits(
                collection_id=collection_id,
                hits=hits,
                min_score=min_score,
                extensions=extensions,
                min_width=min_width,
                min_height=min_height,
                top_k=top_k,
            )
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            top_score = results[0]["similarity_score"] if results else None
            if record_history:
                self.db.record_search(
                    collection_id=collection_id,
                    search_type="text_to_image",
                    query_text=query.strip(),
                    result_count=len(results),
                    latency_ms=latency_ms,
                    top_score=top_score,
                )
            return {
                "cancelled": False,
                "collection_id": collection_id,
                "model_id": col["multimodal_model_id"],
                "vector_backend": backend_used,
                "query": query.strip(),
                "latency_ms": latency_ms,
                "embed_latency_ms": embed_stats.get("latency_ms", 0.0),
                "device": embed_stats.get("device", "cpu"),
                "score_metric": "cosine_similarity",
                "results": results,
            }
        finally:
            if search_id:
                self._cleanup_search(search_id)

    def image_to_image(
        self,
        collection_id: str,
        reference_image_path: Path,
        top_k: int = 24,
        min_score: float = -1.0,
        exclude_file_id: str | None = None,
        settings: RuntimeSettings | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        col = self.db.get_collection(collection_id)
        if not col:
            raise ValueError(f"Collection not found: {collection_id}")
        if not reference_image_path.exists():
            raise ValueError(f"Reference image not found: {reference_image_path}")

        t0 = time.perf_counter()
        settings = settings or load_settings()
        qvecs, embed_stats = self.runtime.embed_images(
            [reference_image_path], col["multimodal_model_id"], settings
        )
        store = PersistentVectorStore(collection_id, "images")
        hits, backend_used = store.search(qvecs[0], top_k=max(top_k * 2, 40), backend_override=col["vector_backend"])
        results = self._hydrate_image_hits(
            collection_id=collection_id,
            hits=hits,
            min_score=min_score,
            extensions=None,
            min_width=0,
            min_height=0,
            top_k=top_k,
            exclude_file_id=exclude_file_id,
        )
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        top_score = results[0]["similarity_score"] if results else None
        if record_history:
            self.db.record_search(
                collection_id=collection_id,
                search_type="image_to_image",
                query_text=reference_image_path.name,
                result_count=len(results),
                latency_ms=latency_ms,
                top_score=top_score,
            )
        return {
            "collection_id": collection_id,
            "model_id": col["multimodal_model_id"],
            "vector_backend": backend_used,
            "reference_name": reference_image_path.name,
            "latency_ms": latency_ms,
            "embed_latency_ms": embed_stats.get("latency_ms", 0.0),
            "device": embed_stats.get("device", "cpu"),
            "score_metric": "cosine_similarity",
            "results": results,
        }

    def _hydrate_image_hits(
        self,
        collection_id: str,
        hits: list[Any],
        min_score: float,
        extensions: list[str] | None,
        min_width: int,
        min_height: int,
        top_k: int,
        exclude_file_id: str | None = None,
    ) -> list[dict[str, Any]]:
        if not hits:
            return []
        slot_scores = {h.slot: h.score for h in hits}
        slots = list(slot_scores.keys())
        placeholders = ",".join("?" for _ in slots)
        with self.db.connect() as conn:
            rows = conn.execute(
                f"""
                SELECT iv.vector_slot, f.*
                FROM image_vectors iv
                JOIN indexed_files f ON f.id = iv.file_id
                WHERE iv.collection_id = ? AND iv.vector_slot IN ({placeholders})
                """,
                [collection_id, *slots],
            ).fetchall()

        by_slot = {int(r["vector_slot"]): dict(r) for r in rows}
        norm_exts = {e.lower().lstrip(".") for e in extensions} if extensions else None

        results: list[dict[str, Any]] = []
        for h in hits:
            score = round(float(h.score), 4)
            if score < min_score:
                continue
            row = by_slot.get(h.slot)
            if not row:
                continue
            if exclude_file_id and row["id"] == exclude_file_id:
                continue
            if norm_exts and row["extension"].lower().lstrip(".") not in norm_exts:
                continue
            if min_width and row["width"] < min_width:
                continue
            if min_height and row["height"] < min_height:
                continue
            results.append(
                {
                    "file_id": row["id"],
                    "file_name": row["file_name"],
                    "file_path": row["file_path"],
                    "extension": row["extension"],
                    "width": row["width"],
                    "height": row["height"],
                    "file_size": row["file_size"],
                    "mtime": row["mtime"],
                    "phash": row["phash"],
                    "similarity_score": score,
                    "thumbnail_url": f"/api/files/{row['id']}/thumbnail",
                }
            )
            if len(results) >= top_k:
                break
        return results

    def search_documents(
        self,
        collection_id: str,
        query: str,
        mode: Literal["hybrid", "semantic", "bm25"] = "hybrid",
        top_k: int = 15,
        rrf_k: int = 60,
        settings: RuntimeSettings | None = None,
        record_history: bool = True,
    ) -> dict[str, Any]:
        col = self.db.get_collection(collection_id)
        if not col:
            raise ValueError(f"Collection not found: {collection_id}")
        if not query.strip():
            raise ValueError("Document search query cannot be empty.")

        t0 = time.perf_counter()
        settings = settings or load_settings()

        with self.db.connect() as conn:
            chunk_rows = conn.execute(
                """
                SELECT dc.id AS chunk_id, dc.file_id, dc.chunk_index, dc.page_number, dc.text, dc.vector_slot,
                       f.file_name, f.file_path, f.extension
                FROM document_chunks dc
                JOIN indexed_files f ON f.id = dc.file_id
                WHERE dc.collection_id = ?
                ORDER BY dc.vector_slot ASC
                """,
                (collection_id,),
            ).fetchall()

        if not chunk_rows:
            return {
                "collection_id": collection_id,
                "mode": mode,
                "model_id": col["text_model_id"],
                "query": query.strip(),
                "latency_ms": round((time.perf_counter() - t0) * 1000.0, 2),
                "results": [],
            }

        chunks = [dict(r) for r in chunk_rows]
        by_chunk_id = {c["chunk_id"]: c for c in chunks}
        by_slot = {int(c["vector_slot"]): c for c in chunks}

        dense_scores: dict[str, float] = {}
        dense_ranks: dict[str, int] = {}
        bm25_scores: dict[str, float] = {}
        bm25_ranks: dict[str, int] = {}
        embed_ms = 0.0
        device_used = "cpu"
        backend_used = "bm25"

        if mode in {"semantic", "hybrid"}:
            qvecs, embed_stats = self.runtime.embed_texts(
                [query.strip()], col["text_model_id"], settings, is_query=True
            )
            embed_ms = float(embed_stats.get("latency_ms", 0.0))
            device_used = str(embed_stats.get("device", "cpu"))
            doc_store = PersistentVectorStore(collection_id, "docs")
            dense_hits, backend_used = doc_store.search(
                qvecs[0], top_k=min(len(chunks), max(top_k * 3, 50)), backend_override=col["vector_backend"]
            )
            for rank_idx, h in enumerate(dense_hits, start=1):
                c = by_slot.get(h.slot)
                if c:
                    cid = c["chunk_id"]
                    dense_scores[cid] = float(h.score)
                    dense_ranks[cid] = rank_idx

        if mode in {"bm25", "hybrid"}:
            tokenized_corpus = [tokenize_text(c["text"]) for c in chunks]
            q_tokens = tokenize_text(query)
            if q_tokens and any(tokenized_corpus):
                bm25 = BM25Okapi(tokenized_corpus)
                raw_scores = bm25.get_scores(q_tokens)
                ranked_idx = sorted(range(len(chunks)), key=lambda i: -float(raw_scores[i]))
                rank_pos = 1
                for idx in ranked_idx:
                    sc = float(raw_scores[idx])
                    if sc > 0:
                        cid = chunks[idx]["chunk_id"]
                        bm25_scores[cid] = sc
                        bm25_ranks[cid] = rank_pos
                        rank_pos += 1

        results: list[dict[str, Any]] = []
        if mode == "semantic":
            ordered = sorted(dense_scores.items(), key=lambda kv: -kv[1])[:top_k]
            for cid, sc in ordered:
                c = by_chunk_id[cid]
                results.append(self._format_doc_result(c, round(sc, 4), dense_score=round(sc, 4)))
        elif mode == "bm25":
            ordered = sorted(bm25_scores.items(), key=lambda kv: -kv[1])[:top_k]
            for cid, sc in ordered:
                c = by_chunk_id[cid]
                results.append(self._format_doc_result(c, round(sc, 4), bm25_score=round(sc, 4)))
        else:
            # Reciprocal Rank Fusion
            candidate_ids = set(dense_ranks.keys()) | set(bm25_ranks.keys())
            rrf_map: dict[str, float] = {}
            for cid in candidate_ids:
                val = 0.0
                if cid in dense_ranks:
                    val += 1.0 / (rrf_k + dense_ranks[cid])
                if cid in bm25_ranks:
                    val += 1.0 / (rrf_k + bm25_ranks[cid])
                rrf_map[cid] = val
            ordered = sorted(rrf_map.items(), key=lambda kv: -kv[1])[:top_k]
            for cid, rrf_sc in ordered:
                c = by_chunk_id[cid]
                results.append(
                    self._format_doc_result(
                        c,
                        round(rrf_sc, 6),
                        dense_score=round(dense_scores[cid], 4) if cid in dense_scores else None,
                        bm25_score=round(bm25_scores[cid], 4) if cid in bm25_scores else None,
                        dense_rank=dense_ranks.get(cid),
                        bm25_rank=bm25_ranks.get(cid),
                    )
                )

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        if record_history:
            self.db.record_search(
                collection_id=collection_id,
                search_type=f"document_{mode}",
                query_text=query.strip(),
                result_count=len(results),
                latency_ms=latency_ms,
                top_score=results[0]["score"] if results else None,
            )
        return {
            "collection_id": collection_id,
            "mode": mode,
            "model_id": col["text_model_id"],
            "vector_backend": backend_used,
            "query": query.strip(),
            "latency_ms": latency_ms,
            "embed_latency_ms": embed_ms,
            "device": device_used,
            "results": results,
        }

    @staticmethod
    def _format_doc_result(
        chunk: dict[str, Any],
        score: float,
        dense_score: float | None = None,
        bm25_score: float | None = None,
        dense_rank: int | None = None,
        bm25_rank: int | None = None,
    ) -> dict[str, Any]:
        return {
            "chunk_id": chunk["chunk_id"],
            "file_id": chunk["file_id"],
            "file_name": chunk["file_name"],
            "file_path": chunk["file_path"],
            "extension": chunk["extension"],
            "chunk_index": chunk["chunk_index"],
            "page_number": chunk["page_number"],
            "excerpt": chunk["text"],
            "score": score,
            "dense_score": dense_score,
            "bm25_score": bm25_score,
            "dense_rank": dense_rank,
            "bm25_rank": bm25_rank,
        }

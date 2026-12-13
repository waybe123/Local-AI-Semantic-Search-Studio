"""SQLite storage layer for collections, files, chunks, jobs, search history, and evaluations."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from app.config import get_db_path


class StudioDatabase:
    """Thread-safe SQLite store for collection isolation, incremental state, and telemetry."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path or get_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._init_schema()

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), timeout=30.0)
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            conn.execute("PRAGMA journal_mode = WAL")
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    def _init_schema(self) -> None:
        with self.connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS collections (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL UNIQUE,
                    description TEXT NOT NULL DEFAULT '',
                    modality TEXT NOT NULL DEFAULT 'mixed',
                    multimodal_model_id TEXT NOT NULL,
                    text_model_id TEXT NOT NULL,
                    vector_backend TEXT NOT NULL DEFAULT 'auto',
                    index_status TEXT NOT NULL DEFAULT 'idle',
                    reindex_required INTEGER NOT NULL DEFAULT 0,
                    reindex_reason TEXT NOT NULL DEFAULT '',
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    last_indexed_at REAL
                );

                CREATE TABLE IF NOT EXISTS collection_sources (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    source_path TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    added_at REAL NOT NULL,
                    UNIQUE(collection_id, source_path),
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS indexed_files (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    file_name TEXT NOT NULL,
                    extension TEXT NOT NULL,
                    modality TEXT NOT NULL,
                    file_size INTEGER NOT NULL DEFAULT 0,
                    mtime REAL NOT NULL DEFAULT 0,
                    sha256 TEXT NOT NULL DEFAULT '',
                    phash TEXT NOT NULL DEFAULT '',
                    dhash TEXT NOT NULL DEFAULT '',
                    width INTEGER NOT NULL DEFAULT 0,
                    height INTEGER NOT NULL DEFAULT 0,
                    thumbnail_path TEXT NOT NULL DEFAULT '',
                    page_count INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'indexed',
                    error_message TEXT NOT NULL DEFAULT '',
                    model_id TEXT NOT NULL DEFAULT '',
                    indexed_at REAL NOT NULL,
                    UNIQUE(collection_id, file_path),
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_files_col ON indexed_files(collection_id, modality, status);
                CREATE INDEX IF NOT EXISTS idx_files_sha ON indexed_files(collection_id, sha256);

                CREATE TABLE IF NOT EXISTS image_vectors (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    file_id TEXT NOT NULL UNIQUE,
                    vector_slot INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE,
                    FOREIGN KEY(file_id) REFERENCES indexed_files(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_imgvec_slot ON image_vectors(collection_id, vector_slot);

                CREATE TABLE IF NOT EXISTS document_chunks (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    file_id TEXT NOT NULL,
                    chunk_index INTEGER NOT NULL,
                    page_number INTEGER,
                    text TEXT NOT NULL,
                    vector_slot INTEGER NOT NULL,
                    model_id TEXT NOT NULL,
                    dimension INTEGER NOT NULL,
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE,
                    FOREIGN KEY(file_id) REFERENCES indexed_files(id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_docchunk_slot ON document_chunks(collection_id, vector_slot);
                CREATE INDEX IF NOT EXISTS idx_docchunk_file ON document_chunks(file_id);

                CREATE TABLE IF NOT EXISTS indexing_jobs (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT NOT NULL,
                    status TEXT NOT NULL,
                    total_files INTEGER NOT NULL DEFAULT 0,
                    processed_files INTEGER NOT NULL DEFAULT 0,
                    indexed_files INTEGER NOT NULL DEFAULT 0,
                    skipped_files INTEGER NOT NULL DEFAULT 0,
                    failed_files INTEGER NOT NULL DEFAULT 0,
                    missing_files INTEGER NOT NULL DEFAULT 0,
                    chunks_created INTEGER NOT NULL DEFAULT 0,
                    started_at REAL NOT NULL,
                    finished_at REAL,
                    duration_sec REAL NOT NULL DEFAULT 0,
                    files_per_sec REAL NOT NULL DEFAULT 0,
                    images_per_sec REAL NOT NULL DEFAULT 0,
                    chunks_per_sec REAL NOT NULL DEFAULT 0,
                    avg_embed_latency_ms REAL NOT NULL DEFAULT 0,
                    peak_vram_mb REAL NOT NULL DEFAULT 0,
                    peak_ram_mb REAL NOT NULL DEFAULT 0,
                    device_used TEXT NOT NULL DEFAULT 'cpu',
                    error_log_json TEXT NOT NULL DEFAULT '[]',
                    FOREIGN KEY(collection_id) REFERENCES collections(id) ON DELETE CASCADE
                );

                CREATE TABLE IF NOT EXISTS search_history (
                    id TEXT PRIMARY KEY,
                    collection_id TEXT,
                    search_type TEXT NOT NULL,
                    query_text TEXT NOT NULL,
                    result_count INTEGER NOT NULL DEFAULT 0,
                    latency_ms REAL NOT NULL DEFAULT 0,
                    top_score REAL,
                    created_at REAL NOT NULL
                );

                CREATE TABLE IF NOT EXISTS evaluation_runs (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    category TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    metrics_json TEXT NOT NULL,
                    per_query_json TEXT NOT NULL,
                    created_at REAL NOT NULL
                );
                """
            )

    # ---- Collections ----
    def create_collection(
        self,
        name: str,
        description: str = "",
        modality: str = "mixed",
        multimodal_model_id: str = "openclip-vit-b-32",
        text_model_id: str = "all-minilm-l6-v2",
        vector_backend: str = "auto",
    ) -> dict[str, Any]:
        cid = str(uuid.uuid4())[:12]
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO collections (
                    id, name, description, modality, multimodal_model_id, text_model_id,
                    vector_backend, index_status, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, 'idle', ?, ?)
                """,
                (cid, name.strip(), description.strip(), modality, multimodal_model_id, text_model_id, vector_backend, now, now),
            )
        return self.get_collection(cid)  # type: ignore[return-value]

    def list_collections(self) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute("SELECT * FROM collections ORDER BY created_at DESC").fetchall()
            out = []
            for r in rows:
                item = dict(r)
                item.update(self.get_collection_stats(item["id"], conn=conn))
                out.append(item)
            return out

    def get_collection(self, collection_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM collections WHERE id = ?", (collection_id,)).fetchone()
            if not row:
                return None
            item = dict(row)
            item.update(self.get_collection_stats(collection_id, conn=conn))
            item["sources"] = [
                dict(s)
                for s in conn.execute(
                    "SELECT * FROM collection_sources WHERE collection_id = ? ORDER BY added_at DESC",
                    (collection_id,),
                ).fetchall()
            ]
            return item

    def get_collection_stats(self, collection_id: str, conn: sqlite3.Connection | None = None) -> dict[str, Any]:
        def _query(c: sqlite3.Connection) -> dict[str, Any]:
            counts = c.execute(
                """
                SELECT
                    COUNT(*) AS total_files,
                    SUM(CASE WHEN modality='image' AND status='indexed' THEN 1 ELSE 0 END) AS image_count,
                    SUM(CASE WHEN modality='document' AND status='indexed' THEN 1 ELSE 0 END) AS document_count,
                    SUM(CASE WHEN status='failed' THEN 1 ELSE 0 END) AS failed_count,
                    SUM(CASE WHEN status='missing' THEN 1 ELSE 0 END) AS missing_count,
                    COALESCE(SUM(file_size), 0) AS total_bytes
                FROM indexed_files WHERE collection_id = ?
                """,
                (collection_id,),
            ).fetchone()
            img_vecs = c.execute(
                "SELECT COUNT(*) AS cnt FROM image_vectors WHERE collection_id = ?",
                (collection_id,),
            ).fetchone()["cnt"]
            doc_chunks = c.execute(
                "SELECT COUNT(*) AS cnt FROM document_chunks WHERE collection_id = ?",
                (collection_id,),
            ).fetchone()["cnt"]
            return {
                "total_files": int(counts["total_files"] or 0),
                "image_count": int(counts["image_count"] or 0),
                "document_count": int(counts["document_count"] or 0),
                "failed_count": int(counts["failed_count"] or 0),
                "missing_count": int(counts["missing_count"] or 0),
                "total_bytes": int(counts["total_bytes"] or 0),
                "image_vector_count": int(img_vecs or 0),
                "document_chunk_count": int(doc_chunks or 0),
                "total_vectors": int(img_vecs or 0) + int(doc_chunks or 0),
            }

        if conn is not None:
            return _query(conn)
        with self.connect() as c:
            return _query(c)

    def update_collection_models(
        self,
        collection_id: str,
        multimodal_model_id: str | None = None,
        text_model_id: str | None = None,
        vector_backend: str | None = None,
    ) -> dict[str, Any] | None:
        col = self.get_collection(collection_id)
        if not col:
            return None
        new_mm = multimodal_model_id or col["multimodal_model_id"]
        new_txt = text_model_id or col["text_model_id"]
        new_vb = vector_backend or col["vector_backend"]

        reasons: list[str] = []
        if new_mm != col["multimodal_model_id"] and col["image_vector_count"] > 0:
            reasons.append(f"Multimodal model changed ({col['multimodal_model_id']} -> {new_mm})")
        if new_txt != col["text_model_id"] and col["document_chunk_count"] > 0:
            reasons.append(f"Text model changed ({col['text_model_id']} -> {new_txt})")

        reindex_req = 1 if (reasons or col["reindex_required"]) else 0
        reason_str = "; ".join(reasons) if reasons else col["reindex_reason"]
        status = "needs_reindex" if reindex_req else col["index_status"]

        with self.connect() as conn:
            conn.execute(
                """
                UPDATE collections
                SET multimodal_model_id = ?, text_model_id = ?, vector_backend = ?,
                    reindex_required = ?, reindex_reason = ?, index_status = ?, updated_at = ?
                WHERE id = ?
                """,
                (new_mm, new_txt, new_vb, reindex_req, reason_str, status, time.time(), collection_id),
            )
        return self.get_collection(collection_id)

    def set_collection_status(
        self,
        collection_id: str,
        status: str,
        reindex_required: bool | None = None,
        reindex_reason: str | None = None,
        last_indexed_at: float | None = None,
    ) -> None:
        with self.connect() as conn:
            fields = ["index_status = ?", "updated_at = ?"]
            vals: list[Any] = [status, time.time()]
            if reindex_required is not None:
                fields.append("reindex_required = ?")
                vals.append(1 if reindex_required else 0)
            if reindex_reason is not None:
                fields.append("reindex_reason = ?")
                vals.append(reindex_reason)
            if last_indexed_at is not None:
                fields.append("last_indexed_at = ?")
                vals.append(last_indexed_at)
            vals.append(collection_id)
            conn.execute(f"UPDATE collections SET {', '.join(fields)} WHERE id = ?", vals)

    def delete_collection(self, collection_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute("DELETE FROM collections WHERE id = ?", (collection_id,))
            return cur.rowcount > 0

    # ---- Sources & Files ----
    def add_source(self, collection_id: str, source_path: str, source_type: str) -> dict[str, Any]:
        sid = str(uuid.uuid4())[:12]
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT OR IGNORE INTO collection_sources (id, collection_id, source_path, source_type, added_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (sid, collection_id, source_path, source_type, now),
            )
            row = conn.execute(
                "SELECT * FROM collection_sources WHERE collection_id = ? AND source_path = ?",
                (collection_id, source_path),
            ).fetchone()
            return dict(row)

    def remove_source(self, collection_id: str, source_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM collection_sources WHERE collection_id = ? AND id = ?",
                (collection_id, source_id),
            )
            return cur.rowcount > 0

    def list_files(
        self,
        collection_id: str,
        modality: str | None = None,
        status: str | None = None,
    ) -> list[dict[str, Any]]:
        query = "SELECT * FROM indexed_files WHERE collection_id = ?"
        params: list[Any] = [collection_id]
        if modality:
            query += " AND modality = ?"
            params.append(modality)
        if status:
            query += " AND status = ?"
            params.append(status)
        query += " ORDER BY file_name ASC"
        with self.connect() as conn:
            return [dict(r) for r in conn.execute(query, params).fetchall()]

    def get_file(self, file_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM indexed_files WHERE id = ?", (file_id,)).fetchone()
            return dict(row) if row else None

    def remove_file_from_index(self, collection_id: str, file_id: str) -> bool:
        with self.connect() as conn:
            cur = conn.execute(
                "DELETE FROM indexed_files WHERE collection_id = ? AND id = ?",
                (collection_id, file_id),
            )
            return cur.rowcount > 0

    def clear_collection_vectors_and_files(self, collection_id: str, keep_files: bool = False) -> None:
        with self.connect() as conn:
            conn.execute("DELETE FROM image_vectors WHERE collection_id = ?", (collection_id,))
            conn.execute("DELETE FROM document_chunks WHERE collection_id = ?", (collection_id,))
            if not keep_files:
                conn.execute("DELETE FROM indexed_files WHERE collection_id = ?", (collection_id,))

    # ---- Search History ----
    def record_search(
        self,
        collection_id: str | None,
        search_type: str,
        query_text: str,
        result_count: int,
        latency_ms: float,
        top_score: float | None,
    ) -> None:
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO search_history (id, collection_id, search_type, query_text, result_count, latency_ms, top_score, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (str(uuid.uuid4())[:12], collection_id, search_type, query_text, result_count, latency_ms, top_score, time.time()),
            )

    def list_search_history(self, limit: int = 30) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM search_history ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    # ---- Indexing Jobs ----
    def list_jobs(self, collection_id: str | None = None, limit: int = 25) -> list[dict[str, Any]]:
        with self.connect() as conn:
            if collection_id:
                rows = conn.execute(
                    "SELECT * FROM indexing_jobs WHERE collection_id = ? ORDER BY started_at DESC LIMIT ?",
                    (collection_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM indexing_jobs ORDER BY started_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                try:
                    d["errors"] = json.loads(d.get("error_log_json") or "[]")
                except Exception:
                    d["errors"] = []
                out.append(d)
            return out

    # ---- Evaluation Runs ----
    def save_evaluation_run(
        self,
        name: str,
        category: str,
        model_id: str,
        config: dict[str, Any],
        metrics: dict[str, Any],
        per_query: list[dict[str, Any]],
    ) -> dict[str, Any]:
        eid = str(uuid.uuid4())[:12]
        now = time.time()
        with self.connect() as conn:
            conn.execute(
                """
                INSERT INTO evaluation_runs (id, name, category, model_id, config_json, metrics_json, per_query_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eid, name, category, model_id, json.dumps(config), json.dumps(metrics), json.dumps(per_query), now),
            )
        return self.get_evaluation_run(eid)  # type: ignore[return-value]

    def get_evaluation_run(self, eval_id: str) -> dict[str, Any] | None:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM evaluation_runs WHERE id = ?", (eval_id,)).fetchone()
            if not row:
                return None
            d = dict(row)
            d["config"] = json.loads(d.pop("config_json"))
            d["metrics"] = json.loads(d.pop("metrics_json"))
            d["per_query"] = json.loads(d.pop("per_query_json"))
            return d

    def list_evaluation_runs(self, limit: int = 25) -> list[dict[str, Any]]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM evaluation_runs ORDER BY created_at DESC LIMIT ?",
                (limit,),
            ).fetchall()
            out = []
            for r in rows:
                d = dict(r)
                d["config"] = json.loads(d.pop("config_json"))
                d["metrics"] = json.loads(d.pop("metrics_json"))
                d["per_query"] = json.loads(d.pop("per_query_json"))
                out.append(d)
            return out

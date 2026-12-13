"""Incremental & full indexing pipeline with cancellation, retry, and telemetry."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from app.config import RuntimeSettings, load_settings
from app.indexing.discovery import DiscoveredFile, discover_from_sources
from app.indexing.parsers import compute_sha256, parse_and_thumbnail_image, parse_document
from app.indexing.vector_index import PersistentVectorStore, delete_collection_index_files
from app.models.runtime import EmbeddingRuntime
from app.storage.database import StudioDatabase


@dataclass
class LiveJobProgress:
    job_id: str
    collection_id: str
    status: str  # queued | running | completed | cancelled | failed
    phase: str
    total_files: int = 0
    processed_files: int = 0
    indexed_files: int = 0
    skipped_files: int = 0
    failed_files: int = 0
    missing_files: int = 0
    chunks_created: int = 0
    started_at: float = 0.0
    elapsed_sec: float = 0.0
    files_per_sec: float = 0.0
    images_per_sec: float = 0.0
    chunks_per_sec: float = 0.0
    peak_vram_mb: float = 0.0
    peak_ram_mb: float = 0.0
    device_used: str = "cpu"
    errors: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class IndexingPipeline:
    """Orchestrates incremental indexing, re-indexing, failed file retries, and cancellation."""

    def __init__(self, db: StudioDatabase, runtime: EmbeddingRuntime) -> None:
        self.db = db
        self.runtime = runtime
        self._lock = threading.Lock()
        self._cancel_flags: dict[str, threading.Event] = {}
        self._live_progress: dict[str, LiveJobProgress] = {}
        self._workers: dict[str, threading.Thread] = {}

    def get_progress(self, collection_id: str) -> dict[str, Any] | None:
        with self._lock:
            live = self._live_progress.get(collection_id)
            if live:
                data = live.to_dict()
                if live.status == "running" and live.started_at > 0:
                    data["elapsed_sec"] = round(time.perf_counter() - live.started_at, 2)
                return data
        jobs = self.db.list_jobs(collection_id=collection_id, limit=1)
        return jobs[0] if jobs else None

    def cancel(self, collection_id: str) -> bool:
        with self._lock:
            ev = self._cancel_flags.get(collection_id)
            if ev:
                ev.set()
                return True
        return False

    def is_running(self, collection_id: str) -> bool:
        with self._lock:
            t = self._workers.get(collection_id)
            return bool(t and t.is_alive())

    def start_async(
        self,
        collection_id: str,
        mode: str = "incremental",  # incremental | reindex | retry_failed
        settings: RuntimeSettings | None = None,
    ) -> dict[str, Any]:
        if self.is_running(collection_id):
            raise RuntimeError("Indexing is already running for this collection.")

        col = self.db.get_collection(collection_id)
        if not col:
            raise ValueError(f"Collection not found: {collection_id}")

        cancel_ev = threading.Event()
        job_id = str(uuid.uuid4())[:12]
        prog = LiveJobProgress(
            job_id=job_id,
            collection_id=collection_id,
            status="queued",
            phase="initializing",
            started_at=time.perf_counter(),
        )
        with self._lock:
            self._cancel_flags[collection_id] = cancel_ev
            self._live_progress[collection_id] = prog

        worker = threading.Thread(
            target=self._run_worker,
            args=(collection_id, job_id, mode, settings or load_settings(), cancel_ev),
            daemon=True,
            name=f"index-{collection_id}",
        )
        with self._lock:
            self._workers[collection_id] = worker
        worker.start()
        return prog.to_dict()

    def run_sync(
        self,
        collection_id: str,
        mode: str = "incremental",
        settings: RuntimeSettings | None = None,
    ) -> dict[str, Any]:
        cancel_ev = threading.Event()
        job_id = str(uuid.uuid4())[:12]
        prog = LiveJobProgress(
            job_id=job_id,
            collection_id=collection_id,
            status="running",
            phase="initializing",
            started_at=time.perf_counter(),
        )
        with self._lock:
            self._cancel_flags[collection_id] = cancel_ev
            self._live_progress[collection_id] = prog
        self._run_worker(collection_id, job_id, mode, settings or load_settings(), cancel_ev)
        return self.get_progress(collection_id) or prog.to_dict()

    def _run_worker(
        self,
        collection_id: str,
        job_id: str,
        mode: str,
        settings: RuntimeSettings,
        cancel_ev: threading.Event,
    ) -> None:
        t0 = time.perf_counter()
        wall_start = time.time()
        proc = psutil.Process(os.getpid())
        peak_ram_mb = proc.memory_info().rss / (1024 * 1024)
        peak_vram_mb = 0.0
        embed_latencies: list[float] = []
        images_embedded = 0
        chunks_embedded = 0
        device_used = "cpu"

        prog = self._live_progress[collection_id]
        prog.status = "running"
        prog.started_at = t0

        self.db.set_collection_status(collection_id, "indexing")
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO indexing_jobs (id, collection_id, status, started_at)
                VALUES (?, ?, 'running', ?)
                """,
                (job_id, collection_id, wall_start),
            )

        try:
            col = self.db.get_collection(collection_id)
            if not col:
                raise ValueError(f"Collection {collection_id} disappeared.")

            mm_model_id = col["multimodal_model_id"]
            txt_model_id = col["text_model_id"]
            mm_spec = self.runtime.model_manager.get_spec(mm_model_id)
            txt_spec = self.runtime.model_manager.get_spec(txt_model_id)
            if not mm_spec or not txt_spec:
                raise ValueError("Selected embedding model not found in catalog.")

            if mode == "reindex":
                delete_collection_index_files(collection_id)
                self.db.clear_collection_vectors_and_files(collection_id, keep_files=False)

            img_store = PersistentVectorStore(collection_id, "images")
            doc_store = PersistentVectorStore(collection_id, "docs")

            # 1. Discover files from user-selected sources
            prog.phase = "discovering"
            discovered, disc_warnings = discover_from_sources(
                col["sources"], allowed_modality=col["modality"]
            )
            for w in disc_warnings:
                prog.errors.append({"file": w["path"], "error": w["error"]})

            disc_by_path = {str(d.path): d for d in discovered}
            existing_rows = self.db.list_files(collection_id)
            existing_by_path = {r["file_path"]: r for r in existing_rows}

            # 2. Detect missing / removed / modified / unchanged files
            prog.phase = "diffing"
            missing_ids: list[str] = []
            modified_ids: list[str] = []
            unchanged_image_ids: set[str] = set()
            unchanged_doc_ids: set[str] = set()
            to_process: list[DiscoveredFile] = []

            for fpath, row in existing_by_path.items():
                if fpath not in disc_by_path or not Path(fpath).exists():
                    missing_ids.append(row["id"])
                    prog.missing_files += 1

            for dfile in discovered:
                fpath = str(dfile.path)
                prev = existing_by_path.get(fpath)
                expected_model = mm_model_id if dfile.modality == "image" else txt_model_id

                if mode == "retry_failed":
                    if prev and prev["status"] == "failed":
                        modified_ids.append(prev["id"])
                        to_process.append(dfile)
                    elif prev and prev["status"] == "indexed" and prev["model_id"] == expected_model:
                        if dfile.modality == "image":
                            unchanged_image_ids.add(prev["id"])
                        else:
                            unchanged_doc_ids.add(prev["id"])
                        prog.skipped_files += 1
                    elif not prev:
                        to_process.append(dfile)
                    continue

                if prev and prev["status"] == "indexed" and prev["model_id"] == expected_model:
                    if prev["file_size"] == dfile.size and abs(prev["mtime"] - dfile.mtime) < 1e-3:
                        if dfile.modality == "image":
                            unchanged_image_ids.add(prev["id"])
                        else:
                            unchanged_doc_ids.add(prev["id"])
                        prog.skipped_files += 1
                        continue
                    # Mtime changed -> verify sha256 before re-embedding
                    try:
                        sha = compute_sha256(dfile.path)
                        if sha == prev["sha256"]:
                            with self.db.connect() as conn:
                                conn.execute(
                                    "UPDATE indexed_files SET mtime = ? WHERE id = ?",
                                    (dfile.mtime, prev["id"]),
                                )
                            if dfile.modality == "image":
                                unchanged_image_ids.add(prev["id"])
                            else:
                                unchanged_doc_ids.add(prev["id"])
                            prog.skipped_files += 1
                            continue
                    except Exception:
                        pass
                if prev:
                    modified_ids.append(prev["id"])
                to_process.append(dfile)

            prog.total_files = len(discovered)
            prog.processed_files = prog.skipped_files

            # Mark missing files and drop stale modified rows + compact unchanged vectors if needed
            if missing_ids:
                with self.db.connect() as conn:
                    for fid in missing_ids:
                        conn.execute(
                            "UPDATE indexed_files SET status = 'missing', error_message = 'Source file missing from disk' WHERE id = ?",
                            (fid,),
                        )
                        conn.execute("DELETE FROM image_vectors WHERE file_id = ?", (fid,))
                        conn.execute("DELETE FROM document_chunks WHERE file_id = ?", (fid,))

            if modified_ids:
                with self.db.connect() as conn:
                    for fid in modified_ids:
                        conn.execute("DELETE FROM indexed_files WHERE id = ?", (fid,))

            if missing_ids or modified_ids:
                self._compact_vector_stores(
                    collection_id=collection_id,
                    img_store=img_store,
                    doc_store=doc_store,
                    mm_model_id=mm_model_id,
                    mm_dim=mm_spec.dimension,
                    txt_model_id=txt_model_id,
                    txt_dim=txt_spec.dimension,
                    backend=col["vector_backend"],
                )

            # 3. Process images in batches
            image_queue = [d for d in to_process if d.modality == "image"]
            doc_queue = [d for d in to_process if d.modality == "document"]

            batch_sz = max(1, settings.batch_size)
            if image_queue and not cancel_ev.is_set():
                prog.phase = "embedding_images"
                for start in range(0, len(image_queue), batch_sz):
                    if cancel_ev.is_set():
                        break
                    chunk_files = image_queue[start : start + batch_sz]
                    valid_paths: list[Path] = []
                    valid_meta: list[tuple[DiscoveredFile, str, Any]] = []

                    for dfile in chunk_files:
                        if cancel_ev.is_set():
                            break
                        fid = str(uuid.uuid4())[:12]
                        try:
                            parsed = parse_and_thumbnail_image(
                                dfile.path, collection_id=collection_id, file_id=fid
                            )
                            valid_paths.append(dfile.path)
                            valid_meta.append((dfile, fid, parsed))
                        except Exception as exc:
                            prog.failed_files += 1
                            prog.processed_files += 1
                            err_msg = f"{type(exc).__name__}: {exc}"
                            prog.errors.append({"file": str(dfile.path), "error": err_msg})
                            self._record_failed_file(collection_id, fid, dfile, mm_model_id, err_msg)

                    if valid_paths:
                        vecs, stats = self.runtime.embed_images(valid_paths, mm_model_id, settings)
                        embed_latencies.append(float(stats.get("latency_ms", 0.0)))
                        peak_vram_mb = max(peak_vram_mb, float(stats.get("peak_vram_mb", 0.0)))
                        device_used = str(stats.get("device", device_used))
                        start_slot, _ = img_store.append_vectors(
                            vecs,
                            model_id=mm_model_id,
                            dimension=mm_spec.dimension,
                            backend=col["vector_backend"],
                        )
                        with self.db.connect() as conn:
                            now_ts = time.time()
                            for offset, (dfile, fid, parsed) in enumerate(valid_meta):
                                conn.execute(
                                    """
                                    INSERT INTO indexed_files (
                                        id, collection_id, file_path, file_name, extension, modality,
                                        file_size, mtime, sha256, phash, dhash, width, height,
                                        thumbnail_path, page_count, status, error_message, model_id, indexed_at
                                    ) VALUES (?, ?, ?, ?, ?, 'image', ?, ?, ?, ?, ?, ?, ?, ?, 0, 'indexed', '', ?, ?)
                                    """,
                                    (
                                        fid,
                                        collection_id,
                                        str(dfile.path),
                                        dfile.path.name,
                                        dfile.extension,
                                        dfile.size,
                                        dfile.mtime,
                                        parsed.sha256,
                                        parsed.phash,
                                        parsed.dhash,
                                        parsed.width,
                                        parsed.height,
                                        parsed.thumbnail_path,
                                        mm_model_id,
                                        now_ts,
                                    ),
                                )
                                conn.execute(
                                    """
                                    INSERT INTO image_vectors (id, collection_id, file_id, vector_slot, model_id, dimension)
                                    VALUES (?, ?, ?, ?, ?, ?)
                                    """,
                                    (str(uuid.uuid4())[:12], collection_id, fid, start_slot + offset, mm_model_id, mm_spec.dimension),
                                )
                        images_embedded += len(valid_paths)
                        prog.indexed_files += len(valid_paths)
                        prog.processed_files += len(valid_paths)

                    peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / (1024 * 1024))
                    prog.peak_ram_mb = round(peak_ram_mb, 2)
                    prog.peak_vram_mb = round(peak_vram_mb, 2)
                    prog.device_used = device_used

            # 4. Process documents
            if doc_queue and not cancel_ev.is_set():
                prog.phase = "embedding_documents"
                for dfile in doc_queue:
                    if cancel_ev.is_set():
                        break
                    fid = str(uuid.uuid4())[:12]
                    try:
                        parsed_doc = parse_document(
                            dfile.path,
                            chunk_size=settings.chunk_size,
                            chunk_overlap=settings.chunk_overlap,
                        )
                        if not parsed_doc.chunks:
                            raise ValueError("Document yielded no extractable text.")

                        texts = [c.text for c in parsed_doc.chunks]
                        vecs, stats = self.runtime.embed_texts(texts, txt_model_id, settings, is_query=False)
                        embed_latencies.append(float(stats.get("latency_ms", 0.0)))
                        peak_vram_mb = max(peak_vram_mb, float(stats.get("peak_vram_mb", 0.0)))
                        device_used = str(stats.get("device", device_used))

                        start_slot, _ = doc_store.append_vectors(
                            vecs,
                            model_id=txt_model_id,
                            dimension=txt_spec.dimension,
                            backend=col["vector_backend"],
                        )
                        with self.db.connect() as conn:
                            now_ts = time.time()
                            conn.execute(
                                """
                                INSERT INTO indexed_files (
                                    id, collection_id, file_path, file_name, extension, modality,
                                    file_size, mtime, sha256, phash, dhash, width, height,
                                    thumbnail_path, page_count, status, error_message, model_id, indexed_at
                                ) VALUES (?, ?, ?, ?, ?, 'document', ?, ?, ?, '', '', 0, 0, '', ?, 'indexed', '', ?, ?)
                                """,
                                (
                                    fid,
                                    collection_id,
                                    str(dfile.path),
                                    dfile.path.name,
                                    dfile.extension,
                                    dfile.size,
                                    dfile.mtime,
                                    parsed_doc.sha256,
                                    parsed_doc.page_count,
                                    txt_model_id,
                                    now_ts,
                                ),
                            )
                            for offset, ch in enumerate(parsed_doc.chunks):
                                conn.execute(
                                    """
                                    INSERT INTO document_chunks (
                                        id, collection_id, file_id, chunk_index, page_number,
                                        text, vector_slot, model_id, dimension
                                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                                    """,
                                    (
                                        str(uuid.uuid4())[:12],
                                        collection_id,
                                        fid,
                                        ch.chunk_index,
                                        ch.page_number,
                                        ch.text,
                                        start_slot + offset,
                                        txt_model_id,
                                        txt_spec.dimension,
                                    ),
                                )
                        chunks_embedded += len(parsed_doc.chunks)
                        prog.chunks_created += len(parsed_doc.chunks)
                        prog.indexed_files += 1
                    except Exception as exc:
                        prog.failed_files += 1
                        err_msg = f"{type(exc).__name__}: {exc}"
                        prog.errors.append({"file": str(dfile.path), "error": err_msg})
                        self._record_failed_file(collection_id, fid, dfile, txt_model_id, err_msg)

                    prog.processed_files += 1
                    peak_ram_mb = max(peak_ram_mb, proc.memory_info().rss / (1024 * 1024))
                    prog.peak_ram_mb = round(peak_ram_mb, 2)
                    prog.peak_vram_mb = round(peak_vram_mb, 2)
                    prog.device_used = device_used

            duration = max(0.001, time.perf_counter() - t0)
            final_status = "cancelled" if cancel_ev.is_set() else "completed"
            prog.status = final_status
            prog.phase = "finished"
            prog.elapsed_sec = round(duration, 3)
            prog.files_per_sec = round(prog.indexed_files / duration, 2)
            prog.images_per_sec = round(images_embedded / duration, 2)
            prog.chunks_per_sec = round(chunks_embedded / duration, 2)
            prog.peak_ram_mb = round(peak_ram_mb, 2)
            prog.peak_vram_mb = round(peak_vram_mb, 2)
            prog.device_used = device_used

            avg_lat = round(sum(embed_latencies) / len(embed_latencies), 2) if embed_latencies else 0.0
            with self.db.connect() as conn:
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = ?, total_files = ?, processed_files = ?, indexed_files = ?,
                        skipped_files = ?, failed_files = ?, missing_files = ?, chunks_created = ?,
                        finished_at = ?, duration_sec = ?, files_per_sec = ?, images_per_sec = ?,
                        chunks_per_sec = ?, avg_embed_latency_ms = ?, peak_vram_mb = ?, peak_ram_mb = ?,
                        device_used = ?, error_log_json = ?
                    WHERE id = ?
                    """,
                    (
                        final_status,
                        prog.total_files,
                        prog.processed_files,
                        prog.indexed_files,
                        prog.skipped_files,
                        prog.failed_files,
                        prog.missing_files,
                        prog.chunks_created,
                        time.time(),
                        prog.elapsed_sec,
                        prog.files_per_sec,
                        prog.images_per_sec,
                        prog.chunks_per_sec,
                        avg_lat,
                        prog.peak_vram_mb,
                        prog.peak_ram_mb,
                        prog.device_used,
                        json.dumps(prog.errors[:100]),
                        job_id,
                    ),
                )

            self.db.set_collection_status(
                collection_id,
                "ready" if final_status == "completed" else "idle",
                reindex_required=False,
                reindex_reason="",
                last_indexed_at=time.time(),
            )

        except Exception as exc:
            duration = max(0.001, time.perf_counter() - t0)
            prog.status = "failed"
            prog.phase = "error"
            prog.elapsed_sec = round(duration, 3)
            prog.errors.append({"file": "pipeline", "error": str(exc)})
            with self.db.connect() as conn:
                conn.execute(
                    """
                    UPDATE indexing_jobs
                    SET status = 'failed', finished_at = ?, duration_sec = ?, error_log_json = ?
                    WHERE id = ?
                    """,
                    (time.time(), prog.elapsed_sec, json.dumps(prog.errors[:100]), job_id),
                )
            self.db.set_collection_status(collection_id, "error")

    def _record_failed_file(
        self,
        collection_id: str,
        file_id: str,
        dfile: DiscoveredFile,
        model_id: str,
        error_msg: str,
    ) -> None:
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO indexed_files (
                    id, collection_id, file_path, file_name, extension, modality,
                    file_size, mtime, sha256, status, error_message, model_id, indexed_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, '', 'failed', ?, ?, ?)
                """,
                (
                    file_id,
                    collection_id,
                    str(dfile.path),
                    dfile.path.name,
                    dfile.extension,
                    dfile.modality,
                    dfile.size,
                    dfile.mtime,
                    error_msg,
                    model_id,
                    time.time(),
                ),
            )

    def _compact_vector_stores(
        self,
        collection_id: str,
        img_store: PersistentVectorStore,
        doc_store: PersistentVectorStore,
        mm_model_id: str,
        mm_dim: int,
        txt_model_id: str,
        txt_dim: int,
        backend: str,
    ) -> None:
        """Compact image & doc vector stores so vector slots stay contiguous after removals."""
        with self.db.connect() as conn:
            img_rows = conn.execute(
                "SELECT id, vector_slot FROM image_vectors WHERE collection_id = ? ORDER BY vector_slot ASC",
                (collection_id,),
            ).fetchall()
            if img_rows:
                vecs = img_store.load_vectors()
                if vecs.shape[0] > 0:
                    keep_slots = [int(r["vector_slot"]) for r in img_rows if int(r["vector_slot"]) < vecs.shape[0]]
                    kept = vecs[keep_slots] if keep_slots else np.zeros((0, mm_dim), dtype=np.float32)
                    img_store.save(kept, model_id=mm_model_id, dimension=mm_dim, backend=backend)  # type: ignore[arg-type]
                    for new_slot, r in enumerate(img_rows):
                        conn.execute("UPDATE image_vectors SET vector_slot = ? WHERE id = ?", (new_slot, r["id"]))
            else:
                img_store.clear()

            doc_rows = conn.execute(
                "SELECT id, vector_slot FROM document_chunks WHERE collection_id = ? ORDER BY vector_slot ASC",
                (collection_id,),
            ).fetchall()
            if doc_rows:
                vecs = doc_store.load_vectors()
                if vecs.shape[0] > 0:
                    keep_slots = [int(r["vector_slot"]) for r in doc_rows if int(r["vector_slot"]) < vecs.shape[0]]
                    kept = vecs[keep_slots] if keep_slots else np.zeros((0, txt_dim), dtype=np.float32)
                    doc_store.save(kept, model_id=txt_model_id, dimension=txt_dim, backend=backend)  # type: ignore[arg-type]
                    for new_slot, r in enumerate(doc_rows):
                        conn.execute("UPDATE document_chunks SET vector_slot = ? WHERE id = ?", (new_slot, r["id"]))
            else:
                doc_store.clear()

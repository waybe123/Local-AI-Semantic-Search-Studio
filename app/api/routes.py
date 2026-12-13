"""FastAPI REST API routes for Local AI Semantic Search Studio."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.analytics.explorer import explore_collection, get_similar_image_suggestions
from app.analytics.reports import export_report
from app.config import (
    RuntimeSettings,
    get_data_dir,
    load_settings,
    save_settings,
)
from app.evaluation.datasets import ensure_sample_dataset, get_sample_dataset_dir
from app.evaluation.studio import EvaluationStudio
from app.hardware.analyzer import apply_inference_profile, detect_hardware
from app.indexing.discovery import validate_user_source_path
from app.indexing.pipeline import IndexingPipeline
from app.indexing.vector_index import PersistentVectorStore, delete_collection_index_files
from app.models.manager import ModelManager
from app.models.runtime import EmbeddingRuntime
from app.search.duplicates import detect_duplicates
from app.search.engine import SearchEngine
from app.storage.database import StudioDatabase


class AppContext:
    """Shared singleton services initialized on startup."""

    def __init__(self, db: StudioDatabase | None = None) -> None:
        self.db = db or StudioDatabase()
        self.model_manager = ModelManager()
        self.runtime = EmbeddingRuntime(self.model_manager)
        self.pipeline = IndexingPipeline(self.db, self.runtime)
        self.search_engine = SearchEngine(self.db, self.runtime)
        self.eval_studio = EvaluationStudio(self.db, self.runtime, self.pipeline, self.search_engine)


# ---- Pydantic Request Schemas ----
class CreateCollectionReq(BaseModel):
    name: str = Field(..., min_length=1, max_length=120)
    description: str = ""
    modality: Literal["mixed", "image", "document"] = "mixed"
    multimodal_model_id: str = "openclip-vit-b-32"
    text_model_id: str = "all-minilm-l6-v2"
    vector_backend: Literal["auto", "faiss_flat", "faiss_hnsw", "numpy_flat"] = "auto"


class UpdateCollectionModelsReq(BaseModel):
    multimodal_model_id: str | None = None
    text_model_id: str | None = None
    vector_backend: Literal["auto", "faiss_flat", "faiss_hnsw", "numpy_flat"] | None = None


class AddSourceReq(BaseModel):
    source_path: str
    source_type: Literal["folder", "file"] = "folder"


class StartIndexReq(BaseModel):
    mode: Literal["incremental", "reindex", "retry_failed"] = "incremental"


class TextImageSearchReq(BaseModel):
    collection_id: str
    query: str = Field(..., min_length=1, max_length=500)
    top_k: int = Field(default=24, ge=1, le=200)
    min_score: float = Field(default=-1.0, ge=-1.0, le=1.0)
    extensions: list[str] | None = None
    min_width: int = Field(default=0, ge=0)
    min_height: int = Field(default=0, ge=0)
    search_id: str | None = None


class DocumentSearchReq(BaseModel):
    collection_id: str
    query: str = Field(..., min_length=1, max_length=500)
    mode: Literal["hybrid", "semantic", "bm25"] = "hybrid"
    top_k: int = Field(default=15, ge=1, le=100)


class DuplicateScanReq(BaseModel):
    collection_id: str
    phash_max_distance: int = Field(default=6, ge=0, le=24)
    embedding_threshold: float = Field(default=0.93, ge=0.5, le=0.999)


class ImportModelReq(BaseModel):
    source_dir: str
    model_id: str
    display_name: str
    modalities: list[Literal["image", "text"]] = ["text"]
    dimension: int = Field(..., ge=32, le=4096)
    family: Literal["sentence_transformers", "openclip", "siglip"] = "sentence_transformers"
    license_name: str = "Local / Custom"


class RunEvalReq(BaseModel):
    category: Literal[
        "text_to_image",
        "image_to_image",
        "document_semantic",
        "document_bm25",
        "document_hybrid",
        "duplicate_detection",
    ]
    multimodal_model_id: str = "openclip-vit-b-32"
    text_model_id: str = "all-minilm-l6-v2"


class ExportReportReq(BaseModel):
    report_kind: str
    title: str
    format: Literal["json", "csv", "markdown", "html"] = "json"
    redact_paths: bool | None = None
    payload: dict[str, Any]


class ApplyProfileReq(BaseModel):
    profile: Literal["low_memory", "balanced", "high_throughput"]


def build_router(ctx: AppContext) -> APIRouter:
    router = APIRouter(prefix="/api")

    # ---- Health & Hardware ----
    @router.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "app": "Local AI Semantic Search Studio",
            "version": "1.0.0",
            "data_dir": str(get_data_dir()),
            "loaded_models": ctx.runtime.get_loaded_summary(),
        }

    @router.get("/hardware")
    def hardware_info() -> dict[str, Any]:
        return detect_hardware().to_dict()

    @router.get("/dashboard")
    def dashboard_overview() -> dict[str, Any]:
        hw = detect_hardware()
        cols = ctx.db.list_collections()
        models = ctx.model_manager.list_models_status()
        history = ctx.db.list_search_history(limit=10)
        jobs = ctx.db.list_jobs(limit=10)
        evals = ctx.db.list_evaluation_runs(limit=5)
        total_vectors = sum(c["total_vectors"] for c in cols)
        total_images = sum(c["image_count"] for c in cols)
        total_docs = sum(c["document_count"] for c in cols)
        return {
            "hardware": hw.to_dict(),
            "settings": load_settings().model_dump(),
            "summary": {
                "collections_count": len(cols),
                "total_images": total_images,
                "total_documents": total_docs,
                "total_vectors": total_vectors,
                "installed_models": sum(1 for m in models if m["installed"]),
                "loaded_models": ctx.runtime.get_loaded_summary(),
            },
            "collections": cols,
            "recent_searches": history,
            "recent_jobs": jobs,
            "recent_evals": evals,
        }

    # ---- Settings ----
    @router.get("/settings")
    def get_settings() -> dict[str, Any]:
        return load_settings().model_dump()

    @router.put("/settings")
    def update_settings(req: RuntimeSettings) -> dict[str, Any]:
        saved = save_settings(req)
        return saved.model_dump()

    @router.post("/settings/profile")
    def set_profile(req: ApplyProfileReq) -> dict[str, Any]:
        current = load_settings()
        updated = apply_inference_profile(current, req.profile)
        save_settings(updated)
        return updated.model_dump()

    # ---- Models ----
    @router.get("/models")
    def list_models() -> list[dict[str, Any]]:
        return ctx.model_manager.list_models_status()

    @router.post("/models/{model_id}/download")
    def download_model(model_id: str) -> dict[str, Any]:
        try:
            state = ctx.model_manager.download_model_async(model_id)
            return state.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/models/{model_id}/download-status")
    def download_status(model_id: str) -> dict[str, Any]:
        return ctx.model_manager.get_download_state(model_id).to_dict()

    @router.post("/models/{model_id}/verify")
    def verify_model(model_id: str) -> dict[str, Any]:
        return ctx.model_manager.verify_integrity(model_id)

    @router.post("/models/import")
    def import_model(req: ImportModelReq) -> dict[str, Any]:
        try:
            spec = ctx.model_manager.import_local_model(
                source_dir=req.source_dir,
                model_id=req.model_id,
                display_name=req.display_name,
                modalities=req.modalities,
                dimension=req.dimension,
                family=req.family,
                license_name=req.license_name,
            )
            return spec.to_dict()
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.delete("/models/{model_id}")
    def remove_model(model_id: str) -> dict[str, Any]:
        ctx.runtime.unload_model(model_id)
        removed = ctx.model_manager.remove_model(model_id)
        return {"removed": removed, "model_id": model_id}

    # ---- Collections ----
    @router.get("/collections")
    def list_collections() -> list[dict[str, Any]]:
        return ctx.db.list_collections()

    @router.post("/collections")
    def create_collection(req: CreateCollectionReq) -> dict[str, Any]:
        if not ctx.model_manager.get_spec(req.multimodal_model_id):
            raise HTTPException(status_code=400, detail="Invalid multimodal_model_id")
        if not ctx.model_manager.get_spec(req.text_model_id):
            raise HTTPException(status_code=400, detail="Invalid text_model_id")
        try:
            return ctx.db.create_collection(
                name=req.name,
                description=req.description,
                modality=req.modality,
                multimodal_model_id=req.multimodal_model_id,
                text_model_id=req.text_model_id,
                vector_backend=req.vector_backend,
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/collections/{collection_id}")
    def get_collection(collection_id: str) -> dict[str, Any]:
        col = ctx.db.get_collection(collection_id)
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")
        col["files"] = ctx.db.list_files(collection_id)
        img_store = PersistentVectorStore(collection_id, "images")
        doc_store = PersistentVectorStore(collection_id, "docs")
        col["index_meta"] = {
            "images": img_store.load_meta(),
            "docs": doc_store.load_meta(),
            "total_index_bytes": img_store.get_size_bytes() + doc_store.get_size_bytes(),
        }
        return col

    @router.put("/collections/{collection_id}/models")
    def update_collection_models(collection_id: str, req: UpdateCollectionModelsReq) -> dict[str, Any]:
        col = ctx.db.update_collection_models(
            collection_id,
            multimodal_model_id=req.multimodal_model_id,
            text_model_id=req.text_model_id,
            vector_backend=req.vector_backend,
        )
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")
        return col

    @router.post("/collections/{collection_id}/sources")
    def add_collection_source(collection_id: str, req: AddSourceReq) -> dict[str, Any]:
        col = ctx.db.get_collection(collection_id)
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")
        try:
            validated = validate_user_source_path(req.source_path)
            stype = "file" if validated.is_file() else "folder"
            return ctx.db.add_source(collection_id, str(validated), stype)
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.delete("/collections/{collection_id}/sources/{source_id}")
    def remove_collection_source(collection_id: str, source_id: str) -> dict[str, Any]:
        return {"removed": ctx.db.remove_source(collection_id, source_id)}

    @router.delete("/collections/{collection_id}/files/{file_id}")
    def remove_indexed_file(collection_id: str, file_id: str) -> dict[str, Any]:
        # Removes only from local index, never touches original file on disk
        removed = ctx.db.remove_file_from_index(collection_id, file_id)
        if removed:
            col = ctx.db.get_collection(collection_id)
            if col:
                mm_spec = ctx.model_manager.get_spec(col["multimodal_model_id"])
                txt_spec = ctx.model_manager.get_spec(col["text_model_id"])
                if mm_spec and txt_spec:
                    ctx.pipeline._compact_vector_stores(
                        collection_id,
                        PersistentVectorStore(collection_id, "images"),
                        PersistentVectorStore(collection_id, "docs"),
                        col["multimodal_model_id"],
                        mm_spec.dimension,
                        col["text_model_id"],
                        txt_spec.dimension,
                        col["vector_backend"],
                    )
        return {"removed": removed}

    @router.delete("/collections/{collection_id}")
    def delete_collection(collection_id: str) -> dict[str, Any]:
        if ctx.pipeline.is_running(collection_id):
            ctx.pipeline.cancel(collection_id)
        delete_collection_index_files(collection_id)
        thumb_dir = get_data_dir() / "thumbnails" / collection_id
        if thumb_dir.exists():
            shutil.rmtree(thumb_dir, ignore_errors=True)
        deleted = ctx.db.delete_collection(collection_id)
        return {"deleted": deleted, "original_files_untouched": True}

    @router.post("/collections/{collection_id}/validate")
    def validate_collection_index(collection_id: str) -> dict[str, Any]:
        col = ctx.db.get_collection(collection_id)
        if not col:
            raise HTTPException(status_code=404, detail="Collection not found")
        mm_spec = ctx.model_manager.get_spec(col["multimodal_model_id"])
        txt_spec = ctx.model_manager.get_spec(col["text_model_id"])
        img_store = PersistentVectorStore(collection_id, "images")
        doc_store = PersistentVectorStore(collection_id, "docs")
        return {
            "images": img_store.validate_consistency(
                col["image_vector_count"],
                col["multimodal_model_id"],
                mm_spec.dimension if mm_spec else 0,
            ),
            "documents": doc_store.validate_consistency(
                col["document_chunk_count"],
                col["text_model_id"],
                txt_spec.dimension if txt_spec else 0,
            ),
        }

    # ---- Indexing ----
    @router.post("/collections/{collection_id}/index")
    def start_indexing(collection_id: str, req: StartIndexReq) -> dict[str, Any]:
        try:
            return ctx.pipeline.start_async(collection_id, mode=req.mode, settings=load_settings())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except RuntimeError as exc:
            raise HTTPException(status_code=409, detail=str(exc))

    @router.post("/collections/{collection_id}/index/cancel")
    def cancel_indexing(collection_id: str) -> dict[str, Any]:
        return {"cancelled": ctx.pipeline.cancel(collection_id)}

    @router.get("/collections/{collection_id}/index/progress")
    def index_progress(collection_id: str) -> dict[str, Any]:
        prog = ctx.pipeline.get_progress(collection_id)
        return prog or {"status": "idle", "collection_id": collection_id}

    @router.get("/jobs")
    def list_jobs(collection_id: str | None = None) -> list[dict[str, Any]]:
        return ctx.db.list_jobs(collection_id=collection_id, limit=30)

    # ---- Sample Dataset Shortcut ----
    @router.post("/sample-dataset/setup")
    def setup_sample_collection() -> dict[str, Any]:
        gt = ensure_sample_dataset(force_rebuild=False)
        root = get_sample_dataset_dir()
        existing = {c["name"]: c for c in ctx.db.list_collections()}
        col_name = "Sample Demo Collection"
        if col_name in existing:
            col = existing[col_name]
        else:
            col = ctx.db.create_collection(
                name=col_name,
                description="Built-in synthetic multimodal test library (40 images + 24 technical notes).",
                modality="mixed",
            )
            ctx.db.add_source(col["id"], str(root / "images"), "folder")
            ctx.db.add_source(col["id"], str(root / "documents"), "folder")
        return {"collection": ctx.db.get_collection(col["id"]), "dataset": gt}

    # ---- Search ----
    @router.post("/search/text-to-image")
    def search_text_to_image(req: TextImageSearchReq) -> dict[str, Any]:
        try:
            return ctx.search_engine.text_to_image(
                collection_id=req.collection_id,
                query=req.query,
                top_k=req.top_k,
                min_score=req.min_score,
                extensions=req.extensions,
                min_width=req.min_width,
                min_height=req.min_height,
                search_id=req.search_id,
                settings=load_settings(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.post("/search/{search_id}/cancel")
    def cancel_search(search_id: str) -> dict[str, Any]:
        return {"cancelled": ctx.search_engine.cancel_search(search_id)}

    @router.post("/search/image-to-image")
    async def search_image_to_image(
        collection_id: str = Form(...),
        top_k: int = Form(24),
        min_score: float = Form(-1.0),
        file: UploadFile = File(...),
    ) -> dict[str, Any]:
        settings = load_settings()
        max_bytes = settings.max_upload_mb * 1024 * 1024
        content = await file.read()
        if len(content) > max_bytes:
            raise HTTPException(
                status_code=413,
                detail=f"Reference image exceeds max upload limit ({settings.max_upload_mb} MB).",
            )
        suffix = Path(file.filename or "query.png").suffix.lower() or ".png"
        if suffix not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
            raise HTTPException(status_code=400, detail="Unsupported image format for reference query.")

        tmp_dir = Path(tempfile.gettempdir()) / "lsss_uploads"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = tmp_dir / f"{uuid.uuid4().hex}{suffix}"
        try:
            tmp_path.write_bytes(content)
            return ctx.search_engine.image_to_image(
                collection_id=collection_id,
                reference_image_path=tmp_path,
                top_k=top_k,
                min_score=min_score,
                settings=settings,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        finally:
            if tmp_path.exists():
                tmp_path.unlink(missing_ok=True)

    @router.post("/search/documents")
    def search_documents(req: DocumentSearchReq) -> dict[str, Any]:
        try:
            return ctx.search_engine.search_documents(
                collection_id=req.collection_id,
                query=req.query,
                mode=req.mode,
                top_k=req.top_k,
                settings=load_settings(),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @router.get("/search/history")
    def search_history(limit: int = 30) -> list[dict[str, Any]]:
        return ctx.db.list_search_history(limit=limit)

    # ---- Duplicates & Explorer ----
    @router.post("/duplicates/scan")
    def scan_duplicates(req: DuplicateScanReq) -> dict[str, Any]:
        try:
            return detect_duplicates(
                ctx.db,
                collection_id=req.collection_id,
                phash_max_distance=req.phash_max_distance,
                embedding_threshold=req.embedding_threshold,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/explorer/{collection_id}")
    def collection_explorer(
        collection_id: str,
        extension: str | None = None,
        min_width: int = 0,
        min_height: int = 0,
        date_from: float | None = None,
        date_to: float | None = None,
    ) -> dict[str, Any]:
        try:
            return explore_collection(
                ctx.db,
                collection_id=collection_id,
                extension=extension,
                min_width=min_width,
                min_height=min_height,
                date_from=date_from,
                date_to=date_to,
            )
        except ValueError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @router.get("/explorer/{collection_id}/similar/{file_id}")
    def similar_suggestions(collection_id: str, file_id: str, top_k: int = 8) -> list[dict[str, Any]]:
        return get_similar_image_suggestions(ctx.db, collection_id, file_id, top_k=top_k)

    # ---- Evaluation Studio ----
    @router.get("/evaluations")
    def list_evaluations() -> list[dict[str, Any]]:
        return ctx.db.list_evaluation_runs(limit=30)

    @router.post("/evaluations/run")
    def run_evaluation(req: RunEvalReq) -> dict[str, Any]:
        try:
            return ctx.eval_studio.run_benchmark(
                category=req.category,
                multimodal_model_id=req.multimodal_model_id,
                text_model_id=req.text_model_id,
                settings=load_settings(),
            )
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # ---- Reports ----
    @router.post("/reports/export")
    def create_report(req: ExportReportReq) -> dict[str, Any]:
        settings = load_settings()
        redact = settings.redact_paths_in_exports if req.redact_paths is None else req.redact_paths
        return export_report(
            report_kind=req.report_kind,
            title=req.title,
            payload=req.payload,
            fmt=req.format,
            redact_paths=redact,
        )

    # ---- Safe File Thumbnails, Previews & Native OS Actions ----
    @router.get("/files/{file_id}/thumbnail")
    def get_thumbnail(file_id: str) -> FileResponse:
        row = ctx.db.get_file(file_id)
        if not row:
            raise HTTPException(status_code=404, detail="File record not found")
        tpath = Path(row["thumbnail_path"]) if row["thumbnail_path"] else None
        if tpath and tpath.exists():
            return FileResponse(str(tpath), media_type="image/jpeg")
        orig = Path(row["file_path"])
        if orig.exists() and row["modality"] == "image":
            return FileResponse(str(orig))
        raise HTTPException(status_code=404, detail="Thumbnail not found")

    @router.get("/files/{file_id}/preview")
    def get_original_image_preview(file_id: str) -> FileResponse:
        row = ctx.db.get_file(file_id)
        if not row:
            raise HTTPException(status_code=404, detail="File record not found")
        orig = Path(row["file_path"])
        if not orig.exists():
            raise HTTPException(status_code=404, detail="Original file missing on disk")
        return FileResponse(str(orig))

    @router.post("/files/{file_id}/reveal")
    def reveal_file_in_explorer(file_id: str) -> dict[str, Any]:
        row = ctx.db.get_file(file_id)
        if not row:
            raise HTTPException(status_code=404, detail="File record not found")
        orig = Path(row["file_path"])
        if not orig.exists():
            raise HTTPException(status_code=404, detail="File no longer exists on disk")
        if os.name == "nt":
            subprocess.Popen(["explorer.exe", f"/select,{orig}"])
        return {"revealed": True, "file_path": str(orig)}

    @router.post("/system/browse-folder")
    def browse_folder_dialog() -> dict[str, Any]:
        """Open native Windows folder picker locally on localhost."""
        if os.name != "nt":
            return {"path": None}
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askdirectory(title="Select Folder to Add to Collection")
            root.destroy()
            return {"path": selected or None}
        except Exception:
            return {"path": None}

    @router.post("/system/browse-files")
    def browse_files_dialog() -> dict[str, Any]:
        """Open native Windows multi-file picker locally on localhost."""
        if os.name != "nt":
            return {"paths": []}
        try:
            import tkinter as tk
            from tkinter import filedialog

            root = tk.Tk()
            root.withdraw()
            root.attributes("-topmost", True)
            selected = filedialog.askopenfilenames(
                title="Select Images or Documents",
                filetypes=[
                    ("Supported Files", "*.jpg *.jpeg *.png *.webp *.bmp *.txt *.md *.markdown *.pdf *.docx"),
                    ("Images", "*.jpg *.jpeg *.png *.webp *.bmp"),
                    ("Documents", "*.txt *.md *.markdown *.pdf *.docx"),
                ],
            )
            root.destroy()
            return {"paths": list(selected)}
        except Exception:
            return {"paths": []}

    return router

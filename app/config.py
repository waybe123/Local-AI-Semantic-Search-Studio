"""Application configuration and portable directory layout."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

# Ensure Hugging Face Hub downloads reliably over standard HTTPS on Windows
# without Xet stalls or symlink warnings for non-admin Windows users.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def get_base_dir() -> Path:
    """Return the application root directory (works in dev and PyInstaller portable)."""
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def get_resource_dir() -> Path:
    """Return bundled read-only resources root (for frontend dist & assets)."""
    if getattr(sys, "frozen", False) and hasattr(sys, "_MEIPASS"):
        return Path(sys._MEIPASS)  # type: ignore[attr-defined]
    return get_base_dir()


def get_data_dir() -> Path:
    """Return local persistent data directory inside the portable folder or env override."""
    override = os.environ.get("LSSS_DATA_DIR")
    if override:
        p = Path(override).expanduser().resolve()
    else:
        p = get_base_dir() / "data"
    p.mkdir(parents=True, exist_ok=True)
    return p


class RuntimeSettings(BaseModel):
    """User-configurable inference, indexing, and security settings."""

    host: str = "127.0.0.1"
    port: int = 8420
    device_preference: Literal["auto", "cuda", "cpu"] = "auto"
    inference_profile: Literal["low_memory", "balanced", "high_throughput"] = "balanced"
    batch_size: int = Field(default=16, ge=1, le=256)
    image_resolution: int = Field(default=224, ge=128, le=768)
    precision: Literal["fp16", "fp32"] = "fp16"
    cpu_threads: int = Field(default=4, ge=1, le=64)
    max_text_length: int = Field(default=256, ge=32, le=512)
    chunk_size: int = Field(default=500, ge=150, le=2000)
    chunk_overlap: int = Field(default=80, ge=0, le=500)
    vector_index_backend: Literal["auto", "faiss_flat", "faiss_hnsw", "numpy_flat"] = "auto"
    keep_model_in_memory: bool = True
    max_upload_mb: int = Field(default=25, ge=1, le=100)
    redact_paths_in_exports: bool = False
    active_multimodal_model: str = "openclip-vit-b-32"
    active_text_model: str = "all-minilm-l6-v2"


SUPPORTED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SUPPORTED_DOCUMENT_EXTENSIONS = {".txt", ".md", ".markdown", ".pdf", ".docx"}
SUPPORTED_EXTENSIONS = SUPPORTED_IMAGE_EXTENSIONS | SUPPORTED_DOCUMENT_EXTENSIONS


def get_models_dir() -> Path:
    p = get_data_dir() / "models"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_indexes_dir() -> Path:
    p = get_data_dir() / "indexes"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_thumbnails_dir() -> Path:
    p = get_data_dir() / "thumbnails"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_exports_dir() -> Path:
    p = get_data_dir() / "exports"
    p.mkdir(parents=True, exist_ok=True)
    return p


def get_db_path() -> Path:
    return get_data_dir() / "studio.db"


def get_settings_path() -> Path:
    return get_data_dir() / "settings.json"


def load_settings() -> RuntimeSettings:
    path = get_settings_path()
    if path.exists():
        try:
            return RuntimeSettings.model_validate_json(path.read_text(encoding="utf-8"))
        except Exception:
            pass
    settings = RuntimeSettings()
    save_settings(settings)
    return settings


def save_settings(settings: RuntimeSettings) -> RuntimeSettings:
    path = get_settings_path()
    path.write_text(settings.model_dump_json(indent=2), encoding="utf-8")
    return settings

"""Adaptive model inference runtime with GPU/CPU fallback and OOM protection."""

from __future__ import annotations

import gc
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from app.config import RuntimeSettings
from app.hardware.analyzer import resolve_execution_device
from app.models.catalog import ModelSpec
from app.models.manager import ModelManager


@dataclass
class LoadedModelHandle:
    model_id: str
    spec: ModelSpec
    device: str
    precision: str
    backend_kind: str  # openclip | sentence_transformers
    model: Any
    preprocess: Any = None
    tokenizer: Any = None
    loaded_at: float = 0.0


class EmbeddingRuntime:
    """Thread-safe embedding runtime supporting CUDA fp16/fp32 and automatic CPU fallback."""

    def __init__(self, model_manager: ModelManager) -> None:
        self.model_manager = model_manager
        self._lock = threading.Lock()
        self._loaded: dict[str, LoadedModelHandle] = {}
        self.last_peak_vram_mb: float = 0.0
        self.last_device_used: str = "cpu"

    def unload_all(self) -> None:
        with self._lock:
            self._loaded.clear()
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def unload_model(self, model_id: str) -> None:
        with self._lock:
            keys = [k for k in self._loaded if k.startswith(f"{model_id}::")]
            for k in keys:
                del self._loaded[k]
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    def get_loaded_summary(self) -> list[dict[str, Any]]:
        with self._lock:
            return [
                {
                    "model_id": h.model_id,
                    "device": h.device,
                    "precision": h.precision,
                    "backend_kind": h.backend_kind,
                    "loaded_at": h.loaded_at,
                }
                for h in self._loaded.values()
            ]

    def _get_or_load(self, model_id: str, settings: RuntimeSettings, force_cpu: bool = False) -> LoadedModelHandle:
        spec = self.model_manager.get_spec(model_id)
        if not spec:
            raise ValueError(f"Unknown embedding model: {model_id}")

        device = "cpu" if force_cpu else resolve_execution_device(settings.device_preference)
        precision = "fp32" if device == "cpu" else settings.precision
        cache_key = f"{model_id}::{device}::{precision}"

        with self._lock:
            if cache_key in self._loaded:
                return self._loaded[cache_key]

        # Configure CPU threads
        import torch
        torch.set_num_threads(max(1, settings.cpu_threads))

        mdir = self.model_manager.model_dir(model_id)
        if not self.model_manager.is_installed(model_id):
            # Auto-download locally on first use if requested by pipeline/test
            self.model_manager.download_model_sync(model_id, spec)

        if spec.family in {"openclip", "siglip"}:
            import open_clip

            cache_dir = mdir / "openclip_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            model, _, preprocess = open_clip.create_model_and_transforms(
                spec.repo_or_arch,
                pretrained=spec.pretrained,
                cache_dir=str(cache_dir),
                device=device,
                precision="fp16" if (device == "cuda" and precision == "fp16") else "fp32",
            )
            model.eval()
            tokenizer = open_clip.get_tokenizer(spec.repo_or_arch)
            handle = LoadedModelHandle(
                model_id=model_id,
                spec=spec,
                device=device,
                precision=precision,
                backend_kind="openclip",
                model=model,
                preprocess=preprocess,
                tokenizer=tokenizer,
                loaded_at=time.time(),
            )
        else:
            from sentence_transformers import SentenceTransformer

            local_path = str(mdir) if mdir.exists() and any(mdir.iterdir()) else spec.repo_or_arch
            st_model = SentenceTransformer(
                local_path,
                device=device,
                trust_remote_code=False,
            )
            st_model.max_seq_length = min(
                int(getattr(st_model, "max_seq_length", 512) or 512),
                settings.max_text_length,
            )
            if device == "cuda" and precision == "fp16":
                try:
                    st_model.half()
                except Exception:
                    precision = "fp32"
            handle = LoadedModelHandle(
                model_id=model_id,
                spec=spec,
                device=device,
                precision=precision,
                backend_kind="sentence_transformers",
                model=st_model,
                loaded_at=time.time(),
            )

        with self._lock:
            if not settings.keep_model_in_memory:
                self._loaded.clear()
            self._loaded[cache_key] = handle
        return handle

    def _track_vram(self, device: str) -> None:
        self.last_device_used = device
        if device.startswith("cuda"):
            try:
                import torch
                peak_mb = torch.cuda.max_memory_allocated(0) / (1024 * 1024)
                self.last_peak_vram_mb = max(self.last_peak_vram_mb, round(peak_mb, 2))
            except Exception:
                pass

    def embed_images(
        self,
        image_paths: list[Path],
        model_id: str,
        settings: RuntimeSettings,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Embed a list of images with adaptive batching and automatic CUDA OOM -> CPU fallback."""
        if not image_paths:
            spec = self.model_manager.get_spec(model_id)
            dim = spec.dimension if spec else 512
            return np.zeros((0, dim), dtype=np.float32), {"device": "none", "latency_ms": 0.0, "peak_vram_mb": 0.0}

        t0 = time.perf_counter()
        batch_size = max(1, settings.batch_size)
        force_cpu = settings.device_preference == "cpu"

        while True:
            try:
                handle = self._get_or_load(model_id, settings, force_cpu=force_cpu)
                if "image" not in handle.spec.modalities:
                    raise ValueError(f"Model {model_id} does not support image embeddings.")
                vecs = self._run_image_batches(handle, image_paths, batch_size)
                self._track_vram(handle.device)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return vecs, {
                    "device": handle.device,
                    "precision": handle.precision,
                    "batch_size": batch_size,
                    "latency_ms": elapsed_ms,
                    "peak_vram_mb": self.last_peak_vram_mb,
                }
            except RuntimeError as exc:
                msg = str(exc).lower()
                is_oom = "out of memory" in msg or "cuda error" in msg
                if is_oom and batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    self._clear_cuda()
                    continue
                if is_oom and not force_cpu:
                    force_cpu = True
                    batch_size = min(batch_size, 4)
                    self._clear_cuda()
                    continue
                raise

    def _run_image_batches(
        self,
        handle: LoadedModelHandle,
        image_paths: list[Path],
        batch_size: int,
    ) -> np.ndarray:
        import torch

        if handle.device == "cuda":
            torch.cuda.reset_peak_memory_stats(0)

        all_vecs: list[np.ndarray] = []
        for i in range(0, len(image_paths), batch_size):
            batch_paths = image_paths[i : i + batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as im:
                    rgb = im.convert("RGB")
                    tensors.append(handle.preprocess(rgb))
            batch_tensor = torch.stack(tensors).to(handle.device)
            if handle.device == "cuda" and handle.precision == "fp16":
                batch_tensor = batch_tensor.half()

            with torch.inference_mode():
                feats = handle.model.encode_image(batch_tensor)
                if handle.spec.normalize_embeddings:
                    feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                all_vecs.append(feats.detach().float().cpu().numpy())

        return np.vstack(all_vecs).astype(np.float32)

    def embed_texts(
        self,
        texts: list[str],
        model_id: str,
        settings: RuntimeSettings,
        is_query: bool = False,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        """Embed text queries or document chunks with OpenCLIP or SentenceTransformers."""
        if not texts:
            spec = self.model_manager.get_spec(model_id)
            dim = spec.dimension if spec else 384
            return np.zeros((0, dim), dtype=np.float32), {"device": "none", "latency_ms": 0.0, "peak_vram_mb": 0.0}

        t0 = time.perf_counter()
        batch_size = max(1, settings.batch_size)
        force_cpu = settings.device_preference == "cpu"

        while True:
            try:
                handle = self._get_or_load(model_id, settings, force_cpu=force_cpu)
                vecs = self._run_text_batches(handle, texts, batch_size, is_query=is_query)
                self._track_vram(handle.device)
                elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
                return vecs, {
                    "device": handle.device,
                    "precision": handle.precision,
                    "batch_size": batch_size,
                    "latency_ms": elapsed_ms,
                    "peak_vram_mb": self.last_peak_vram_mb,
                }
            except RuntimeError as exc:
                msg = str(exc).lower()
                is_oom = "out of memory" in msg or "cuda error" in msg
                if is_oom and batch_size > 1:
                    batch_size = max(1, batch_size // 2)
                    self._clear_cuda()
                    continue
                if is_oom and not force_cpu:
                    force_cpu = True
                    batch_size = min(batch_size, 4)
                    self._clear_cuda()
                    continue
                raise

    def _run_text_batches(
        self,
        handle: LoadedModelHandle,
        texts: list[str],
        batch_size: int,
        is_query: bool,
    ) -> np.ndarray:
        import torch

        if handle.device == "cuda":
            torch.cuda.reset_peak_memory_stats(0)

        prefix = handle.spec.query_prefix if is_query else handle.spec.passage_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]

        if handle.backend_kind == "openclip":
            all_vecs: list[np.ndarray] = []
            for i in range(0, len(prepared), batch_size):
                chunk = prepared[i : i + batch_size]
                tokens = handle.tokenizer(chunk).to(handle.device)
                with torch.inference_mode():
                    feats = handle.model.encode_text(tokens)
                    if handle.spec.normalize_embeddings:
                        feats = feats / feats.norm(dim=-1, keepdim=True).clamp(min=1e-12)
                    all_vecs.append(feats.detach().float().cpu().numpy())
            return np.vstack(all_vecs).astype(np.float32)

        # SentenceTransformers
        vecs = handle.model.encode(
            prepared,
            batch_size=batch_size,
            normalize_embeddings=handle.spec.normalize_embeddings,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vecs, dtype=np.float32)

    @staticmethod
    def _clear_cuda() -> None:
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

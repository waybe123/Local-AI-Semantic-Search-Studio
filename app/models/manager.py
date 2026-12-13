"""Local embedding model download, verification, import, and removal manager."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from app.config import get_models_dir
from app.models.catalog import CURATED_MODELS, ModelSpec

SAFE_MODEL_EXTENSIONS = {
    ".safetensors",
    ".json",
    ".txt",
    ".model",
    ".vocab",
    ".merges",
    ".tiktoken",
    ".onnx",
}


@dataclass
class DownloadState:
    model_id: str
    status: str  # idle | downloading | verifying | completed | failed
    progress: float
    message: str
    downloaded_bytes: int = 0
    total_bytes: int = 0
    error: str | None = None
    updated_at: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ModelManager:
    """Manages local model storage, downloads, integrity manifests, and local imports."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._download_states: dict[str, DownloadState] = {}
        self._custom_manifest_path = get_models_dir() / "custom_models.json"

    def _load_custom_models(self) -> dict[str, ModelSpec]:
        if not self._custom_manifest_path.exists():
            return {}
        try:
            raw = json.loads(self._custom_manifest_path.read_text(encoding="utf-8"))
            out: dict[str, ModelSpec] = {}
            for k, v in raw.items():
                out[k] = ModelSpec(**v)
            return out
        except Exception:
            return {}

    def _save_custom_models(self, custom: dict[str, ModelSpec]) -> None:
        payload = {k: v.to_dict() for k, v in custom.items()}
        self._custom_manifest_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def get_all_specs(self) -> dict[str, ModelSpec]:
        merged = dict(CURATED_MODELS)
        merged.update(self._load_custom_models())
        return merged

    def get_spec(self, model_id: str) -> ModelSpec | None:
        return self.get_all_specs().get(model_id)

    def model_dir(self, model_id: str) -> Path:
        safe_id = "".join(c for c in model_id if c.isalnum() or c in ("-", "_"))
        return get_models_dir() / safe_id

    def manifest_path(self, model_id: str) -> Path:
        return self.model_dir(model_id) / "lsss_manifest.json"

    def is_installed(self, model_id: str) -> bool:
        mdir = self.model_dir(model_id)
        if not mdir.exists():
            return False
        manifest = self.manifest_path(model_id)
        if manifest.exists():
            return True
        # Check for actual weight files
        return any(
            p.is_file() and p.suffix.lower() in {".safetensors", ".bin", ".pt", ".onnx"}
            for p in mdir.rglob("*")
        )

    def verify_integrity(self, model_id: str) -> dict[str, Any]:
        """Verify SHA-256 checksums recorded in lsss_manifest.json."""
        mdir = self.model_dir(model_id)
        mpath = self.manifest_path(model_id)
        if not mdir.exists() or not mpath.exists():
            return {"valid": False, "reason": "Model or integrity manifest not found", "checked_files": 0}
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
        except Exception as exc:
            return {"valid": False, "reason": f"Corrupt manifest: {exc}", "checked_files": 0}

        files = manifest.get("files", {})
        if not files:
            return {"valid": False, "reason": "Empty manifest", "checked_files": 0}

        checked = 0
        for rel_path, expected_sha in files.items():
            fpath = mdir / rel_path
            if not fpath.exists():
                return {"valid": False, "reason": f"Missing file: {rel_path}", "checked_files": checked}
            actual_sha = self._sha256_file(fpath)
            if actual_sha != expected_sha:
                return {
                    "valid": False,
                    "reason": f"Checksum mismatch on {rel_path}",
                    "checked_files": checked,
                }
            checked += 1

        return {"valid": True, "reason": "All files verified via SHA-256", "checked_files": checked}

    @staticmethod
    def _sha256_file(path: Path) -> str:
        h = hashlib.sha256()
        with path.open("rb") as f:
            while True:
                chunk = f.read(1024 * 1024)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()

    def _write_manifest(self, model_id: str, spec: ModelSpec) -> dict[str, Any]:
        mdir = self.model_dir(model_id)
        hashes: dict[str, str] = {}
        total_bytes = 0
        for p in sorted(mdir.rglob("*")):
            if p.is_file() and p.name != "lsss_manifest.json":
                rel = p.relative_to(mdir).as_posix()
                hashes[rel] = self._sha256_file(p)
                total_bytes += p.stat().st_size
        manifest = {
            "model_id": model_id,
            "dimension": spec.dimension,
            "family": spec.family,
            "verified_at": time.time(),
            "total_bytes": total_bytes,
            "files": hashes,
        }
        self.manifest_path(model_id).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest

    def get_dir_size_mb(self, model_id: str) -> float:
        mdir = self.model_dir(model_id)
        if not mdir.exists():
            return 0.0
        total = sum(p.stat().st_size for p in mdir.rglob("*") if p.is_file())
        return round(total / (1024 * 1024), 2)

    def get_download_state(self, model_id: str) -> DownloadState:
        with self._lock:
            state = self._download_states.get(model_id)
            if state:
                return state
        installed = self.is_installed(model_id)
        return DownloadState(
            model_id=model_id,
            status="completed" if installed else "idle",
            progress=1.0 if installed else 0.0,
            message="Installed locally" if installed else "Not downloaded",
            updated_at=time.time(),
        )

    def list_models_status(self) -> list[dict[str, Any]]:
        specs = self.get_all_specs()
        result: list[dict[str, Any]] = []
        for mid, spec in specs.items():
            installed = self.is_installed(mid)
            dl = self.get_download_state(mid)
            item = spec.to_dict()
            item["installed"] = installed
            item["disk_size_mb"] = self.get_dir_size_mb(mid) if installed else 0.0
            item["download_state"] = dl.to_dict()
            result.append(item)
        return result

    def _set_state(self, state: DownloadState) -> None:
        state.updated_at = time.time()
        with self._lock:
            self._download_states[state.model_id] = state

    def download_model_async(self, model_id: str) -> DownloadState:
        spec = self.get_spec(model_id)
        if not spec:
            raise ValueError(f"Unknown model_id: {model_id}")
        current = self.get_download_state(model_id)
        if current.status in {"downloading", "verifying"}:
            return current

        state = DownloadState(
            model_id=model_id,
            status="downloading",
            progress=0.05,
            message=f"Starting download for {spec.display_name}...",
            total_bytes=spec.approx_size_mb * 1024 * 1024,
        )
        self._set_state(state)

        thread = threading.Thread(
            target=self._download_worker,
            args=(model_id, spec),
            daemon=True,
            name=f"model-dl-{model_id}",
        )
        thread.start()
        return state

    def _download_worker(self, model_id: str, spec: ModelSpec) -> None:
        try:
            self.download_model_sync(model_id, spec)
        except Exception as exc:
            self._set_state(
                DownloadState(
                    model_id=model_id,
                    status="failed",
                    progress=0.0,
                    message=f"Download failed: {exc}",
                    error=str(exc),
                )
            )

    def download_model_sync(self, model_id: str, spec: ModelSpec | None = None) -> dict[str, Any]:
        """Download model files locally into the studio models folder and create SHA-256 manifest."""
        spec = spec or self.get_spec(model_id)
        if not spec:
            raise ValueError(f"Unknown model_id: {model_id}")

        mdir = self.model_dir(model_id)
        mdir.mkdir(parents=True, exist_ok=True)

        self._set_state(
            DownloadState(
                model_id=model_id,
                status="downloading",
                progress=0.15,
                message=f"Fetching {spec.display_name} weights locally...",
                total_bytes=spec.approx_size_mb * 1024 * 1024,
            )
        )

        if spec.family == "sentence_transformers":
            from huggingface_hub import snapshot_download

            snapshot_download(
                repo_id=spec.repo_or_arch,
                local_dir=str(mdir),
                allow_patterns=[
                    "*.safetensors",
                    "*.json",
                    "*.txt",
                    "*.model",
                    "1_Pooling/*",
                    "modules.json",
                ],
                ignore_patterns=["*.msgpack", "*.h5", "*.ot", "*.onnx_data"],
            )
            # If repo had no safetensors (rare), allow pytorch_model.bin fallback only if needed
            if not any(mdir.rglob("*.safetensors")):
                snapshot_download(
                    repo_id=spec.repo_or_arch,
                    local_dir=str(mdir),
                    ignore_patterns=["*.msgpack", "*.h5", "*.ot"],
                )
        elif spec.family in {"openclip", "siglip"}:
            import open_clip

            # Resolve cache inside our portable models folder
            cache_dir = mdir / "openclip_cache"
            cache_dir.mkdir(parents=True, exist_ok=True)
            self._set_state(
                DownloadState(
                    model_id=model_id,
                    status="downloading",
                    progress=0.45,
                    message=f"Downloading OpenCLIP weights ({spec.repo_or_arch} / {spec.pretrained})...",
                    total_bytes=spec.approx_size_mb * 1024 * 1024,
                )
            )
            model, _, _ = open_clip.create_model_and_transforms(
                spec.repo_or_arch,
                pretrained=spec.pretrained,
                cache_dir=str(cache_dir),
                device="cpu",
            )
            del model
        else:
            raise ValueError(f"Unsupported download family: {spec.family}")

        self._set_state(
            DownloadState(
                model_id=model_id,
                status="verifying",
                progress=0.88,
                message="Computing SHA-256 integrity manifest...",
            )
        )
        manifest = self._write_manifest(model_id, spec)

        self._set_state(
            DownloadState(
                model_id=model_id,
                status="completed",
                progress=1.0,
                message=f"Installed & verified ({len(manifest['files'])} files)",
                downloaded_bytes=manifest["total_bytes"],
                total_bytes=manifest["total_bytes"],
            )
        )
        return manifest

    def import_local_model(
        self,
        source_dir: str | Path,
        model_id: str,
        display_name: str,
        modalities: list[str],
        dimension: int,
        family: str = "sentence_transformers",
        license_name: str = "Local / Custom",
    ) -> ModelSpec:
        """Safely import a local model directory without executing untrusted pickle code."""
        src = Path(source_dir).expanduser().resolve()
        if not src.exists() or not src.is_dir():
            raise ValueError(f"Source directory does not exist: {src}")

        clean_id = "".join(c for c in model_id.lower() if c.isalnum() or c in ("-", "_"))
        if not clean_id or clean_id in CURATED_MODELS:
            raise ValueError("Provide a unique custom model ID not colliding with built-in IDs.")

        # Security check: ensure no symlinks escape and reject legacy unsafe pickle weights if .safetensors is missing
        all_files = [p for p in src.rglob("*") if p.is_file()]
        if not all_files:
            raise ValueError("Source directory contains no files.")

        has_safe_weights = any(p.suffix.lower() in {".safetensors", ".onnx"} for p in all_files)
        if not has_safe_weights:
            raise ValueError(
                "Security policy: Local import requires .safetensors or .onnx weights to avoid unsafe pickle execution."
            )

        dst = self.model_dir(clean_id)
        if dst.exists():
            shutil.rmtree(dst)
        dst.mkdir(parents=True, exist_ok=True)

        for f in all_files:
            if f.is_symlink():
                raise ValueError(f"Symlink rejected during local model import: {f.name}")
            if f.suffix.lower() in SAFE_MODEL_EXTENSIONS:
                rel = f.relative_to(src)
                target = dst / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, target)

        norm_mods: list[Any] = [m for m in modalities if m in {"image", "text"}]
        if not norm_mods:
            norm_mods = ["text"]

        spec = ModelSpec(
            model_id=clean_id,
            display_name=display_name.strip() or clean_id,
            family="sentence_transformers" if family not in {"openclip", "siglip"} else family,  # type: ignore[arg-type]
            repo_or_arch=str(dst),
            pretrained=None,
            modalities=norm_mods,  # type: ignore[arg-type]
            dimension=int(dimension),
            normalize_embeddings=True,
            languages=["en"],
            license=license_name,
            approx_size_mb=int(max(1, round(self.get_dir_size_mb(clean_id)))),
            min_vram_mb=800,
            description=f"Locally imported model from {src.name}",
            recommended_for_6gb=True,
        )
        custom = self._load_custom_models()
        custom[clean_id] = spec
        self._save_custom_models(custom)
        self._write_manifest(clean_id, spec)
        return spec

    def remove_model(self, model_id: str) -> bool:
        mdir = self.model_dir(model_id)
        removed = False
        if mdir.exists():
            shutil.rmtree(mdir)
            removed = True
        custom = self._load_custom_models()
        if model_id in custom:
            del custom[model_id]
            self._save_custom_models(custom)
            removed = True
        with self._lock:
            self._download_states.pop(model_id, None)
        return removed

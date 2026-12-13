"""Safe user-selected file discovery with symlink and Windows junction protection."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

from app.config import (
    SUPPORTED_DOCUMENT_EXTENSIONS,
    SUPPORTED_EXTENSIONS,
    SUPPORTED_IMAGE_EXTENSIONS,
)


@dataclass
class DiscoveredFile:
    path: Path
    modality: str  # "image" | "document"
    extension: str
    size: int
    mtime: float


def is_symlink_or_junction(path: Path) -> bool:
    """Detect POSIX symlinks and Windows junctions / reparse points safely."""
    try:
        if path.is_symlink():
            return True
        st = os.lstat(path)
        attrs = getattr(st, "st_file_attributes", 0)
        reparse_flag = getattr(stat, "FILE_ATTRIBUTE_REPARSE_POINT", 0x0400)
        if attrs & reparse_flag:
            return True
    except OSError:
        return True
    return False


def validate_user_source_path(raw_path: str) -> Path:
    """Validate a user-supplied folder or file path safely."""
    if not raw_path or not raw_path.strip():
        raise ValueError("Path cannot be empty.")
    candidate = Path(raw_path.strip()).expanduser()
    if is_symlink_or_junction(candidate):
        raise ValueError(f"Symlinks and Windows junctions are blocked for security: {candidate}")
    resolved = candidate.resolve()
    if not resolved.exists():
        raise ValueError(f"Path does not exist: {resolved}")
    if is_symlink_or_junction(resolved):
        raise ValueError(f"Resolved path is a symlink/junction: {resolved}")
    # Prevent accidental whole-drive or OS root scans
    if resolved == resolved.anchor or str(resolved).rstrip("\\/").lower() in {
        "c:",
        "c:\\windows",
        "c:\\program files",
        "c:\\program files (x86)",
    }:
        raise ValueError(f"Refusing broad system root path: {resolved}. Select a specific folder.")
    return resolved


def classify_extension(ext: str) -> str | None:
    low = ext.lower()
    if low in SUPPORTED_IMAGE_EXTENSIONS:
        return "image"
    if low in SUPPORTED_DOCUMENT_EXTENSIONS:
        return "document"
    return None


def discover_from_sources(
    sources: list[dict[str, str]],
    allowed_modality: str = "mixed",
) -> tuple[list[DiscoveredFile], list[dict[str, str]]]:
    """Discover supported files strictly within user-selected sources."""
    discovered: dict[str, DiscoveredFile] = {}
    warnings: list[dict[str, str]] = []

    for src in sources:
        raw = src["source_path"]
        try:
            root = validate_user_source_path(raw)
        except Exception as exc:
            warnings.append({"path": raw, "error": str(exc)})
            continue

        if root.is_file():
            ext = root.suffix.lower()
            mod = classify_extension(ext)
            if mod and (allowed_modality == "mixed" or allowed_modality == mod):
                st = root.stat()
                discovered[str(root)] = DiscoveredFile(
                    path=root, modality=mod, extension=ext, size=st.st_size, mtime=st.st_mtime
                )
            continue

        # Walk directory safely without following symlinks or junctions
        for dirpath, dirnames, filenames in os.walk(root, followlinks=False):
            dp = Path(dirpath)
            # Prune symlinked / junction subdirectories in-place
            safe_dirs: list[str] = []
            for d in dirnames:
                sub = dp / d
                if is_symlink_or_junction(sub):
                    warnings.append({"path": str(sub), "error": "Skipped symlink/junction directory"})
                else:
                    safe_dirs.append(d)
            dirnames[:] = safe_dirs

            for fname in filenames:
                fp = dp / fname
                if is_symlink_or_junction(fp):
                    warnings.append({"path": str(fp), "error": "Skipped symlink/junction file"})
                    continue
                ext = fp.suffix.lower()
                if ext not in SUPPORTED_EXTENSIONS:
                    continue
                mod = classify_extension(ext)
                if not mod:
                    continue
                if allowed_modality != "mixed" and allowed_modality != mod:
                    continue
                try:
                    st = fp.stat()
                    resolved_fp = fp.resolve()
                    discovered[str(resolved_fp)] = DiscoveredFile(
                        path=resolved_fp,
                        modality=mod,
                        extension=ext,
                        size=st.st_size,
                        mtime=st.st_mtime,
                    )
                except OSError as exc:
                    warnings.append({"path": str(fp), "error": str(exc)})

    return sorted(discovered.values(), key=lambda x: str(x.path)), warnings

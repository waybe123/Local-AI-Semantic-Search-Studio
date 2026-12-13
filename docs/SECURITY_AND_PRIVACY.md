# Security & Privacy Guarantees

**Local AI Semantic Search Studio** is architected for sensitive personal and organizational media libraries where files must remain strictly on the user's machine.

## Core Privacy Controls

1. **Localhost-Only Backend**: FastAPI/Uvicorn binds exclusively to `127.0.0.1`. No external API keys, cloud inference endpoints, or telemetry services are used.
2. **Explicit User Folder Selection**: No background daemon scans Desktop, Documents, Pictures, or system drives. Files are indexed only from folders or files explicitly selected by the user.
3. **Non-Destructive Operations**: Removing a file from an index, clearing duplicates, or deleting an entire collection removes only local SQLite/vector/thumbnail artifacts under `data/`—original user files are never modified or deleted.
4. **Symlink & Windows Junction Protection**: Directory traversal checks `Path.is_symlink()` and Windows `FILE_ATTRIBUTE_REPARSE_POINT` (`0x0400`) flags before descending, preventing traversal loops or escapes outside approved folders.
5. **Broad Root Guard**: System roots (`C:\`, `C:\Windows`, `C:\Program Files`) are rejected to prevent accidental system-wide scans.
6. **Safe Model Loading**: Local model imports require `.safetensors` or `.onnx` weights and reject legacy pickle-only checkpoints to mitigate arbitrary code execution risks. All model downloads generate a SHA-256 integrity manifest (`lsss_manifest.json`).
7. **Upload Size Limit**: Image-to-image reference uploads enforce a configurable size cap (`max_upload_mb`, default 25 MB).
8. **Shareable Export Path Redaction**: Report exports support `redact_paths=true`, replacing local directory paths with `[REDACTED]/filename` before sharing benchmarks or statistics.
9. **No Facial Recognition / Identity Tracking**: The studio uses general-purpose scene/object and text embeddings only and does not include face recognition or person identification features.

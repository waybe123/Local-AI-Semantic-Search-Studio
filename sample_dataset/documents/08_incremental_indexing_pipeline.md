# Incremental Indexing and File Change Detection

Tracking file size, modification timestamp, and SHA-256 digests avoids re-embedding unchanged files during incremental updates. Missing files are marked cleanly and stale vector slots are compacted without touching original source files.

# Zero-Telemetry Local-First Privacy Architecture

All embedding inference, SQLite metadata persistence, and vector storage execute strictly on localhost. User directories are scanned only when explicitly added to a collection, and symlink or Windows junction traversal is blocked.

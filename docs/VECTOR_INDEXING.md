# Vector Indexing Design

## 1. Collection Isolation & Storage Layout

Each collection is stored in its own directory under `data/indexes/<collection_id>/` alongside relational metadata in `data/studio.db`:

- `images_vectors.npy`: L2-normalized `float32` matrix of shape `(N, D)`
- `images.faiss`: Persisted FAISS index (`IndexFlatIP` or `IndexHNSWFlat`)
- `images_meta.json`: Model ID, vector dimension, count, and active backend metadata
- `docs_vectors.npy`, `docs.faiss`, `docs_meta.json`: Equivalent isolated store for document chunks

Because incompatible embedding dimensions and latent spaces cannot be compared (for example, OpenCLIP ViT-B/32 512-d vs. SigLIP 768-d vs. MiniLM 384-d), each collection records its bound model IDs and flags `reindex_required` whenever the user switches models.

## 2. Exact vs. Approximate Nearest-Neighbor Backends

| Backend | Method | When Used | Trade-off |
|---|---|---|---|
| `faiss_flat` | FAISS `IndexFlatIP` | Default for `< 10,000` vectors | Exact cosine similarity (via normalized dot product), zero approximation loss, sub-millisecond on small/medium collections. |
| `faiss_hnsw` | FAISS `IndexHNSWFlat` (M=32, efConstruction=64) | `auto` at `>= 10,000` vectors or manual selection | Fast approximate graph traversal for larger collections with configurable `efSearch`. |
| `numpy_flat` | Normalized `float32` matrix multiply (`vecs @ q`) | Manual selection or fallback | Zero native C++ index dependency; exact results. |

## 3. Consistency & Incremental Compaction

- **Validation**: `POST /api/collections/{id}/validate` checks that vector count matches SQLite `image_vectors` / `document_chunks`, vector dimension matches the active model spec, and `model_id` matches the collection binding.
- **Compaction**: When files are deleted, moved, or modified on disk during incremental indexing, stale rows are pruned and surviving vectors are compacted in-place without re-embedding unchanged files.

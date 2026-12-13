# Vector Indexing with FAISS FlatIP and HNSW

FAISS provides both exact inner-product search via IndexFlatIP and fast approximate nearest-neighbor search via IndexHNSWFlat. For normalized embeddings, inner product equals cosine similarity. Collections under 10,000 vectors typically run exact search in under 2 milliseconds on CPU.

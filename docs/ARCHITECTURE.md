# Architecture Overview

**Local AI Semantic Search Studio** is an offline-first, localhost-only multimodal semantic search platform designed for Windows 10/11 x64 workstations and laptops (including 6 GB VRAM GPUs such as the NVIDIA RTX 3060 Laptop GPU, with automatic CPU fallback).

## 1. System Components

1. **Launcher (`app/launcher.py`)**: Binds FastAPI/Uvicorn exclusively to `127.0.0.1`, selects an available port starting at `8420`, opens the default browser, and handles `SIGINT`/`SIGTERM` shutdown cleanly.
2. **Hardware Analyzer (`app/hardware/analyzer.py`)**: Queries CPU topology, RAM (`psutil`), NVIDIA GPU/VRAM (`nvidia-ml-py` + `torch.cuda`), and disk capacity, recommending an adaptive profile (`low_memory`, `balanced`, `high_throughput`).
3. **Model Manager & Inference Runtime (`app/models/`)**:
   - Manages local downloads into `data/models/<model_id>` with SHA-256 integrity manifests.
   - Enforces safe `.safetensors` / `.onnx` imports (blocking untrusted arbitrary pickle weights).
   - Executes OpenCLIP / SigLIP and SentenceTransformers models in `fp16` on CUDA or `fp32` on CPU, halving batch size and falling back to CPU on CUDA out-of-memory errors.
4. **Collection & Indexing Pipeline (`app/indexing/`)**:
   - Validates user-selected folders/files and skips POSIX symlinks and Windows junctions (`FILE_ATTRIBUTE_REPARSE_POINT`).
   - Extracts image dimensions, SHA-256, perceptual hashes (`pHash`, `dHash`), and 320 px JPEG thumbnails.
   - Extracts and chunks `TXT`, `MD`, `PDF` (`pypdf`), and `DOCX` (`python-docx`) with page preservation.
   - Tracks file size, mtime, and SHA-256 to skip unchanged files during incremental updates and compact vector slots when files are modified or missing.
5. **Search & Duplicate Engine (`app/search/`)**:
   - Text-to-Image & Image-to-Image retrieval in aligned multimodal vector space.
   - Document search via Dense Semantic Vectors, `BM25Okapi`, and Hybrid **Reciprocal Rank Fusion (RRF, k=60)**.
   - Three-tier Duplicate Finder separating Exact SHA-256 matches, Perceptual Hash near-duplicates, and Semantic Embedding similarity.
6. **React + TypeScript Frontend (`frontend/`)**:
   - Styled strictly with central CSS design tokens in the **Emerald Green / Forest Dark** palette (`#0D1410`, `#15221A`, `#1C3023`, `#22C55E`, `#4ADE80`, `#15803D`, `#F0FDF4`).

## 2. Multimodal Embedding & Retrieval Pipeline Diagram

```mermaid
flowchart LR
    U["User-Selected Folder / Files"] --> D["Safe Discovery<br/>(Symlink & Junction Guard)"]
    D -->|Images| IP["Image Parser<br/>SHA-256 · pHash · Thumbnail"]
    D -->|Documents| DP["Doc Parser & Chunker<br/>TXT · MD · PDF · DOCX"]

    IP --> MM["Multimodal Vision Encoder<br/>(OpenCLIP / SigLIP · CUDA FP16 / CPU)"]
    DP --> TM["Text Embedding Encoder<br/>(MiniLM / BGE / E5 · CUDA / CPU)"]
    DP --> BM["BM25 Lexical Tokenizer"]

    MM --> L2A["L2 Normalization"]
    TM --> L2B["L2 Normalization"]

    L2A --> VI["Collection-Isolated Vector Store<br/>(FAISS FlatIP / HNSW + NumPy Fallback)"]
    L2B --> VD["Document Vector Store<br/>(FAISS FlatIP / HNSW + NumPy Fallback)"]

    Q["Natural Language / Image Query"] --> QE["Query Encoder"]
    QE --> VI
    QE --> VD
    Q --> BM
    VD --> RRF["Reciprocal Rank Fusion (k=60)"]
    BM --> RRF
    VI --> RES["Ranked Results + Cosine Similarity"]
    RRF --> RES
```

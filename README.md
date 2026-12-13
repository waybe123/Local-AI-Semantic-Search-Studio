<div align="center">

<img src="assets/logo.svg" alt="Local AI Semantic Search Studio Logo" width="110" />

# Local AI Semantic Search Studio

**100% Local, Privacy-First Multimodal Semantic Search Platform for Images & Documents**

*Emerald Forest UI · CUDA GPU + CPU Fallback · OpenCLIP & SigLIP · Hybrid BM25 + FAISS RRF · Windows Portable*

[![License: MIT](https://img.shields.io/badge/License-MIT-22C55E.svg)](LICENSE)
[![Python 3.12](https://img.shields.io/badge/Python-3.12-15803D.svg)](pyproject.toml)
[![Platform: Windows x64](https://img.shields.io/badge/Platform-Windows%2010%2F11%20x64-22C55E.svg)](docs/INSTALLATION.md)

</div>

---

## Overview

**Local AI Semantic Search Studio** indexes local image libraries and text/document collections using open-weight multimodal and sentence embedding models—running **entirely on your own hardware** with zero cloud APIs, zero telemetry, and strict user-selected folder scoping.

Designed specifically for consumer laptops and workstations such as **NVIDIA RTX 3060 6 GB Laptop GPUs** (with seamless multi-threaded CPU fallback), the studio provides:

- **Natural Language Text-to-Image Search** (`OpenCLIP ViT-B/32`, `OpenCLIP ViT-B/16`, `SigLIP Base Patch16-224`)
- **Visual Image-to-Image Similarity Search** with side-by-side resolution, file size, and cosine similarity comparison
- **Semantic & Hybrid Document Search** (`TXT`, `Markdown`, `PDF`, `DOCX`) combining **Dense Vector Retrieval**, **Okapi BM25**, and **Reciprocal Rank Fusion (RRF)**
- **Three-Tier Duplicate & Near-Duplicate Finder** separating exact SHA-256 matches, perceptual hashing (`pHash`/`dHash`), and semantic embedding similarity without automatic file deletion
- **Visual Collection Explorer** with format/resolution/date filters, nearest-neighbor suggestions, and an interactive **2D PCA embedding map**
- **Hardware Analyzer & Adaptive Profiles** (`Low Memory`, `Balanced`, `High Throughput`) with automatic OOM batch-halving and CPU fallback
- **Retrieval Evaluation Studio** with ground-truth Precision@K, Recall@K, MRR, Hit Rate, NDCG@5, latency, throughput, and VRAM telemetry
- **Shareable Reports** (`CSV`, `JSON`, `Markdown`, `Emerald HTML`) with optional local path redaction

> This project is a dedicated local retrieval & similarity analysis engine—not a chatbot, RAG generator, or online image scraper.

---

## Screenshots (Emerald Green / Forest Dark Identity)

### Dashboard & Hardware Telemetry
![Dashboard](assets/screenshots/01_dashboard.png)

### Semantic Text-to-Image Search
![Semantic Image Search](assets/screenshots/02_semantic_image_search.png)

### Hybrid Document Search (Dense + BM25 + RRF)
![Document Search](assets/screenshots/03_document_search.png)

### Visual Collection Explorer & 2D PCA Projection
![Collection Explorer](assets/screenshots/04_collection_explorer.png)

### Duplicate & Near-Duplicate Finder
![Duplicate Finder](assets/screenshots/05_duplicate_finder.png)

### Retrieval Evaluation Studio
![Evaluation Studio](assets/screenshots/06_evaluation_studio.png)

---

## Architecture & Multimodal Pipeline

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

Detailed documentation:
- [Architecture Overview](docs/ARCHITECTURE.md)
- [Vector Indexing Design](docs/VECTOR_INDEXING.md)
- [Security & Privacy Guarantees](docs/SECURITY_AND_PRIVACY.md)
- [Installation Guide](docs/INSTALLATION.md)
- [User Guide](docs/USER_GUIDE.md)

---

## Supported Open-Weight Models

| Model ID | Modality | Dim | Languages | License | Approx Size |
|---|---|---:|---|---|---:|
| `openclip-vit-b-32` | Image + Text | 512 | English | MIT | ~605 MB |
| `openclip-vit-b-16` | Image + Text | 512 | English | MIT | ~600 MB |
| `siglip-vit-b-16` | Image + Text | 768 | English | Apache-2.0 | ~815 MB |
| `all-minilm-l6-v2` | Text | 384 | English | Apache-2.0 | ~91 MB |
| `bge-small-en-v1.5` | Text | 384 | English | MIT | ~133 MB |
| `e5-small-v2` | Text | 384 | English | MIT | ~133 MB |
| `multilingual-e5-small` | Text | 384 | Multilingual (incl. TR, EN) | MIT | ~471 MB |

> **Compatibility Enforcement**: Collections never mix vectors from different models or dimensions. Changing a collection's model triggers an explicit re-index requirement alert.

---

## Real Hardware Benchmark Results

Measured on **NVIDIA GeForce RTX 3060 Laptop GPU (6144 MB VRAM, Driver 610.91)**, **12th Gen Intel Core i7-12700H (14C / 20T)**, **15.71 GB RAM**, **Windows 11 x64**.

> **Benchmark Disclaimer**: Evaluation metrics below were measured on the built-in privacy-safe synthetic benchmark (`sample_dataset/`: 40 generated images across 6 categories + exact/near-duplicate pairs, 24 technical Markdown documents, 30 ground-truth queries). Controlled synthetic benchmarks are reproducible diagnostics and are not equivalent to unconstrained real-world photography evaluations.

### Indexing Performance (64 files: 40 images + 24 documents, CUDA FP16)
- **Total Duration**: `1.566 s` (`40.88 files/s`, `25.55 images/s`, `15.33 chunks/s`)
- **Peak VRAM**: `837.79 MB` | **Peak RAM**: `1815.86 MB`

### Multimodal Image Retrieval Comparison (Controlled Synthetic Set)

| Category | Model | Queries | P@1 | P@3 | P@5 | MRR | NDCG@5 | Mean Latency | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Text-to-Image | `openclip-vit-b-32` | 12 | 0.7500 | 0.9167 | 0.9000 | 0.8750 | 0.8787 | 16.54 ms | 322.99 MB |
| Text-to-Image | `siglip-vit-b-16` | 12 | 0.9167 | 0.9444 | 0.8833 | 0.9583 | 0.8980 | 17.23 ms | 765.68 MB |
| Image-to-Image | `openclip-vit-b-32` | 6 | 0.8333 | 0.8889 | 0.9333 | 0.9167 | 0.9152 | 20.48 ms | 322.99 MB |
| Image-to-Image | `siglip-vit-b-16` | 6 | 0.8333 | 0.9444 | 0.9333 | 0.9167 | 0.9191 | 16.49 ms | 765.68 MB |

### Document Retrieval Comparison (12 Queries, 24 Technical Notes)

| Method | Model | P@1 | Recall@5 | MRR | NDCG@5 | Mean Latency |
|---|---|---:|---:|---:|---:|---:|
| Dense Semantic | `all-minilm-l6-v2` | 1.0000 | 0.9583 | 1.0000 | 0.9855 | 14.24 ms |
| BM25 Keyword | `all-minilm-l6-v2` | 1.0000 | 0.9583 | 1.0000 | 0.9733 | 2.40 ms |
| Hybrid RRF (k=60) | `all-minilm-l6-v2` | 1.0000 | 0.9583 | 1.0000 | 0.9855 | 10.91 ms |
| Hybrid RRF (k=60) | `bge-small-en-v1.5` | 1.0000 | 0.9583 | 1.0000 | 0.9825 | 16.07 ms |

### Duplicate Detection & 10k Vector Index Benchmark

- **Duplicate Detection**: Exact SHA-256 Precision `1.0` / Recall `1.0` (`2` groups), Perceptual Near-Duplicate Recall `1.0` (`5` groups), Semantic Similarity (`6` groups) in `10.92 ms`.
- **10,000 × 512-d Vector Search**: `numpy_flat` (`30.12 ms` build, `9.412 ms` query), `faiss_flat` (`48.04 ms` build, `11.853 ms` query), `faiss_hnsw` (`592.87 ms` build, `13.419 ms` query).

### Real Sample Search Examples

- `"A red sports car on a mountain road"` → `red_sports_car_06.png` (`cos 0.3256`), `red_sports_car_02.png` (`cos 0.3235`), `red_sports_car_04.png` (`cos 0.3229`) — `39.68 ms`
- `"Modern architecture with glass windows"` → `modern_glass_architecture_01_near_dup.jpg` (`cos 0.2765`), `modern_glass_architecture_06.png` (`cos 0.2736`) — `15.71 ms`
- `"A sunset over the ocean"` → `ocean_sunset_04.png` (`cos 0.3310`), `ocean_sunset_03.png` (`cos 0.3278`) — `15.82 ms`
- `"A forest covered in snow"` → `snowy_forest_01.png` (`cos 0.2731`), `snowy_forest_02.png` (`cos 0.2729`) — `15.22 ms`
- `"An airplane flying above clouds"` → `airplane_clouds_04.png` (`cos 0.3096`), `airplane_clouds_06.png` (`cos 0.3078`) — `18.74 ms`

---

## Quick Start

### Windows Portable Package
Download `LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip` (or split archive parts if provided) from **Releases**, extract to a local directory, and run `LocalAISemanticSearchStudio.exe`.

### Running Tests from Source
```powershell
.\.venv\Scripts\pytest.exe -v
```

### Building the Portable Package
```powershell
powershell -ExecutionPolicy Bypass -File scripts\build_portable.ps1
```

---

## License & Notices

Licensed under the [MIT License](LICENSE). See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dependency and open-weight model licenses.

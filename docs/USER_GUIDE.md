# User Guide

## Quick Start

1. **Check Hardware**: Open **Dashboard** or **Settings** to view detected GPU, VRAM, RAM, and the recommended adaptive profile (`Balanced` is ideal for 6 GB RTX 3060 laptops).
2. **Download or Import Models**: Go to **Model Library** and download `OpenCLIP ViT-B/32` (for images + text) and `All-MiniLM-L6-v2` (for documents), or try the built-in **Load & Index Sample Dataset** button on the Dashboard.
3. **Create a Collection**:
   - Open **Collections**, create an isolated collection (e.g., `Product Images` or `Research Docs`).
   - Use **Browse Folder** / **Browse Files** (or paste a path) to select folders explicitly.
   - Click **Incremental Index** to embed files without re-processing unchanged items.
4. **Search**:
   - **Semantic Image Search**: Enter natural language descriptions (e.g., *"A red sports car on a mountain road"*), filter by format/resolution, and adjust cosine similarity thresholds.
   - **Similar Image Search**: Upload a reference image to inspect visually similar matches side-by-side.
   - **Document Search**: Choose **Hybrid (Dense + BM25 RRF)**, **Dense Semantic**, or **BM25 Keyword** to retrieve exact sections with page numbers.
5. **Analyze & Evaluate**:
   - **Duplicate Finder**: Review Exact SHA-256, Perceptual pHash, and Semantic Similarity groups safely without automatic deletion.
   - **Collection Explorer**: Filter visual assets, inspect nearest neighbors, and view the approximate 2D PCA embedding map.
   - **Evaluation Studio**: Run reproducible Precision@K, Recall@K, MRR, and NDCG benchmarks on the ground-truth synthetic dataset.
   - **Reports**: Export CSV, JSON, Markdown, or Emerald HTML reports with optional path redaction.

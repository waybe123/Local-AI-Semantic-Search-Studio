"""Programmatic, privacy-safe sample dataset generator with ground-truth relevance labels."""

from __future__ import annotations

import json
import math
import random
import shutil
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageEnhance

from app.config import get_base_dir


def get_sample_dataset_dir() -> Path:
    return get_base_dir() / "sample_dataset"


def _draw_sports_car_mountain(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h), (135, 195, 235))
    draw = ImageDraw.Draw(img)
    # Sky gradient
    for y in range(160):
        c = (110 + y // 3, 175 + y // 4, 230)
        draw.line([(0, y), (w, y)], fill=c)
    # Mountains
    offset = rng.randint(-20, 20)
    draw.polygon([(0, 175), (95 + offset, 70), (210, 175)], fill=(45, 85, 65))
    draw.polygon([(140, 175), (275 + offset, 55), (410, 175)], fill=(34, 72, 54))
    draw.polygon([(300, 175), (400, 90), (w, 175)], fill=(52, 95, 72))
    # Road and grass
    draw.rectangle([0, 175, w, h], fill=(55, 110, 62))
    draw.polygon([(130, 175), (310, 175), (430, h), (15, h)], fill=(58, 62, 68))
    for y_dash in range(190, h, 28):
        draw.rectangle([216, y_dash, 224, y_dash + 14], fill=(240, 215, 90))
    # Red sports car body
    cx = 220 + rng.randint(-15, 15)
    cy = 242 + rng.randint(-6, 6)
    draw.polygon(
        [(cx - 95, cy + 12), (cx - 80, cy - 18), (cx - 32, cy - 38), (cx + 38, cy - 38), (cx + 85, cy - 12), (cx + 96, cy + 12)],
        fill=(215, 32, 38),
    )
    # Windshield & cabin
    draw.polygon([(cx - 42, cy - 16), (cx - 22, cy - 34), (cx + 30, cy - 34), (cx + 46, cy - 16)], fill=(35, 45, 55))
    # Wheels
    for wx in (cx - 56, cx + 56):
        draw.ellipse([wx - 20, cy - 2, wx + 20, cy + 38], fill=(22, 22, 24))
        draw.ellipse([wx - 10, cy + 8, wx + 10, cy + 28], fill=(185, 190, 195))
    # Headlights
    draw.ellipse([cx - 88, cy - 10, cx - 72, cy + 2], fill=(255, 240, 165))
    draw.ellipse([cx + 72, cy - 10, cx + 88, cy + 2], fill=(255, 240, 165))
    return img


def _draw_modern_architecture(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h), (205, 222, 232))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        draw.line([(0, y), (w, y)], fill=(180 + y // 10, 202 + y // 12, 216))
    # Plaza ground
    draw.rectangle([0, 278, w, h], fill=(78, 84, 82))
    # Main glass tower
    bx1 = 90 + rng.randint(-12, 12)
    bx2 = bx1 + 175
    by1 = 38 + rng.randint(-10, 12)
    draw.rectangle([bx1, by1, bx2, 278], fill=(42, 92, 108), outline=(220, 230, 235), width=3)
    # Glass window grid
    for gx in range(bx1 + 14, bx2 - 10, 26):
        for gy in range(by1 + 14, 268, 28):
            tint = rng.randint(0, 25)
            draw.rectangle([gx, gy, gx + 18, gy + 20], fill=(110 + tint, 185 + tint, 200 + tint), outline=(28, 52, 62))
    # Side pavilion
    sx1 = bx2 + 12
    draw.rectangle([sx1, 130, sx1 + 115, 278], fill=(56, 70, 74), outline=(205, 215, 220), width=2)
    for gx in range(sx1 + 12, sx1 + 105, 24):
        for gy in range(145, 265, 28):
            draw.rectangle([gx, gy, gx + 16, gy + 20], fill=(140, 200, 212))
    return img


def _draw_ocean_sunset(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h))
    draw = ImageDraw.Draw(img)
    horizon = 190 + rng.randint(-8, 8)
    # Warm sky
    for y in range(horizon):
        t = y / max(1, horizon)
        r = int(95 + 155 * t)
        g = int(42 + 115 * t)
        b = int(78 + 30 * (1 - t))
        draw.line([(0, y), (w, y)], fill=(min(255, r), min(255, g), min(255, b)))
    # Sun disc
    sx = 224 + rng.randint(-30, 30)
    sr = 44 + rng.randint(-4, 6)
    draw.ellipse([sx - sr, horizon - sr - 12, sx + sr, horizon + sr - 12], fill=(255, 208, 74))
    # Ocean water
    for y in range(horizon, h):
        t = (y - horizon) / max(1, h - horizon)
        r = int(28 + 35 * (1 - t))
        g = int(52 + 45 * (1 - t))
        b = int(92 + 30 * (1 - t))
        draw.line([(0, y), (w, y)], fill=(r, g, b))
        # Sun shimmer reflection
        if y % 4 == 0:
            span = int(sr * (0.9 + t * 0.7))
            draw.line([(sx - span + rng.randint(-6, 6), y), (sx + span + rng.randint(-6, 6), y)], fill=(255, 196, 84))
    return img


def _draw_snowy_forest(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h), (218, 228, 236))
    draw = ImageDraw.Draw(img)
    # Misty winter sky
    for y in range(210):
        c = 205 + y // 6
        draw.line([(0, y), (w, y)], fill=(c, min(255, c + 6), min(255, c + 12)))
    # Snow ground
    draw.rectangle([0, 210, w, h], fill=(242, 247, 250))
    # Pine trees covered with snow caps
    positions = [45, 110, 178, 248, 315, 388]
    for px in positions:
        px += rng.randint(-10, 10)
        base_y = 248 + rng.randint(-12, 20)
        th = 120 + rng.randint(-15, 25)
        draw.rectangle([px - 7, base_y - 25, px + 7, base_y + 10], fill=(72, 52, 42))
        for tier in range(3):
            ty = base_y - 25 - tier * (th // 4)
            tw = 44 - tier * 10
            draw.polygon([(px, ty - 42), (px - tw, ty), (px + tw, ty)], fill=(26, 66, 44))
            draw.polygon([(px, ty - 42), (px - tw // 2, ty - 20), (px + tw // 2, ty - 20)], fill=(244, 249, 252))
    return img


def _draw_airplane_clouds(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h), (88, 155, 220))
    draw = ImageDraw.Draw(img)
    for y in range(h):
        t = y / h
        draw.line([(0, y), (w, y)], fill=(int(70 + 110 * t), int(140 + 85 * t), int(218 + 30 * t)))
    # Cloud layer at bottom
    for cx in range(-20, w + 40, 48):
        cy = 238 + rng.randint(-12, 18)
        r = 38 + rng.randint(-6, 12)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(248, 250, 254))
    draw.rectangle([0, 255, w, h], fill=(245, 248, 252))
    # Airplane silhouette/fuselage
    ax = 215 + rng.randint(-25, 25)
    ay = 128 + rng.randint(-16, 14)
    # Wings
    draw.polygon([(ax - 16, ay), (ax + 12, ay), (ax - 35, ay - 62), (ax - 50, ay - 62)], fill=(225, 232, 238))
    draw.polygon([(ax - 12, ay + 8), (ax + 18, ay + 8), (ax - 32, ay + 66), (ax - 48, ay + 66)], fill=(210, 218, 226))
    # Fuselage
    draw.rounded_rectangle([ax - 88, ay - 10, ax + 92, ay + 14], radius=12, fill=(242, 245, 248), outline=(140, 155, 170))
    # Tail fin
    draw.polygon([(ax - 82, ay - 8), (ax - 55, ay - 8), (ax - 76, ay - 44), (ax - 92, ay - 44)], fill=(38, 120, 74))
    # Cockpit window
    draw.polygon([(ax + 68, ay - 6), (ax + 86, ay + 1), (ax + 68, ay + 3)], fill=(35, 50, 68))
    return img


def _draw_desert_canyon(seed: int) -> Image.Image:
    rng = random.Random(seed)
    w, h = 448, 336
    img = Image.new("RGB", (w, h), (120, 188, 232))
    draw = ImageDraw.Draw(img)
    # Sun
    draw.ellipse([340, 30, 396, 86], fill=(255, 238, 145))
    # Mesas & sandstone layers
    draw.polygon([(0, 220), (45, 105), (140, 105), (185, 220)], fill=(186, 92, 48))
    draw.polygon([(210, 220), (265, 92 + rng.randint(-8, 8)), (385, 92), (448, 220)], fill=(172, 78, 38))
    # Desert floor
    draw.rectangle([0, 220, w, h], fill=(214, 152, 86))
    for y in range(230, h, 24):
        draw.line([(0, y), (w, y)], fill=(196, 134, 72), width=2)
    return img


DOCUMENT_TOPICS: list[tuple[str, str, str]] = [
    (
        "01_vector_indexing_faiss.md",
        "Vector Indexing with FAISS FlatIP and HNSW",
        "FAISS provides both exact inner-product search via IndexFlatIP and fast approximate nearest-neighbor search via IndexHNSWFlat. For normalized embeddings, inner product equals cosine similarity. Collections under 10,000 vectors typically run exact search in under 2 milliseconds on CPU.",
    ),
    (
        "02_bm25_keyword_retrieval.md",
        "BM25 Lexical Scoring in Document Search",
        "Okapi BM25 scores documents by term frequency saturation and inverse document frequency. While dense semantic embeddings match synonyms and paraphrases, BM25 excels at exact part numbers, error codes, acronyms, and rare proper nouns.",
    ),
    (
        "03_reciprocal_rank_fusion.md",
        "Hybrid Search via Reciprocal Rank Fusion (RRF)",
        "Reciprocal Rank Fusion combines dense semantic retrieval rankings and BM25 lexical rankings without requiring score calibration. Using RRF constant k=60, items appearing near the top of both lists receive the strongest fused score.",
    ),
    (
        "04_clip_multimodal_space.md",
        "CLIP Contrastive Multimodal Embedding Space",
        "Contrastive Language-Image Pre-training projects visual patches and text tokens into a shared L2-normalized vector space. This enables zero-shot text-to-image retrieval and image-to-image visual similarity using the same index.",
    ),
    (
        "05_siglip_sigmoid_loss.md",
        "SigLIP Sigmoid Loss Vision Language Encoders",
        "SigLIP replaces softmax contrastive normalization with pairwise sigmoid loss during pre-training. It produces strong 768-dimensional image and text embeddings suitable for fine-grained natural language queries.",
    ),
    (
        "06_rtx3060_vram_budget.md",
        "VRAM Budgeting for NVIDIA RTX 3060 6 GB Laptop GPUs",
        "On a 6 GB VRAM laptop GPU, running inference in fp16 precision cuts model memory roughly in half compared to fp32. A balanced batch size of 16 images keeps peak VRAM safely under 2 GB while achieving high embedding throughput.",
    ),
    (
        "07_perceptual_image_hashing.md",
        "Perceptual Hashing vs Exact SHA-256 Duplicates",
        "SHA-256 detects byte-identical exact duplicate files, whereas perceptual hashing such as pHash and dHash compares low-frequency DCT visual structure. Perceptual near-duplicates survive JPEG recompression and resizing, unlike cryptographic hashes.",
    ),
    (
        "08_incremental_indexing_pipeline.md",
        "Incremental Indexing and File Change Detection",
        "Tracking file size, modification timestamp, and SHA-256 digests avoids re-embedding unchanged files during incremental updates. Missing files are marked cleanly and stale vector slots are compacted without touching original source files.",
    ),
    (
        "09_privacy_local_architecture.md",
        "Zero-Telemetry Local-First Privacy Architecture",
        "All embedding inference, SQLite metadata persistence, and vector storage execute strictly on localhost. User directories are scanned only when explicitly added to a collection, and symlink or Windows junction traversal is blocked.",
    ),
    (
        "10_document_chunking_strategies.md",
        "Overlapping Chunking for PDF and DOCX Parsing",
        "Long PDF and DOCX manuals are split into overlapping character windows while preserving page numbers. Overlap prevents semantic answers from being severed across chunk boundaries and improves recall in dense retrieval.",
    ),
    (
        "11_pca_embedding_projection.md",
        "Interpreting 2D PCA Projections of High-Dimensional Vectors",
        "Principal Component Analysis reduces 512-dimensional or 768-dimensional embeddings onto two orthogonal axes via SVD. While helpful for visual cluster exploration, 2D projections cannot preserve all pairwise high-dimensional cosine distances.",
    ),
    (
        "12_retrieval_evaluation_metrics.md",
        "Precision@K, Recall@K, MRR, and NDCG Explained",
        "Retrieval evaluation requires ground-truth relevance judgments. Precision@K measures result purity, Recall@K measures coverage of relevant items, Mean Reciprocal Rank evaluates the first relevant rank, and NDCG accounts for graded relevance.",
    ),
    (
        "13_cpu_fallback_inference.md",
        "Automatic CPU Fallback on Out-of-Memory Conditions",
        "When CUDA VRAM is exhausted or no NVIDIA GPU is present, the runtime halves batch size iteratively and falls back cleanly to multi-threaded CPU execution in fp32 precision without crashing the indexing queue.",
    ),
    (
        "14_model_isolation_compatibility.md",
        "Preventing Incompatible Vector Mixing Across Models",
        "Embeddings generated by OpenCLIP ViT-B/32 (512 dimensions) cannot be compared in the same vector index as SigLIP (768 dimensions) or MiniLM (384 dimensions). Changing a collection model triggers a mandatory re-index alert.",
    ),
    (
        "15_safe_model_loading.md",
        "Safe Model Loading Without Arbitrary Pickle Execution",
        "Importing local model checkpoints enforces safetensors or ONNX weight formats and rejects arbitrary pickle binaries. Integrity verification computes SHA-256 digests across every model configuration and weight file.",
    ),
    (
        "16_minilm_sentence_embeddings.md",
        "Compact Sentence Embeddings with All-MiniLM-L6-v2",
        "All-MiniLM-L6-v2 produces 384-dimensional normalized vectors in roughly 91 MB of storage. Its distilled 6-layer transformer architecture delivers sub-5ms query encoding even on laptop CPUs.",
    ),
    (
        "17_bge_small_retrieval.md",
        "Asymmetric Query Prefixes in BGE Small EN v1.5",
        "BAAI BGE Small EN v1.5 achieves strong English retrieval accuracy by prepending a search instruction prefix to queries while embedding document passages unprefixed in 384 dimensions.",
    ),
    (
        "18_multilingual_e5_turkish.md",
        "Multilingual E5 Small for Turkish and English Retrieval",
        "Multilingual E5 Small supports over 90 languages including Turkish and English using symmetric query and passage prefixes. It enables cross-lingual document search when English and Turkish technical notes coexist.",
    ),
    (
        "19_portable_windows_deployment.md",
        "Windows Portable Packaging Without Global Runtime Dependencies",
        "A self-contained Windows portable archive bundles the FastAPI backend, compiled React UI assets, and Python runtime so end users launch LocalAISemanticSearchStudio.exe without installing Node.js or global Python.",
    ),
    (
        "20_collection_isolation_design.md",
        "Isolated Collections for Images, Design Assets, and Research",
        "Each collection maintains its own SQLite records, vector files, thumbnails, and model bindings. Deleting a collection removes only the local index artifacts and never alters or deletes original user files on disk.",
    ),
    (
        "21_corrupt_file_resilience.md",
        "Fault-Tolerant Skipping of Corrupt Media and Empty PDFs",
        "Corrupt image headers or scanned PDFs with zero extractable text are caught per file, logged with diagnostic error messages, and isolated from healthy batches so remaining files complete indexing reliably.",
    ),
    (
        "22_thumbnail_caching_performance.md",
        "Thumbnail Pre-Rendering for Fast Visual Result Grids",
        "Generating 320px JPEG thumbnails during indexing allows the visual collection explorer and search grids to render dozens of high-resolution photographs instantaneously without decoding multi-megabyte originals on every scroll.",
    ),
    (
        "23_duplicate_review_workflow.md",
        "Non-Destructive Duplicate Inspection and Reporting",
        "Duplicate Finder distinguishes exact cryptographic matches, perceptual hash near-duplicates, and semantically similar scenes. Side-by-side resolution and file-size comparisons let users export CSV or HTML reports without risky auto-deletion.",
    ),
    (
        "24_windows_junction_security.md",
        "Protecting Directory Walkers Against Symlink Loops",
        "Before descending into subdirectories, the file discovery walker checks POSIX symlinks and Windows FILE_ATTRIBUTE_REPARSE_POINT flags. Skipping junctions prevents infinite traversal cycles and unauthorized directory escapes.",
    ),
]


def ensure_sample_dataset(force_rebuild: bool = False) -> dict[str, Any]:
    """Generate the deterministic synthetic sample dataset (40 images, 24 docs, 30 eval queries)."""
    root = get_sample_dataset_dir()
    gt_path = root / "ground_truth.json"
    img_dir = root / "images"
    doc_dir = root / "documents"

    if gt_path.exists() and not force_rebuild:
        try:
            data = json.loads(gt_path.read_text(encoding="utf-8"))
            if len(data.get("text_to_image_queries", [])) >= 12 and img_dir.exists() and doc_dir.exists():
                return data
        except Exception:
            pass

    if root.exists() and force_rebuild:
        shutil.rmtree(root)

    img_dir.mkdir(parents=True, exist_ok=True)
    doc_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        ("red_sports_car", _draw_sports_car_mountain, "A red sports car on a mountain road"),
        ("modern_glass_architecture", _draw_modern_architecture, "Modern architecture with glass windows"),
        ("ocean_sunset", _draw_ocean_sunset, "A sunset over the ocean"),
        ("snowy_forest", _draw_snowy_forest, "A forest covered in snow"),
        ("airplane_clouds", _draw_airplane_clouds, "An airplane flying above clouds"),
        ("desert_canyon", _draw_desert_canyon, "A desert canyon under a clear sky"),
    ]

    cat_files: dict[str, list[str]] = {c[0]: [] for c in categories}
    for cat_key, drawer, _ in categories:
        for i in range(1, 7):
            im = drawer(seed=hash((cat_key, i)) & 0xFFFF)
            fname = f"{cat_key}_{i:02d}.png"
            im.save(img_dir / fname, format="PNG")
            cat_files[cat_key].append(fname)

    # Create 2 exact duplicates (byte-identical copies)
    exact_pairs = [
        ("red_sports_car_01.png", "red_sports_car_01_exact_copy.png"),
        ("ocean_sunset_02.png", "ocean_sunset_02_exact_copy.png"),
    ]
    for src_name, dst_name in exact_pairs:
        shutil.copyfile(img_dir / src_name, img_dir / dst_name)

    # Create 2 perceptual near-duplicates (JPEG recompress + resize + slight brightness)
    near_pairs = [
        ("modern_glass_architecture_01.png", "modern_glass_architecture_01_near_dup.jpg"),
        ("snowy_forest_02.png", "snowy_forest_02_near_dup.jpg"),
    ]
    for src_name, dst_name in near_pairs:
        with Image.open(img_dir / src_name) as im:
            resized = im.resize((384, 288), Image.Resampling.LANCZOS)
            adjusted = ImageEnhance.Brightness(resized).enhance(1.06)
            adjusted.save(img_dir / dst_name, format="JPEG", quality=82)

    # Write 24 markdown documents
    for fname, title, body in DOCUMENT_TOPICS:
        content = f"# {title}\n\n{body}\n"
        (doc_dir / fname).write_text(content, encoding="utf-8")

    # Build 30 objective ground-truth queries (12 T2I + 6 I2I + 12 Doc)
    t2i_queries = [
        {
            "query_id": "t2i-01",
            "query": "A red sports car on a mountain road",
            "relevant": {f: 2 for f in cat_files["red_sports_car"]},
        },
        {
            "query_id": "t2i-02",
            "query": "Crimson race car driving on highway in green hills",
            "relevant": {f: 2 for f in cat_files["red_sports_car"]},
        },
        {
            "query_id": "t2i-03",
            "query": "Modern architecture with glass windows",
            "relevant": {f: 2 for f in cat_files["modern_glass_architecture"]},
        },
        {
            "query_id": "t2i-04",
            "query": "Contemporary skyscraper facade with blue glass panels",
            "relevant": {f: 2 for f in cat_files["modern_glass_architecture"]},
        },
        {
            "query_id": "t2i-05",
            "query": "A sunset over the ocean",
            "relevant": {f: 2 for f in cat_files["ocean_sunset"]},
        },
        {
            "query_id": "t2i-06",
            "query": "Golden sun reflecting on dark sea waves at dusk",
            "relevant": {f: 2 for f in cat_files["ocean_sunset"]},
        },
        {
            "query_id": "t2i-07",
            "query": "A forest covered in snow",
            "relevant": {f: 2 for f in cat_files["snowy_forest"]},
        },
        {
            "query_id": "t2i-08",
            "query": "Winter evergreen pine trees with white snow",
            "relevant": {f: 2 for f in cat_files["snowy_forest"]},
        },
        {
            "query_id": "t2i-09",
            "query": "An airplane flying above clouds",
            "relevant": {f: 2 for f in cat_files["airplane_clouds"]},
        },
        {
            "query_id": "t2i-10",
            "query": "Commercial jet aircraft in blue sky over white cloud layer",
            "relevant": {f: 2 for f in cat_files["airplane_clouds"]},
        },
        {
            "query_id": "t2i-11",
            "query": "Desert canyon sandstone rock formations under sun",
            "relevant": {f: 2 for f in cat_files["desert_canyon"]},
        },
        {
            "query_id": "t2i-12",
            "query": "Arid orange mesa cliffs in a sunny desert landscape",
            "relevant": {f: 2 for f in cat_files["desert_canyon"]},
        },
    ]

    i2i_queries = [
        {
            "query_id": f"i2i-{idx:02d}",
            "reference_image": cat_files[cat_key][0],
            "relevant": {f: 2 for f in cat_files[cat_key][1:]},
        }
        for idx, (cat_key, _, _) in enumerate(categories, start=1)
    ]

    doc_queries = [
        {"query_id": "doc-01", "query": "How does FAISS IndexHNSWFlat compare to IndexFlatIP?", "relevant": {"01_vector_indexing_faiss.md": 2}},
        {"query_id": "doc-02", "query": "Why use BM25 for exact part numbers and error codes?", "relevant": {"02_bm25_keyword_retrieval.md": 2, "03_reciprocal_rank_fusion.md": 1}},
        {"query_id": "doc-03", "query": "Combining dense retrieval and keyword ranking with RRF k=60", "relevant": {"03_reciprocal_rank_fusion.md": 2}},
        {"query_id": "doc-04", "query": "Shared multimodal vector space for images and text tokens", "relevant": {"04_clip_multimodal_space.md": 2, "05_siglip_sigmoid_loss.md": 1}},
        {"query_id": "doc-05", "query": "Memory usage on RTX 3060 6 GB laptop GPU with fp16", "relevant": {"06_rtx3060_vram_budget.md": 2}},
        {"query_id": "doc-06", "query": "Difference between SHA-256 exact hash and pHash near duplicates", "relevant": {"07_perceptual_image_hashing.md": 2, "23_duplicate_review_workflow.md": 1}},
        {"query_id": "doc-07", "query": "Avoiding re-embedding unchanged files during incremental indexing", "relevant": {"08_incremental_indexing_pipeline.md": 2}},
        {"query_id": "doc-08", "query": "Blocking Windows junctions and symlinks in directory scans", "relevant": {"24_windows_junction_security.md": 2, "09_privacy_local_architecture.md": 1}},
        {"query_id": "doc-09", "query": "Overlapping chunks for PDF and DOCX page extraction", "relevant": {"10_document_chunking_strategies.md": 2}},
        {"query_id": "doc-10", "query": "Limitations of 2D PCA projection of embedding vectors", "relevant": {"11_pca_embedding_projection.md": 2}},
        {"query_id": "doc-11", "query": "Handling CUDA out of memory with CPU fallback", "relevant": {"13_cpu_fallback_inference.md": 2, "06_rtx3060_vram_budget.md": 1}},
        {"query_id": "doc-12", "query": "Supporting Turkish and English text retrieval with E5", "relevant": {"18_multilingual_e5_turkish.md": 2}},
    ]

    ground_truth = {
        "dataset_name": "Synthetic Multimodal Evaluation Benchmark v1",
        "dataset_disclaimer": "Programmatically generated privacy-safe test dataset. Synthetic metrics measure controlled retrieval behavior and are not equivalent to unconstrained real-world photography benchmarks.",
        "image_count": 40,
        "document_count": 24,
        "total_queries": len(t2i_queries) + len(i2i_queries) + len(doc_queries),
        "exact_duplicate_pairs": exact_pairs,
        "near_duplicate_pairs": near_pairs,
        "text_to_image_queries": t2i_queries,
        "image_to_image_queries": i2i_queries,
        "document_queries": doc_queries,
    }
    gt_path.write_text(json.dumps(ground_truth, indent=2), encoding="utf-8")
    return ground_truth

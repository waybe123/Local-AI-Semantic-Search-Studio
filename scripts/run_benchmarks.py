"""Run full real-hardware benchmarks across models & retrieval modes and save reproducible JSON/Markdown artifacts."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.api.routes import AppContext
from app.config import RuntimeSettings
from app.evaluation.datasets import ensure_sample_dataset, get_sample_dataset_dir
from app.hardware.analyzer import detect_hardware
from app.indexing.vector_index import PersistentVectorStore
from app.search.duplicates import detect_duplicates
from app.storage.database import StudioDatabase


def main() -> None:
    hw = detect_hardware()
    print("Hardware:", json.dumps(hw.to_dict(), indent=2))

    gt = ensure_sample_dataset(force_rebuild=False)
    ctx = AppContext(db=StudioDatabase())
    settings = RuntimeSettings(
        device_preference="cuda" if hw.cuda_available else "cpu",
        precision="fp16" if hw.cuda_available else "fp32",
        batch_size=16 if hw.cuda_available else 8,
    )

    runs = []
    # 1. Text-to-image & Image-to-image: OpenCLIP ViT-B-32 vs SigLIP Base Patch16
    for mm_model in ("openclip-vit-b-32", "siglip-vit-b-16"):
        print(f"\n=== Running Text-to-Image & Image-to-Image with {mm_model} ===")
        runs.append(ctx.eval_studio.run_benchmark("text_to_image", multimodal_model_id=mm_model, settings=settings))
        runs.append(ctx.eval_studio.run_benchmark("image_to_image", multimodal_model_id=mm_model, settings=settings))

    # 2. Duplicate detection
    runs.append(ctx.eval_studio.run_benchmark("duplicate_detection", multimodal_model_id="openclip-vit-b-32", settings=settings))

    # 3. Document retrieval: Semantic vs BM25 vs Hybrid RRF across MiniLM and BGE-Small
    for txt_model in ("all-minilm-l6-v2", "bge-small-en-v1.5"):
        for cat in ("document_semantic", "document_bm25", "document_hybrid"):
            print(f"\n=== Running {cat} with {txt_model} ===")
            runs.append(ctx.eval_studio.run_benchmark(cat, text_model_id=txt_model, settings=settings))

    # 4. Also create & index the default Sample Demo Collection for UI screenshots & interactive use
    img_dir = get_sample_dataset_dir() / "images"
    doc_dir = get_sample_dataset_dir() / "documents"
    existing = {c["name"]: c for c in ctx.db.list_collections()}
    if "Sample Demo Collection" not in existing:
        demo = ctx.db.create_collection(
            name="Sample Demo Collection",
            description="Built-in synthetic multimodal test library (40 images + 24 technical notes).",
            modality="mixed",
            multimodal_model_id="openclip-vit-b-32",
            text_model_id="all-minilm-l6-v2",
        )
        ctx.db.add_source(demo["id"], str(img_dir), "folder")
        ctx.db.add_source(demo["id"], str(doc_dir), "folder")
        demo_job = ctx.pipeline.run_sync(demo["id"], mode="reindex", settings=settings)
    else:
        demo = existing["Sample Demo Collection"]
        demo_job = ctx.pipeline.run_sync(demo["id"], mode="incremental", settings=settings)

    # 5. Real search examples on Sample Demo Collection
    sample_t2i = []
    for q in [
        "A red sports car on a mountain road",
        "Modern architecture with glass windows",
        "A sunset over the ocean",
        "A forest covered in snow",
        "An airplane flying above clouds",
    ]:
        res = ctx.search_engine.text_to_image(demo["id"], q, top_k=5, settings=settings)
        sample_t2i.append(
            {
                "query": q,
                "latency_ms": res["latency_ms"],
                "top_3": [
                    {"file_name": r["file_name"], "similarity_score": r["similarity_score"]}
                    for r in res["results"][:3]
                ],
            }
        )

    ref_img = img_dir / "red_sports_car_01.png"
    sample_i2i = ctx.search_engine.image_to_image(demo["id"], ref_img, top_k=5, settings=settings)
    sample_doc = ctx.search_engine.search_documents(
        demo["id"], "How does Reciprocal Rank Fusion combine dense and BM25 rankings?", mode="hybrid", top_k=3, settings=settings
    )
    sample_dup = detect_duplicates(ctx.db, demo["id"], phash_max_distance=8, embedding_threshold=0.92)

    # 6. Real FAISS FlatIP vs FAISS HNSW vs NumPy Flat vector search micro-benchmark (10,000 x 512-d)
    import numpy as np
    rng = np.random.default_rng(7)
    bench_vecs = rng.normal(size=(10000, 512)).astype(np.float32)
    q_vec = rng.normal(size=(1, 512)).astype(np.float32)
    vector_bench = {}
    for backend in ("numpy_flat", "faiss_flat", "faiss_hnsw"):
        st = PersistentVectorStore("__vec_bench", "images")
        t_build0 = time.perf_counter()
        st.save(bench_vecs, model_id="bench", dimension=512, backend=backend)  # type: ignore[arg-type]
        build_ms = round((time.perf_counter() - t_build0) * 1000.0, 2)
        t_q0 = time.perf_counter()
        for _ in range(50):
            st.search(q_vec, top_k=10)
        mean_q_ms = round(((time.perf_counter() - t_q0) * 1000.0) / 50.0, 3)
        vector_bench[backend] = {"build_ms": build_ms, "mean_search_ms": mean_q_ms, "vectors": 10000, "dim": 512}
        st.clear()

    summary = {
        "hardware": hw.to_dict(),
        "dataset": {
            "name": gt["dataset_name"],
            "images": gt["image_count"],
            "documents": gt["document_count"],
            "total_queries": gt["total_queries"],
        },
        "demo_indexing_job": demo_job,
        "evaluation_runs": [
            {"name": r["name"], "category": r["category"], "model_id": r["model_id"], "metrics": r["metrics"]}
            for r in runs
        ],
        "sample_text_to_image": sample_t2i,
        "sample_image_to_image": {
            "reference": "red_sports_car_01.png",
            "latency_ms": sample_i2i["latency_ms"],
            "top_3": [
                {"file_name": r["file_name"], "similarity_score": r["similarity_score"]}
                for r in sample_i2i["results"][:3]
            ],
        },
        "sample_document_hybrid": {
            "query": sample_doc["query"],
            "latency_ms": sample_doc["latency_ms"],
            "top_3": [
                {"file_name": r["file_name"], "score": r["score"], "dense_rank": r["dense_rank"], "bm25_rank": r["bm25_rank"]}
                for r in sample_doc["results"][:3]
            ],
        },
        "sample_duplicates": sample_dup["summary"],
        "vector_index_benchmark_10k": vector_bench,
    }

    out_path = ROOT / "sample_dataset" / "benchmark_results.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()

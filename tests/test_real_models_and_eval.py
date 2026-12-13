"""Real hardware & model end-to-end tests: CUDA + CPU embedding, indexing, search, duplicates, evaluation."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import pytest
import torch
from PIL import Image

from app.api.routes import AppContext
from app.config import RuntimeSettings
from app.evaluation.datasets import ensure_sample_dataset, get_sample_dataset_dir
from app.search.duplicates import detect_duplicates
from app.storage.database import StudioDatabase


@pytest.fixture()
def real_ctx(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> AppContext:
    # Keep downloaded models in a persistent workspace data/models cache so we don't re-download every test
    proj_models = Path(__file__).resolve().parent.parent / "data" / "models"
    proj_models.mkdir(parents=True, exist_ok=True)
    data_dir = tmp_path / "e2e_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    # Symlink or copy? Use LSSS_DATA_DIR=e2e_data and pre-populate models_dir helper via env/monkeypatch
    monkeypatch.setenv("LSSS_DATA_DIR", str(data_dir))
    monkeypatch.setattr("app.models.manager.get_models_dir", lambda: proj_models)
    return AppContext(db=StudioDatabase(db_path=data_dir / "studio.db"))


def test_real_cuda_and_cpu_embeddings_and_full_pipeline(real_ctx: AppContext, tmp_path: Path) -> None:
    gt = ensure_sample_dataset(force_rebuild=False)
    root = get_sample_dataset_dir()
    assert gt["image_count"] == 40
    assert gt["document_count"] == 24

    # 1. Verify real CPU & GPU embedding generation with OpenCLIP ViT-B-32 and All-MiniLM-L6-v2
    img_samples = sorted((root / "images").glob("*.png"))[:4]
    cpu_settings = RuntimeSettings(device_preference="cpu", precision="fp32", batch_size=2)
    cpu_vecs, cpu_stats = real_ctx.runtime.embed_images(img_samples, "openclip-vit-b-32", cpu_settings)
    assert cpu_vecs.shape == (4, 512)
    assert cpu_stats["device"] == "cpu"

    if torch.cuda.is_available():
        gpu_settings = RuntimeSettings(device_preference="cuda", precision="fp16", batch_size=16)
        gpu_vecs, gpu_stats = real_ctx.runtime.embed_images(img_samples, "openclip-vit-b-32", gpu_settings)
        assert gpu_vecs.shape == (4, 512)
        assert gpu_stats["device"] == "cuda"
        # Cosine similarity between fp32 CPU and fp16 CUDA embeddings of same images must be > 0.99
        diag_sim = float((cpu_vecs * gpu_vecs).sum(axis=1).mean())
        assert diag_sim > 0.99

    # 2. Index 40 images + 24 docs into an isolated collection + test incremental skip/modify/missing/corrupt
    work_imgs = tmp_path / "work_imgs"
    shutil.copytree(root / "images", work_imgs)
    # Add 1 corrupt image to verify fault-tolerant skipping
    (work_imgs / "broken_corrupt.jpg").write_bytes(b"corrupt-bytes")

    col = real_ctx.db.create_collection("Real E2E Collection", modality="mixed")
    real_ctx.db.add_source(col["id"], str(work_imgs), "folder")
    real_ctx.db.add_source(col["id"], str(root / "documents"), "folder")

    active_settings = RuntimeSettings(
        device_preference="auto",
        precision="fp16" if torch.cuda.is_available() else "fp32",
        batch_size=16,
    )
    job1 = real_ctx.pipeline.run_sync(col["id"], mode="incremental", settings=active_settings)
    assert job1["status"] == "completed"
    assert job1["indexed_files"] == 64  # 40 valid images + 24 docs
    assert job1["failed_files"] == 1    # 1 corrupt image skipped safely

    # Incremental re-run must skip all 64 unchanged files without re-embedding
    job2 = real_ctx.pipeline.run_sync(col["id"], mode="incremental", settings=active_settings)
    assert job2["skipped_files"] == 64
    assert job2["indexed_files"] == 0

    # Modify 1 image and delete 1 copy -> incremental indexing detects 1 modified and 1 missing
    (work_imgs / "red_sports_car_01_exact_copy.png").unlink()
    Image.new("RGB", (448, 336), (12, 180, 90)).save(work_imgs / "desert_canyon_06.png")
    time.sleep(0.02)
    job3 = real_ctx.pipeline.run_sync(col["id"], mode="incremental", settings=active_settings)
    assert job3["missing_files"] >= 1
    assert job3["indexed_files"] >= 1

    # 3. Text-to-image search
    t2i = real_ctx.search_engine.text_to_image(col["id"], "A red sports car on a mountain road", top_k=5)
    assert len(t2i["results"]) == 5
    assert any("red_sports_car" in r["file_name"] for r in t2i["results"][:3])

    # Search cancellation test
    ev = real_ctx.search_engine.register_search("cancel-me")
    ev.set()
    cancelled = real_ctx.search_engine.text_to_image(col["id"], "ocean", search_id="cancel-me")
    assert cancelled["cancelled"] is True

    # 4. Image-to-image search
    ref_img = root / "images" / "ocean_sunset_01.png"
    i2i = real_ctx.search_engine.image_to_image(col["id"], ref_img, top_k=5)
    assert len(i2i["results"]) == 5
    assert any("ocean_sunset" in r["file_name"] for r in i2i["results"][:3])

    # 5. Semantic, BM25, and Hybrid RRF document search
    q_doc = "How does Reciprocal Rank Fusion combine dense and BM25 rankings?"
    d_sem = real_ctx.search_engine.search_documents(col["id"], q_doc, mode="semantic", top_k=5)
    d_bm25 = real_ctx.search_engine.search_documents(col["id"], q_doc, mode="bm25", top_k=5)
    d_hyb = real_ctx.search_engine.search_documents(col["id"], q_doc, mode="hybrid", top_k=5)
    assert d_sem["results"][0]["file_name"] == "03_reciprocal_rank_fusion.md"
    assert d_bm25["results"][0]["file_name"] == "03_reciprocal_rank_fusion.md"
    assert d_hyb["results"][0]["file_name"] == "03_reciprocal_rank_fusion.md"

    # 6. Exact + Near-duplicate detection
    dup = detect_duplicates(real_ctx.db, col["id"], phash_max_distance=8, embedding_threshold=0.92)
    assert dup["summary"]["exact_duplicate_groups"] >= 1
    assert dup["summary"]["perceptual_near_duplicate_groups"] >= 1

    # 7. Run Evaluation Studio benchmark categories
    ev_t2i = real_ctx.eval_studio.run_benchmark("text_to_image", multimodal_model_id="openclip-vit-b-32", settings=active_settings)
    assert ev_t2i["metrics"]["query_count"] == 12
    assert ev_t2i["metrics"]["mrr"] > 0.5
    ev_hyb = real_ctx.eval_studio.run_benchmark("document_hybrid", text_model_id="all-minilm-l6-v2", settings=active_settings)
    assert ev_hyb["metrics"]["query_count"] == 12
    assert ev_hyb["metrics"]["mrr"] > 0.8

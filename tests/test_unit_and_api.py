"""Unit and FastAPI integration tests covering security, parsing, vector indexes, and API contracts."""

from __future__ import annotations

import os
from pathlib import Path

import docx
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image
from pypdf import PdfWriter

from app.config import RuntimeSettings
from app.hardware.analyzer import apply_inference_profile, detect_hardware, resolve_execution_device
from app.indexing.discovery import discover_from_sources, validate_user_source_path
from app.indexing.parsers import parse_and_thumbnail_image, parse_document
from app.indexing.vector_index import PersistentVectorStore
from app.main import create_app
from app.models.manager import ModelManager


@pytest.fixture()
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    data_dir = tmp_path / "studio_data"
    data_dir.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("LSSS_DATA_DIR", str(data_dir))
    return data_dir


def test_hardware_detection_and_profiles(isolated_env: Path) -> None:
    hw = detect_hardware(isolated_env)
    assert hw.cpu_physical_cores >= 1
    assert hw.cpu_logical_threads >= hw.cpu_physical_cores
    assert hw.ram_total_gb > 0
    assert hw.disk_free_gb > 0
    assert hw.recommended_device in {"cuda", "cpu"}
    assert resolve_execution_device("cpu") == "cpu"

    base = RuntimeSettings()
    low = apply_inference_profile(base, "low_memory", hw)
    high = apply_inference_profile(base, "high_throughput", hw)
    assert low.batch_size <= high.batch_size


def test_path_security_and_symlink_rejection(tmp_path: Path) -> None:
    with pytest.raises(ValueError):
        validate_user_source_path("")
    with pytest.raises(ValueError):
        validate_user_source_path("C:\\")

    real_dir = tmp_path / "safe_folder"
    real_dir.mkdir()
    img_path = real_dir / "sample.png"
    Image.new("RGB", (64, 64), (34, 197, 94)).save(img_path)

    # Create a Windows junction/symlink if permitted and confirm discovery skips it safely
    link_dir = real_dir / "linked_sub"
    try:
        os.symlink(tmp_path, link_dir, target_is_directory=True)
        files, warnings = discover_from_sources([{"source_path": str(real_dir), "source_type": "folder"}])
        assert any("symlink" in w["error"].lower() for w in warnings)
        assert len(files) == 1
    except OSError:
        # Symlink creation may require Developer Mode on Windows; validate direct path still works
        files, _ = discover_from_sources([{"source_path": str(real_dir), "source_type": "folder"}])
        assert len(files) == 1


def test_image_and_document_parsers_including_pdf_docx_and_corrupt(isolated_env: Path, tmp_path: Path) -> None:
    # 1. Valid image
    img_p = tmp_path / "valid.png"
    Image.new("RGB", (128, 96), (21, 128, 61)).save(img_p)
    parsed_img = parse_and_thumbnail_image(img_p, "col1", "f1")
    assert parsed_img.width == 128 and parsed_img.height == 96
    assert len(parsed_img.sha256) == 64
    assert len(parsed_img.phash) > 0
    assert Path(parsed_img.thumbnail_path).exists()

    # 2. Corrupt image raises controlled error
    bad_img = tmp_path / "corrupt.jpg"
    bad_img.write_bytes(b"not-a-valid-jpeg-header")
    with pytest.raises(Exception):
        parse_and_thumbnail_image(bad_img, "col1", "f2")

    # 3. TXT & MD
    txt_p = tmp_path / "notes.txt"
    txt_p.write_text("Semantic vector search runs locally without cloud APIs. " * 20, encoding="utf-8")
    p_txt = parse_document(txt_p, chunk_size=200, chunk_overlap=40)
    assert len(p_txt.chunks) >= 2

    # 4. DOCX
    docx_p = tmp_path / "manual.docx"
    d = docx.Document()
    d.add_paragraph("Local AI Semantic Search Studio extracts paragraphs from DOCX files reliably.")
    d.save(docx_p)
    p_docx = parse_document(docx_p)
    assert len(p_docx.chunks) == 1
    assert "DOCX files" in p_docx.chunks[0].text

    # 5. PDF (minimal valid PDF)
    pdf_p = tmp_path / "empty.pdf"
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    with pdf_p.open("wb") as f:
        writer.write(f)
    p_pdf = parse_document(pdf_p)
    assert p_pdf.page_count == 1


def test_vector_index_backends_persistence_and_consistency(isolated_env: Path) -> None:
    rng = np.random.default_rng(42)
    vecs = rng.normal(size=(25, 64)).astype(np.float32)

    for backend in ("numpy_flat", "faiss_flat", "faiss_hnsw"):
        store = PersistentVectorStore(f"col_{backend}", "images")
        meta = store.save(vecs, model_id="openclip-vit-b-32", dimension=64, backend=backend)  # type: ignore[arg-type]
        assert meta["vector_count"] == 25
        hits, used = store.search(vecs[3], top_k=5)
        assert hits[0].slot == 3
        assert hits[0].score > 0.99
        assert used == backend

        val = store.validate_consistency(25, "openclip-vit-b-32", 64)
        assert val["consistent"] is True

        bad_val = store.validate_consistency(25, "siglip-vit-b-16", 768)
        assert bad_val["consistent"] is False


def test_safe_local_model_import_blocks_untrusted_pickle(isolated_env: Path, tmp_path: Path) -> None:
    mgr = ModelManager()
    unsafe_dir = tmp_path / "unsafe_ckpt"
    unsafe_dir.mkdir()
    (unsafe_dir / "pytorch_model.bin").write_bytes(b"pickle-bytes")
    with pytest.raises(ValueError, match="safetensors"):
        mgr.import_local_model(unsafe_dir, "unsafe-model", "Unsafe", ["text"], 384)

    safe_dir = tmp_path / "safe_ckpt"
    safe_dir.mkdir()
    (safe_dir / "model.safetensors").write_bytes(b"stub-safetensors")
    (safe_dir / "config.json").write_text("{}", encoding="utf-8")
    spec = mgr.import_local_model(safe_dir, "custom-safe-e5", "Custom Safe E5", ["text"], 384)
    assert spec.model_id == "custom-safe-e5"
    assert mgr.verify_integrity("custom-safe-e5")["valid"] is True


def test_api_collection_isolation_upload_limit_and_reports(isolated_env: Path, tmp_path: Path) -> None:
    app = create_app(db_path=isolated_env / "test.db")
    client = TestClient(app)

    assert client.get("/api/health").status_code == 200
    assert client.get("/api/hardware").status_code == 200

    # Create two isolated collections
    c1 = client.post("/api/collections", json={"name": "Col A", "modality": "image"}).json()
    c2 = client.post("/api/collections", json={"name": "Col B", "modality": "document"}).json()
    assert c1["id"] != c2["id"]

    # Model change triggers reindex alert when vectors exist (verify update endpoint works)
    upd = client.put(f"/api/collections/{c1['id']}/models", json={"multimodal_model_id": "siglip-vit-b-16"})
    assert upd.status_code == 200
    assert upd.json()["multimodal_model_id"] == "siglip-vit-b-16"

    # Upload limit enforcement
    client.put("/api/settings", json={**client.get("/api/settings").json(), "max_upload_mb": 1})
    oversized = b"0" * (1024 * 1024 + 100)
    up_res = client.post(
        "/api/search/image-to-image",
        data={"collection_id": c1["id"], "top_k": "5", "min_score": "0.0"},
        files={"file": ("big.png", oversized, "image/png")},
    )
    assert up_res.status_code == 413

    # Export report with path redaction
    exp = client.post(
        "/api/reports/export",
        json={
            "report_kind": "test",
            "title": "Privacy Report",
            "format": "json",
            "redact_paths": True,
            "payload": {"results": [{"file_path": "C:\\Users\\secret\\photo.png", "score": 0.91}]},
        },
    )
    assert exp.status_code == 200
    body = exp.json()
    assert "[REDACTED]/photo.png" in body["content"]
    assert "C:\\\\Users\\\\secret" not in body["content"]

    # Deleting Col A leaves Col B intact and never deletes original files
    folder = tmp_path / "orig_pics"
    folder.mkdir()
    orig_file = folder / "keep_me.png"
    Image.new("RGB", (64, 64), (10, 20, 30)).save(orig_file)
    client.post(f"/api/collections/{c1['id']}/sources", json={"source_path": str(folder), "source_type": "folder"})
    del_res = client.delete(f"/api/collections/{c1['id']}")
    assert del_res.status_code == 200
    assert orig_file.exists()
    assert client.get(f"/api/collections/{c2['id']}").status_code == 200

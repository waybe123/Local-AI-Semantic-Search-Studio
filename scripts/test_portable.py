"""Verify the portable ZIP by extracting to a temp folder, launching the EXE, and running real indexing & search."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parent.parent
ZIP_PATH = ROOT / "portable_dist" / "LocalAISemanticSearchStudio-v1.0.0-win64-portable.zip"
SAMPLE_IMAGES = ROOT / "sample_dataset" / "images"
SAMPLE_DOCS = ROOT / "sample_dataset" / "documents"
CACHED_MODELS = ROOT / "data" / "models"


def wait_for_health(base_url: str, timeout: float = 45.0) -> dict:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = httpx.get(f"{base_url}/api/health", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except Exception:
            pass
        time.sleep(0.5)
    raise TimeoutError("Portable EXE failed to respond on /api/health")


def main() -> int:
    if not ZIP_PATH.exists():
        raise FileNotFoundError(f"Missing portable ZIP: {ZIP_PATH}")

    with tempfile.TemporaryDirectory(prefix="lsss_portable_verify_") as tmp:
        tmp_dir = Path(tmp)
        print(f"Extracting {ZIP_PATH.name} into {tmp_dir} ...", flush=True)
        with zipfile.ZipFile(ZIP_PATH, "r") as zf:
            zf.extractall(tmp_dir)

        exe_path = tmp_dir / "LocalAISemanticSearchStudio" / "LocalAISemanticSearchStudio.exe"
        assert exe_path.exists(), f"Missing EXE at {exe_path}"
        portable_data = exe_path.parent / "data"

        # Seed lightweight cached model weights into temp portable data/models to test offline/local execution
        # (confirming models were NOT bundled inside the ZIP!)
        assert not (portable_data / "models" / "openclip-vit-b-32").exists(), "Model weights must NOT be bundled in ZIP!"
        (portable_data / "models").mkdir(parents=True, exist_ok=True)
        for mid in ("openclip-vit-b-32", "all-minilm-l6-v2"):
            src = CACHED_MODELS / mid
            if src.exists():
                shutil.copytree(src, portable_data / "models" / mid)

        port = 8445
        base_url = f"http://127.0.0.1:{port}"
        env = os.environ.copy()
        env["LSSS_NO_BROWSER"] = "1"
        env.pop("LSSS_DATA_DIR", None)

        print(f"Launching portable EXE on {base_url} ...", flush=True)
        proc = subprocess.Popen(
            [str(exe_path), "--port", str(port), "--no-browser"],
            cwd=str(exe_path.parent),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        try:
            health = wait_for_health(base_url, timeout=60.0)
            print("Portable health:", health, flush=True)
            assert health["status"] == "ok"

            # Verify React UI is served from bundled frontend/dist
            ui_res = httpx.get(base_url, timeout=5.0)
            assert ui_res.status_code == 200 and "Local AI Semantic Search Studio" in ui_res.text

            hw = httpx.get(f"{base_url}/api/hardware", timeout=45.0).json()
            print("Portable hardware:", hw["gpu_name"], "CUDA:", hw["cuda_available"], flush=True)

            # Create collection & add small sample subset (12 images + 6 docs)
            col = httpx.post(
                f"{base_url}/api/collections",
                json={"name": "Portable Smoke Collection", "modality": "mixed"},
                timeout=10.0,
            ).json()

            sub_imgs = tmp_dir / "test_imgs"
            sub_docs = tmp_dir / "test_docs"
            sub_imgs.mkdir()
            sub_docs.mkdir()
            for p in sorted(SAMPLE_IMAGES.glob("*.png"))[:12]:
                shutil.copy2(p, sub_imgs / p.name)
            for p in sorted(SAMPLE_DOCS.glob("*.md"))[:6]:
                shutil.copy2(p, sub_docs / p.name)

            httpx.post(
                f"{base_url}/api/collections/{col['id']}/sources",
                json={"source_path": str(sub_imgs), "source_type": "folder"},
                timeout=10.0,
            ).raise_for_status()
            httpx.post(
                f"{base_url}/api/collections/{col['id']}/sources",
                json={"source_path": str(sub_docs), "source_type": "folder"},
                timeout=10.0,
            ).raise_for_status()

            httpx.post(
                f"{base_url}/api/collections/{col['id']}/index",
                json={"mode": "incremental"},
                timeout=10.0,
            ).raise_for_status()

            # Poll indexing completion
            for _ in range(120):
                prog = httpx.get(f"{base_url}/api/collections/{col['id']}/index/progress", timeout=5.0).json()
                if prog.get("status") in {"completed", "failed", "cancelled"}:
                    print("Portable indexing finished:", prog["status"], "indexed:", prog["indexed_files"], "device:", prog["device_used"], flush=True)
                    assert prog["status"] == "completed"
                    assert prog["indexed_files"] == 18
                    break
                time.sleep(0.5)
            else:
                raise TimeoutError("Portable indexing timed out")

            # Real text-to-image search on portable EXE
            t2i = httpx.post(
                f"{base_url}/api/search/text-to-image",
                json={"collection_id": col["id"], "query": "An airplane flying above clouds", "top_k": 3},
                timeout=30.0,
            ).json()
            print("Portable T2I top result:", t2i["results"][0]["file_name"], "score:", t2i["results"][0]["similarity_score"], flush=True)
            assert len(t2i["results"]) == 3

            # Real document hybrid search on portable EXE
            doc_res = httpx.post(
                f"{base_url}/api/search/documents",
                json={"collection_id": col["id"], "query": "Reciprocal Rank Fusion BM25", "mode": "hybrid", "top_k": 3},
                timeout=30.0,
            ).json()
            print("Portable Doc Hybrid top result:", doc_res["results"][0]["file_name"], flush=True)
            assert doc_res["results"][0]["file_name"] == "03_reciprocal_rank_fusion.md"

            print("PORTABLE VERIFICATION PASSED SUCCESSFULLY!")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

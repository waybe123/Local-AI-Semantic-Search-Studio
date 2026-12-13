"""Retrieval Evaluation Studio computing real Precision@K, Recall@K, MRR, Hit Rate, NDCG, latency, and VRAM."""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np

from app.config import RuntimeSettings, load_settings
from app.evaluation.datasets import ensure_sample_dataset, get_sample_dataset_dir
from app.indexing.pipeline import IndexingPipeline
from app.models.runtime import EmbeddingRuntime
from app.search.duplicates import detect_duplicates
from app.search.engine import SearchEngine
from app.storage.database import StudioDatabase


def compute_ir_metrics(
    ranked_names: list[str],
    relevant_map: dict[str, int],
    k_values: tuple[int, ...] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Compute real IR metrics from ground-truth graded relevance labels."""
    total_rel = sum(1 for v in relevant_map.values() if v > 0)
    if total_rel == 0:
        return {}

    metrics: dict[str, float] = {}
    for k in k_values:
        top = ranked_names[:k]
        hits = sum(1 for name in top if relevant_map.get(name, 0) > 0)
        metrics[f"precision@{k}"] = round(hits / k, 4)
        metrics[f"recall@{k}"] = round(hits / total_rel, 4)
        metrics[f"hit_rate@{k}"] = 1.0 if hits > 0 else 0.0

    # MRR
    rr = 0.0
    for idx, name in enumerate(ranked_names, start=1):
        if relevant_map.get(name, 0) > 0:
            rr = 1.0 / idx
            break
    metrics["mrr"] = round(rr, 4)

    # NDCG@5 (only meaningful with positive relevance labels)
    k_ndcg = 5
    dcg = 0.0
    for idx, name in enumerate(ranked_names[:k_ndcg], start=1):
        rel = relevant_map.get(name, 0)
        if rel > 0:
            dcg += (2**rel - 1) / math.log2(idx + 1)
    ideal_rels = sorted((v for v in relevant_map.values() if v > 0), reverse=True)[:k_ndcg]
    idcg = sum((2**rel - 1) / math.log2(idx + 1) for idx, rel in enumerate(ideal_rels, start=1))
    metrics["ndcg@5"] = round(dcg / idcg, 4) if idcg > 0 else 0.0
    return metrics


class EvaluationStudio:
    """Runs reproducible benchmarks on real models & hardware and persists honest results."""

    def __init__(
        self,
        db: StudioDatabase,
        runtime: EmbeddingRuntime,
        pipeline: IndexingPipeline,
        search_engine: SearchEngine,
    ) -> None:
        self.db = db
        self.runtime = runtime
        self.pipeline = pipeline
        self.search_engine = search_engine

    def _ensure_eval_collection(
        self,
        name: str,
        modality: str,
        multimodal_model_id: str,
        text_model_id: str,
        settings: RuntimeSettings,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        ensure_sample_dataset(force_rebuild=False)
        root = get_sample_dataset_dir()
        source_path = str(root / ("images" if modality == "image" else "documents"))

        existing = [c for c in self.db.list_collections() if c["name"] == name]
        if existing:
            col = existing[0]
            if col["multimodal_model_id"] != multimodal_model_id or col["text_model_id"] != text_model_id:
                self.db.update_collection_models(
                    col["id"], multimodal_model_id=multimodal_model_id, text_model_id=text_model_id
                )
                job = self.pipeline.run_sync(col["id"], mode="reindex", settings=settings)
            elif col["total_vectors"] == 0 or col["reindex_required"]:
                job = self.pipeline.run_sync(col["id"], mode="reindex", settings=settings)
            else:
                jobs = self.db.list_jobs(col["id"], limit=1)
                job = jobs[0] if jobs else {}
            return self.db.get_collection(col["id"]), job  # type: ignore[return-value]

        col = self.db.create_collection(
            name=name,
            description="Controlled synthetic benchmark collection (auto-managed by Evaluation Studio)",
            modality=modality,
            multimodal_model_id=multimodal_model_id,
            text_model_id=text_model_id,
            vector_backend="auto",
        )
        self.db.add_source(col["id"], source_path, "folder")
        job = self.pipeline.run_sync(col["id"], mode="reindex", settings=settings)
        return self.db.get_collection(col["id"]), job  # type: ignore[return-value]

    def run_benchmark(
        self,
        category: str,
        multimodal_model_id: str = "openclip-vit-b-32",
        text_model_id: str = "all-minilm-l6-v2",
        settings: RuntimeSettings | None = None,
    ) -> dict[str, Any]:
        settings = settings or load_settings()
        gt = ensure_sample_dataset(force_rebuild=False)
        root = get_sample_dataset_dir()

        if category in {"text_to_image", "image_to_image", "duplicate_detection"}:
            col_name = f"__eval_img_{multimodal_model_id}"
            col, job = self._ensure_eval_collection(
                col_name, "image", multimodal_model_id, text_model_id, settings
            )
            model_used = multimodal_model_id
        else:
            col_name = f"__eval_doc_{text_model_id}"
            col, job = self._ensure_eval_collection(
                col_name, "document", multimodal_model_id, text_model_id, settings
            )
            model_used = text_model_id

        per_query: list[dict[str, Any]] = []
        latencies: list[float] = []

        if category == "text_to_image":
            for q in gt["text_to_image_queries"]:
                res = self.search_engine.text_to_image(
                    col["id"], q["query"], top_k=10, settings=settings, record_history=False
                )
                ranked = [r["file_name"] for r in res["results"]]
                m = compute_ir_metrics(ranked, q["relevant"], k_values=(1, 3, 5, 10))
                latencies.append(float(res["latency_ms"]))
                per_query.append(
                    {
                        "query_id": q["query_id"],
                        "query": q["query"],
                        "latency_ms": res["latency_ms"],
                        "top_results": [
                            {"file_name": r["file_name"], "score": r["similarity_score"]}
                            for r in res["results"][:5]
                        ],
                        "metrics": m,
                    }
                )
        elif category == "image_to_image":
            for q in gt["image_to_image_queries"]:
                ref_path = root / "images" / q["reference_image"]
                res = self.search_engine.image_to_image(
                    col["id"], ref_path, top_k=10, settings=settings, record_history=False
                )
                ranked = [r["file_name"] for r in res["results"] if r["file_name"] != q["reference_image"]]
                m = compute_ir_metrics(ranked, q["relevant"], k_values=(1, 3, 5, 10))
                latencies.append(float(res["latency_ms"]))
                per_query.append(
                    {
                        "query_id": q["query_id"],
                        "query": q["reference_image"],
                        "latency_ms": res["latency_ms"],
                        "top_results": [
                            {"file_name": r["file_name"], "score": r["similarity_score"]}
                            for r in res["results"][:5]
                        ],
                        "metrics": m,
                    }
                )
        elif category in {"document_semantic", "document_bm25", "document_hybrid"}:
            mode_map = {
                "document_semantic": "semantic",
                "document_bm25": "bm25",
                "document_hybrid": "hybrid",
            }
            mode = mode_map[category]
            for q in gt["document_queries"]:
                res = self.search_engine.search_documents(
                    col["id"], q["query"], mode=mode, top_k=10, settings=settings, record_history=False  # type: ignore[arg-type]
                )
                # Deduplicate document names in ranking order for doc-level IR metrics
                ranked: list[str] = []
                for r in res["results"]:
                    if r["file_name"] not in ranked:
                        ranked.append(r["file_name"])
                m = compute_ir_metrics(ranked, q["relevant"], k_values=(1, 3, 5, 10))
                latencies.append(float(res["latency_ms"]))
                per_query.append(
                    {
                        "query_id": q["query_id"],
                        "query": q["query"],
                        "latency_ms": res["latency_ms"],
                        "top_results": [
                            {"file_name": r["file_name"], "score": r["score"]}
                            for r in res["results"][:3]
                        ],
                        "metrics": m,
                    }
                )
        elif category == "duplicate_detection":
            dup = detect_duplicates(self.db, col["id"], phash_max_distance=8, embedding_threshold=0.92)
            latencies.append(float(dup["latency_ms"]))
            expected_exact = {tuple(sorted(p)) for p in gt["exact_duplicate_pairs"]}
            found_exact = set()
            for grp in dup["exact_groups"]:
                names = sorted(it["file_name"] for it in grp["items"])
                if len(names) >= 2:
                    found_exact.add((names[0], names[1]))

            expected_near = {tuple(sorted(p)) for p in gt["near_duplicate_pairs"]}
            found_near = set()
            for grp in dup["perceptual_groups"]:
                names = [it["file_name"] for it in grp["items"]]
                for i in range(len(names)):
                    for j in range(i + 1, len(names)):
                        found_near.add(tuple(sorted((names[i], names[j]))))

            exact_tp = len(expected_exact & found_exact)
            near_tp = len(expected_near & found_near)
            agg_metrics = {
                "exact_precision": round(exact_tp / len(found_exact), 4) if found_exact else 0.0,
                "exact_recall": round(exact_tp / len(expected_exact), 4) if expected_exact else 0.0,
                "near_recall": round(near_tp / len(expected_near), 4) if expected_near else 0.0,
                "exact_groups_found": len(dup["exact_groups"]),
                "perceptual_groups_found": len(dup["perceptual_groups"]),
                "semantic_groups_found": len(dup["semantic_groups"]),
                "search_latency_ms": dup["latency_ms"],
                "indexing_throughput_fps": job.get("files_per_sec", 0.0),
                "peak_vram_mb": job.get("peak_vram_mb", 0.0),
                "peak_ram_mb": job.get("peak_ram_mb", 0.0),
            }
            return self.db.save_evaluation_run(
                name=f"{category} ({model_used})",
                category=category,
                model_id=model_used,
                config={
                    "dataset": gt["dataset_name"],
                    "disclaimer": gt["dataset_disclaimer"],
                    "device": job.get("device_used", "cpu"),
                },
                metrics=agg_metrics,
                per_query=[{"query_id": "dup-exact", "metrics": agg_metrics}],
            )
        else:
            raise ValueError(f"Unsupported benchmark category: {category}")

        # Aggregate per-query metrics
        metric_keys = list(per_query[0]["metrics"].keys()) if per_query else []
        agg: dict[str, Any] = {}
        for mk in metric_keys:
            vals = [pq["metrics"][mk] for pq in per_query if mk in pq["metrics"]]
            agg[mk] = round(sum(vals) / len(vals), 4) if vals else 0.0

        agg["query_count"] = len(per_query)
        agg["mean_latency_ms"] = round(float(np.mean(latencies)), 2) if latencies else 0.0
        agg["p95_latency_ms"] = round(float(np.percentile(latencies, 95)), 2) if latencies else 0.0
        agg["indexing_throughput_fps"] = job.get("files_per_sec", 0.0)
        agg["peak_vram_mb"] = max(float(job.get("peak_vram_mb", 0.0)), self.runtime.last_peak_vram_mb)
        agg["peak_ram_mb"] = float(job.get("peak_ram_mb", 0.0))

        return self.db.save_evaluation_run(
            name=f"{category} ({model_used})",
            category=category,
            model_id=model_used,
            config={
                "dataset": gt["dataset_name"],
                "disclaimer": gt["dataset_disclaimer"],
                "device": job.get("device_used", self.runtime.last_device_used),
                "multimodal_model_id": multimodal_model_id,
                "text_model_id": text_model_id,
            },
            metrics=agg,
            per_query=per_query,
        )

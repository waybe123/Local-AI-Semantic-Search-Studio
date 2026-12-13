"""Curated catalog of open-weight multimodal and text embedding models."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    display_name: str
    family: Literal["openclip", "siglip", "sentence_transformers", "custom_local"]
    repo_or_arch: str
    pretrained: str | None
    modalities: list[Literal["image", "text"]]
    dimension: int
    normalize_embeddings: bool
    languages: list[str]
    license: str
    approx_size_mb: int
    min_vram_mb: int
    query_prefix: str = ""
    passage_prefix: str = ""
    description: str = ""
    recommended_for_6gb: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


CURATED_MODELS: dict[str, ModelSpec] = {
    "openclip-vit-b-32": ModelSpec(
        model_id="openclip-vit-b-32",
        display_name="OpenCLIP ViT-B/32 (LAION-2B)",
        family="openclip",
        repo_or_arch="ViT-B-32",
        pretrained="laion2b_s34b_b79k",
        modalities=["image", "text"],
        dimension=512,
        normalize_embeddings=True,
        languages=["en"],
        license="MIT",
        approx_size_mb=605,
        min_vram_mb=1200,
        description="Fast, lightweight multimodal vision-language model ideal for 6 GB VRAM laptops and CPU fallback.",
        recommended_for_6gb=True,
    ),
    "openclip-vit-b-16": ModelSpec(
        model_id="openclip-vit-b-16",
        display_name="OpenCLIP ViT-B/16 (DataComp-XL)",
        family="openclip",
        repo_or_arch="ViT-B-16",
        pretrained="datacomp_xl_s13b_b90k",
        modalities=["image", "text"],
        dimension=512,
        normalize_embeddings=True,
        languages=["en"],
        license="MIT",
        approx_size_mb=600,
        min_vram_mb=1500,
        description="Higher-resolution patch grid for fine visual details while keeping 512-d compact embeddings.",
        recommended_for_6gb=True,
    ),
    "siglip-vit-b-16": ModelSpec(
        model_id="siglip-vit-b-16",
        display_name="SigLIP Base Patch16-224 (WebLI)",
        family="siglip",
        repo_or_arch="ViT-B-16-SigLIP",
        pretrained="webli",
        modalities=["image", "text"],
        dimension=768,
        normalize_embeddings=True,
        languages=["en"],
        license="Apache-2.0",
        approx_size_mb=815,
        min_vram_mb=1800,
        description="Sigmoid-loss multimodal encoder with strong zero-shot text-to-image alignment and 768-d vectors.",
        recommended_for_6gb=True,
    ),
    "all-minilm-l6-v2": ModelSpec(
        model_id="all-minilm-l6-v2",
        display_name="All-MiniLM-L6-v2",
        family="sentence_transformers",
        repo_or_arch="sentence-transformers/all-MiniLM-L6-v2",
        pretrained=None,
        modalities=["text"],
        dimension=384,
        normalize_embeddings=True,
        languages=["en"],
        license="Apache-2.0",
        approx_size_mb=91,
        min_vram_mb=400,
        description="Ultra-fast 384-d English sentence embedding model for document chunks and hybrid search.",
        recommended_for_6gb=True,
    ),
    "bge-small-en-v1.5": ModelSpec(
        model_id="bge-small-en-v1.5",
        display_name="BAAI BGE Small EN v1.5",
        family="sentence_transformers",
        repo_or_arch="BAAI/bge-small-en-v1.5",
        pretrained=None,
        modalities=["text"],
        dimension=384,
        normalize_embeddings=True,
        languages=["en"],
        license="MIT",
        approx_size_mb=133,
        min_vram_mb=500,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        description="High-accuracy compact 384-d English retrieval model with strong MTEB retrieval scores.",
        recommended_for_6gb=True,
    ),
    "e5-small-v2": ModelSpec(
        model_id="e5-small-v2",
        display_name="Microsoft E5 Small v2",
        family="sentence_transformers",
        repo_or_arch="intfloat/e5-small-v2",
        pretrained=None,
        modalities=["text"],
        dimension=384,
        normalize_embeddings=True,
        languages=["en"],
        license="MIT",
        approx_size_mb=133,
        min_vram_mb=500,
        query_prefix="query: ",
        passage_prefix="passage: ",
        description="Symmetric-prefix 384-d English semantic retrieval encoder.",
        recommended_for_6gb=True,
    ),
    "multilingual-e5-small": ModelSpec(
        model_id="multilingual-e5-small",
        display_name="Multilingual E5 Small",
        family="sentence_transformers",
        repo_or_arch="intfloat/multilingual-e5-small",
        pretrained=None,
        modalities=["text"],
        dimension=384,
        normalize_embeddings=True,
        languages=["en", "tr", "de", "fr", "es", "multilingual"],
        license="MIT",
        approx_size_mb=471,
        min_vram_mb=800,
        query_prefix="query: ",
        passage_prefix="passage: ",
        description="Multilingual 384-d text retrieval model supporting Turkish, English, and 90+ other languages.",
        recommended_for_6gb=True,
    ),
}


def get_model_spec(model_id: str, custom_models: dict[str, ModelSpec] | None = None) -> ModelSpec | None:
    if model_id in CURATED_MODELS:
        return CURATED_MODELS[model_id]
    if custom_models and model_id in custom_models:
        return custom_models[model_id]
    return None

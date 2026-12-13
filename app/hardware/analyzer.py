"""Hardware analyzer for CPU, NVIDIA GPU/VRAM, RAM, disk space, and adaptive profiles."""

from __future__ import annotations

import os
import platform
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import psutil

from app.config import RuntimeSettings, get_data_dir

try:
    import pynvml  # provided by nvidia-ml-py
    _HAS_NVML = True
except Exception:
    _HAS_NVML = False


@dataclass
class HardwareSnapshot:
    cpu_name: str
    cpu_physical_cores: int
    cpu_logical_threads: int
    ram_total_gb: float
    ram_available_gb: float
    ram_used_percent: float
    cuda_available: bool
    gpu_name: str | None
    gpu_count: int
    vram_total_mb: float
    vram_available_mb: float
    vram_used_mb: float
    gpu_utilization_percent: float | None
    driver_version: str | None
    disk_total_gb: float
    disk_free_gb: float
    recommended_device: Literal["cuda", "cpu"]
    recommended_profile: Literal["low_memory", "balanced", "high_throughput"]
    recommended_batch_size: int
    recommended_precision: Literal["fp16", "fp32"]
    recommended_multimodal_model: str
    recommended_text_model: str
    os_info: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _get_cpu_name() -> str:
    if platform.system() == "Windows":
        try:
            import winreg
            key = winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            )
            name, _ = winreg.QueryValueEx(key, "ProcessorNameString")
            winreg.CloseKey(key)
            if name:
                return str(name).strip()
        except Exception:
            pass
    return platform.processor() or "Unknown CPU"


def _query_nvml() -> dict[str, Any]:
    if not _HAS_NVML:
        return {}
    try:
        pynvml.nvmlInit()
        count = pynvml.nvmlDeviceGetCount()
        if count == 0:
            return {}
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        raw_name = pynvml.nvmlDeviceGetName(handle)
        gpu_name = raw_name.decode("utf-8", errors="ignore") if isinstance(raw_name, bytes) else str(raw_name)
        mem = pynvml.nvmlDeviceGetMemoryInfo(handle)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        drv = pynvml.nvmlSystemGetDriverVersion()
        driver_version = drv.decode("utf-8", errors="ignore") if isinstance(drv, bytes) else str(drv)
        return {
            "gpu_count": int(count),
            "gpu_name": gpu_name,
            "vram_total_mb": round(mem.total / (1024 * 1024), 1),
            "vram_available_mb": round(mem.free / (1024 * 1024), 1),
            "vram_used_mb": round(mem.used / (1024 * 1024), 1),
            "gpu_utilization_percent": float(util.gpu),
            "driver_version": driver_version,
        }
    except Exception:
        return {}
    finally:
        try:
            pynvml.nvmlShutdown()
        except Exception:
            pass


def detect_hardware(target_path: Path | None = None) -> HardwareSnapshot:
    """Collect real hardware telemetry and compute adaptive recommendations."""
    mem = psutil.virtual_memory()
    cpu_phys = psutil.cpu_count(logical=False) or 2
    cpu_log = psutil.cpu_count(logical=True) or os.cpu_count() or 4
    disk_path = target_path or get_data_dir()
    disk = shutil.disk_usage(disk_path)

    cuda_available = False
    torch_gpu_name = None
    torch_vram_total_mb = 0.0
    torch_vram_free_mb = 0.0
    gpu_count = 0

    try:
        import torch
        cuda_available = bool(torch.cuda.is_available())
        if cuda_available:
            gpu_count = torch.cuda.device_count()
            torch_gpu_name = torch.cuda.get_device_name(0)
            free_b, total_b = torch.cuda.mem_get_info(0)
            torch_vram_total_mb = round(total_b / (1024 * 1024), 1)
            torch_vram_free_mb = round(free_b / (1024 * 1024), 1)
    except Exception:
        cuda_available = False

    nvml = _query_nvml()
    gpu_name = nvml.get("gpu_name") or torch_gpu_name
    vram_total_mb = float(nvml.get("vram_total_mb") or torch_vram_total_mb or 0.0)
    vram_available_mb = float(nvml.get("vram_available_mb") or torch_vram_free_mb or 0.0)
    vram_used_mb = float(nvml.get("vram_used_mb") or max(0.0, vram_total_mb - vram_available_mb))
    gpu_util = nvml.get("gpu_utilization_percent")
    driver_version = nvml.get("driver_version")
    gpu_count = int(nvml.get("gpu_count") or gpu_count)

    # Adaptive recommendations tailored for 6 GB laptop GPUs and CPU fallback
    if cuda_available and vram_total_mb >= 7500:
        rec_device: Literal["cuda", "cpu"] = "cuda"
        rec_profile: Literal["low_memory", "balanced", "high_throughput"] = "high_throughput"
        rec_batch = 32
        rec_prec: Literal["fp16", "fp32"] = "fp16"
        rec_mm = "siglip-vit-b-16"
        rec_txt = "bge-small-en-v1.5"
    elif cuda_available and vram_total_mb >= 3500:
        rec_device = "cuda"
        rec_profile = "balanced"
        rec_batch = 16
        rec_prec = "fp16"
        rec_mm = "openclip-vit-b-32"
        rec_txt = "all-minilm-l6-v2"
    elif cuda_available:
        rec_device = "cuda"
        rec_profile = "low_memory"
        rec_batch = 8
        rec_prec = "fp16"
        rec_mm = "openclip-vit-b-32"
        rec_txt = "all-minilm-l6-v2"
    else:
        rec_device = "cpu"
        rec_profile = "low_memory" if mem.total < 12 * (1024**3) else "balanced"
        rec_batch = 4 if rec_profile == "low_memory" else 8
        rec_prec = "fp32"
        rec_mm = "openclip-vit-b-32"
        rec_txt = "all-minilm-l6-v2"

    return HardwareSnapshot(
        cpu_name=_get_cpu_name(),
        cpu_physical_cores=cpu_phys,
        cpu_logical_threads=cpu_log,
        ram_total_gb=round(mem.total / (1024**3), 2),
        ram_available_gb=round(mem.available / (1024**3), 2),
        ram_used_percent=round(float(mem.percent), 1),
        cuda_available=cuda_available,
        gpu_name=gpu_name,
        gpu_count=gpu_count,
        vram_total_mb=vram_total_mb,
        vram_available_mb=vram_available_mb,
        vram_used_mb=vram_used_mb,
        gpu_utilization_percent=gpu_util,
        driver_version=driver_version,
        disk_total_gb=round(disk.total / (1024**3), 2),
        disk_free_gb=round(disk.free / (1024**3), 2),
        recommended_device=rec_device,
        recommended_profile=rec_profile,
        recommended_batch_size=rec_batch,
        recommended_precision=rec_prec,
        recommended_multimodal_model=rec_mm,
        recommended_text_model=rec_txt,
        os_info=f"{platform.system()} {platform.release()} ({platform.machine()})",
    )


def apply_inference_profile(
    settings: RuntimeSettings,
    profile: Literal["low_memory", "balanced", "high_throughput"],
    hw: HardwareSnapshot | None = None,
) -> RuntimeSettings:
    """Return updated RuntimeSettings tuned for the chosen hardware profile."""
    hw = hw or detect_hardware()
    updated = settings.model_copy(deep=True)
    updated.inference_profile = profile

    if profile == "low_memory":
        updated.batch_size = 4
        updated.image_resolution = 224
        updated.precision = "fp16" if hw.cuda_available else "fp32"
        updated.cpu_threads = max(2, min(4, hw.cpu_physical_cores))
        updated.max_text_length = 128
        updated.chunk_size = 380
        updated.chunk_overlap = 50
    elif profile == "balanced":
        updated.batch_size = 16 if hw.cuda_available else 8
        updated.image_resolution = 224
        updated.precision = "fp16" if hw.cuda_available else "fp32"
        updated.cpu_threads = max(2, min(8, hw.cpu_physical_cores))
        updated.max_text_length = 256
        updated.chunk_size = 500
        updated.chunk_overlap = 80
    elif profile == "high_throughput":
        updated.batch_size = 32 if (hw.cuda_available and hw.vram_total_mb >= 5500) else 12
        updated.image_resolution = 224
        updated.precision = "fp16" if hw.cuda_available else "fp32"
        updated.cpu_threads = max(4, hw.cpu_logical_threads // 2)
        updated.max_text_length = 384
        updated.chunk_size = 640
        updated.chunk_overlap = 100

    return updated


def resolve_execution_device(preference: Literal["auto", "cuda", "cpu"]) -> str:
    """Resolve effective PyTorch device with automatic CPU fallback."""
    if preference == "cpu":
        return "cpu"
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

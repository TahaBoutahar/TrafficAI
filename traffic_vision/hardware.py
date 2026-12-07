from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class RuntimeProfile:
    device: str
    profile: str
    model: str
    image_size: int
    half_precision: bool
    frame_stride: int
    description: str


def _available_device() -> tuple[str, str]:
    try:
        import torch

        if torch.cuda.is_available():
            name = torch.cuda.get_device_name(0)
            memory_gb = torch.cuda.get_device_properties(0).total_memory / 1024**3
            return "0", f"CUDA: {name} ({memory_gb:.1f} GB)"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps", "Apple Metal (MPS)"
    except (ImportError, RuntimeError):
        pass
    return "cpu", "CPU"


def _local_or_name(name: str, roots: list[Path]) -> str:
    for root in roots:
        candidate = root / name
        if candidate.exists():
            return str(candidate.resolve())
    return name


def select_runtime(config, project_root: Path | None = None) -> RuntimeProfile:
    detected_device, description = _available_device()
    device = detected_device if config.device == "auto" else str(config.device)
    profile = ("low" if device == "cpu" else "balanced") if config.profile == "auto" else config.profile
    defaults = {
        "low": ("yolov8n.pt", 480, 2),
        "balanced": ("yolov8n.pt", 640, 1),
        "quality": ("yolov8s.pt", 960, 1),
    }
    if profile not in defaults:
        raise ValueError(f"Unknown hardware profile: {profile}")
    default_model, default_size, default_stride = defaults[profile]
    model = default_model if config.model == "auto" else config.model
    roots = [Path.cwd(), Path.cwd() / "vision"]
    if project_root:
        roots.extend([project_root, project_root / "vision"])
    model = _local_or_name(model, roots)
    image_size = default_size if config.image_size == "auto" else int(config.image_size)
    frame_stride = default_stride if config.frame_stride == "auto" else int(config.frame_stride)
    half = device not in {"cpu", "mps"} if config.half_precision == "auto" else bool(config.half_precision)
    return RuntimeProfile(device, profile, model, image_size, half, frame_stride, description)

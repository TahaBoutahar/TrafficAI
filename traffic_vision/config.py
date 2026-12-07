from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Any

import yaml


@dataclass
class HardwareConfig:
    device: str = "auto"
    profile: str = "auto"
    model: str = "auto"
    image_size: int | str = "auto"
    half_precision: bool | str = "auto"
    frame_stride: int | str = "auto"


@dataclass
class DetectionConfig:
    confidence: float = 0.25
    iou: float = 0.7
    tracker: str = "bytetrack.yaml"
    vehicle_classes: list[int] = field(default_factory=lambda: [2, 3, 5, 7])


@dataclass
class CalibrationConfig:
    image_points: list[list[float]] = field(default_factory=list)
    world_points: list[list[float]] = field(default_factory=list)
    pixels_per_meter: float = 100.0


@dataclass
class StateConfig:
    warmup_seconds: float = 1.5
    speed_window_seconds: float = 1.0
    stationary_seconds: float = 3.0
    moving_threshold_kmh: float = 5.0
    parked_threshold_kmh: float = 1.5
    lost_track_seconds: float = 2.0
    trail_length: int = 60


@dataclass
class AnalyticsConfig:
    roi: list[list[int]] = field(default_factory=list)
    counting_lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class TicketConfig:
    enabled: bool = True
    speed_limit_kmh: float | None = None
    speed_tolerance_kmh: float = 5.0
    speed_min_duration_seconds: float = 0.5
    allow_uncalibrated_speed_review: bool = True
    parking_grace_seconds: float = 20.0
    review_all_parked: bool = False
    no_parking_zones: list[dict[str, Any]] = field(default_factory=list)
    violation_lines: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class OutputConfig:
    directory: str = "outputs"
    save_video: bool = True
    save_frame_detections: bool = True
    draw_labels: bool = True


@dataclass
class AppConfig:
    hardware: HardwareConfig = field(default_factory=HardwareConfig)
    detection: DetectionConfig = field(default_factory=DetectionConfig)
    calibration: CalibrationConfig = field(default_factory=CalibrationConfig)
    state: StateConfig = field(default_factory=StateConfig)
    analytics: AnalyticsConfig = field(default_factory=AnalyticsConfig)
    tickets: TicketConfig = field(default_factory=TicketConfig)
    output: OutputConfig = field(default_factory=OutputConfig)

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _section(config_type, values: dict[str, Any] | None):
    """Build a config section while tolerating options from a newer config file."""
    allowed = {item.name for item in fields(config_type)}
    return config_type(**{key: value for key, value in (values or {}).items() if key in allowed})


def load_config(path: str | Path | None = None) -> AppConfig:
    raw: dict[str, Any] = {}
    if path:
        with Path(path).open() as stream:
            raw = yaml.safe_load(stream) or {}
    return AppConfig(
        hardware=_section(HardwareConfig, raw.get("hardware")),
        detection=_section(DetectionConfig, raw.get("detection")),
        calibration=_section(CalibrationConfig, raw.get("calibration")),
        state=_section(StateConfig, raw.get("state")),
        analytics=_section(AnalyticsConfig, raw.get("analytics")),
        tickets=_section(TicketConfig, raw.get("tickets")),
        output=_section(OutputConfig, raw.get("output")),
    )

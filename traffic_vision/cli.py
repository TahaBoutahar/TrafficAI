from __future__ import annotations

import argparse
import json
from pathlib import Path

from .config import load_config
from .hardware import select_runtime
from .pipeline import TrafficPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Hardware-adaptive traffic video analytics")
    parser.add_argument("video", nargs="?", help="Path to a video")
    parser.add_argument("--config", default="config/default.yaml", help="YAML configuration file")
    parser.add_argument("--device", help="Override device: auto, cpu, mps, 0, 1...")
    parser.add_argument("--profile", choices=["auto", "low", "balanced", "quality"])
    parser.add_argument("--model", help="Override the YOLO model path/name")
    parser.add_argument("--output", help="Override output directory")
    parser.add_argument("--duration", type=float, help="Stop a live source after this many seconds")
    parser.add_argument("--inspect-hardware", action="store_true", help="Print selected runtime and exit")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    config_path = Path(args.config)
    config = load_config(config_path if config_path.exists() else None)
    if args.device:
        config.hardware.device = args.device
    if args.profile:
        config.hardware.profile = args.profile
    if args.model:
        config.hardware.model = args.model
        model_name = Path(args.model).name.lower()
        if model_name.startswith("yolov8") and model_name.endswith(".pt"):
            config.detection.vehicle_classes = [2, 3, 5, 7]
    if args.output:
        config.output.directory = args.output
    root = Path(__file__).resolve().parents[1]
    if args.inspect_hardware:
        print(json.dumps(select_runtime(config.hardware, root).__dict__, indent=2))
        return
    if not args.video:
        raise SystemExit("A video path is required (or use --inspect-hardware).")
    pipeline = TrafficPipeline(config, root)
    runtime = pipeline.runtime
    print(f"Runtime: {runtime.description} | {runtime.profile} | {runtime.image_size}px | stride {runtime.frame_stride}")
    report = pipeline.run(args.video, max_seconds=args.duration)
    print(json.dumps(report, indent=2))

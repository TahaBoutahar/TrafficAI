"""Train and evaluate the traffic detector with hardware-safe defaults."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from ultralytics import YOLO


def device() -> str:
    if torch.cuda.is_available():
        return "0"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="datasets/traffic_merged/data.yaml")
    parser.add_argument("--model", default="vision/yolov8n.pt")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fraction", type=float, default=1.0)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    selected_device = device()
    model_path = Path(args.model)
    if not model_path.is_absolute():
        model_path = project_root / model_path
    data_path = Path(args.data)
    if not data_path.is_absolute():
        data_path = project_root / data_path

    model = YOLO(str(model_path))
    if args.resume:
        results = model.train(resume=True, device=selected_device)
    else:
        results = model.train(
            data=str(data_path), epochs=args.epochs, imgsz=args.imgsz, batch=args.batch,
            workers=args.workers, device=selected_device, fraction=args.fraction,
            project=str(project_root / "runs" / "traffic"),
            name="yolov8n_traffic", exist_ok=True,
            patience=8, cache=False, plots=True, seed=42, deterministic=True,
        )
    best = Path(results.save_dir) / "weights" / "best.pt"
    destination = project_root / "models" / "traffic_yolov8n.pt"
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(best, destination)
    metrics = model.val(data=str(data_path), split="test", device=selected_device, imgsz=args.imgsz)
    summary = {
        "device": selected_device, "best_weights": str(destination.resolve()),
        "map50": float(metrics.box.map50), "map50_95": float(metrics.box.map),
        "precision": float(metrics.box.mp), "recall": float(metrics.box.mr),
    }
    (project_root / "models" / "traffic_yolov8n_metrics.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

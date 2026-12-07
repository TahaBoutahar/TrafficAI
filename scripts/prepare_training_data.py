"""Audit and merge the two Roboflow YOLO datasets without duplicating images."""

from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml


TARGET_NAMES = ["car", "bus", "truck", "van"]
SOURCES = {
    "ua": {
        "path": Path("datasets/raw/ua_detrac"),
        "map": {0: 1, 1: 0, 2: 2, 3: 3},  # source: bus, car, truck, van
    },
}


def image_files(directory: Path) -> list[Path]:
    extensions = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    return sorted(path for path in directory.iterdir() if path.suffix.lower() in extensions)


def prepare(output: Path) -> dict:
    if output.exists():
        shutil.rmtree(output)
    stats: dict = {"classes": TARGET_NAMES, "splits": {}, "sources": {}}
    for split in ("train", "valid", "test"):
        (output / split / "images").mkdir(parents=True, exist_ok=True)
        (output / split / "labels").mkdir(parents=True, exist_ok=True)
        split_counts = Counter()
        image_count = 0
        for source_name, source in SOURCES.items():
            source_root = source["path"]
            images = image_files(source_root / split / "images")
            missing_labels = 0
            invalid_rows = 0
            for image in images:
                label = source_root / split / "labels" / f"{image.stem}.txt"
                prefix = f"{source_name}__"
                destination_image = output / split / "images" / f"{prefix}{image.name}"
                try:
                    os.link(image, destination_image)
                except OSError:
                    shutil.copy2(image, destination_image)
                rewritten = []
                if label.exists():
                    for line in label.read_text(encoding="utf-8").splitlines():
                        fields = line.split()
                        old_class = int(fields[0])
                        if old_class not in source["map"]:
                            invalid_rows += 1
                            continue
                        if len(fields) == 5:
                            coordinates = [float(value) for value in fields[1:]]
                        elif len(fields) >= 7 and (len(fields) - 1) % 2 == 0:
                            # Roboflow may export polygon annotations in YOLO
                            # segmentation form even for a detection project.
                            polygon = [float(value) for value in fields[1:]]
                            xs, ys = polygon[0::2], polygon[1::2]
                            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
                            coordinates = [(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1]
                        else:
                            invalid_rows += 1
                            continue
                        if any(value < 0 or value > 1 for value in coordinates) or coordinates[2] <= 0 or coordinates[3] <= 0:
                            invalid_rows += 1
                            continue
                        new_class = source["map"][old_class]
                        rewritten.append(" ".join([str(new_class), *(f"{value:.8f}" for value in coordinates)]))
                        split_counts[TARGET_NAMES[new_class]] += 1
                else:
                    missing_labels += 1
                destination_label = output / split / "labels" / f"{prefix}{image.stem}.txt"
                destination_label.write_text("\n".join(rewritten) + ("\n" if rewritten else ""), encoding="utf-8")
            stats["sources"].setdefault(source_name, {})[split] = {
                "images": len(images), "missing_labels": missing_labels, "invalid_rows": invalid_rows,
            }
            image_count += len(images)
        stats["splits"][split] = {"images": image_count, "annotations": dict(split_counts)}

    data = {
        "path": str(output.resolve()),
        "train": "train/images", "val": "valid/images", "test": "test/images",
        "names": {index: name for index, name in enumerate(TARGET_NAMES)},
    }
    (output / "data.yaml").write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    (output / "audit.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    make_preview(output)
    return stats


def make_preview(output: Path, count: int = 12) -> None:
    images = image_files(output / "valid" / "images")[:count]
    tiles = []
    for path in images:
        frame = cv2.imread(str(path))
        if frame is None:
            continue
        height, width = frame.shape[:2]
        label = output / "valid" / "labels" / f"{path.stem}.txt"
        for row in label.read_text(encoding="utf-8").splitlines():
            class_id, cx, cy, box_w, box_h = map(float, row.split())
            x1, y1 = int((cx - box_w / 2) * width), int((cy - box_h / 2) * height)
            x2, y2 = int((cx + box_w / 2) * width), int((cy + box_h / 2) * height)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, TARGET_NAMES[int(class_id)], (x1, max(16, y1 - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 255, 0), 1)
        tiles.append(cv2.resize(frame, (320, 180)))
    if not tiles:
        return
    rows = []
    for start in range(0, len(tiles), 3):
        row = tiles[start:start + 3]
        while len(row) < 3:
            row.append(row[-1].copy())
        rows.append(cv2.hconcat(row))
    cv2.imwrite(str(output / "annotation_preview.jpg"), cv2.vconcat(rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("datasets/traffic_merged"))
    args = parser.parse_args()
    print(json.dumps(prepare(args.output), indent=2))

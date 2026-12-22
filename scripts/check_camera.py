"""Compare normal and interrupted video using the actual camera pipeline."""

from pathlib import Path
from tempfile import TemporaryDirectory
import json

import cv2
import numpy as np

from traffic_vision.config import load_config
from traffic_vision.pipeline import TrafficPipeline


def check():
    config = load_config("config/default.yaml")
    config.output.save_video = False
    config.hardware.frame_stride = 1
    source = Path("datasets/test_videos/zenodo_traffic_video3.mp4")
    report = {}
    with TemporaryDirectory() as folder:
        config.output.directory = folder
        cap = cv2.VideoCapture(str(source))
        try:
            frames = []
            for i in range(90):
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("Missing test clip")
                frames.append(frame)
        finally:
            cap.release()
        for name in ("normal", "dropout"):
            path = Path(folder) / (name + ".avi")
            writer = cv2.VideoWriter(
                str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (1280, 720)
            )
            try:
                for i, frame in enumerate(frames):
                    writer.write(
                        np.zeros_like(frame)
                        if name == "dropout" and 30 <= i < 60
                        else frame
                    )
            finally:
                writer.release()
            result = TrafficPipeline(config, Path.cwd()).run(path)
            report[name] = {
                k: result[k]
                for k in (
                    "processed_frames",
                    "vehicles",
                    "ticket_candidates",
                    "metric_calibration",
                )
            }
    print(report)
    Path("traffic_vision/web/camera_check.json").write_text(
        json.dumps(report, indent=2)
    )


if __name__ == "__main__":
    check()

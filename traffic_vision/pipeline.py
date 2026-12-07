from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

from .analytics import color_for, inside_roi, update_line_crossings
from .calibration import RoadCalibration
from .hardware import select_runtime
from .sources import resolve_video_source
from .tickets import TicketDetector
from .tracks import VehicleTrack


class TrafficPipeline:
    def __init__(self, config, project_root: Path | None = None):
        self.config = config
        self.runtime = select_runtime(config.hardware, project_root)
        cal = config.calibration
        self.calibration = RoadCalibration(cal.image_points, cal.world_points, cal.pixels_per_meter)

    def run(self, source: str | Path | int, progress=None, frame_callback=None,
            max_seconds: float | None = None) -> dict:
        video_source = resolve_video_source(source)
        cap = cv2.VideoCapture(video_source.capture_value)
        if not cap.isOpened():
            raise ValueError(f"Could not open video source: {video_source.public_name}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not fps or not math.isfinite(fps) or fps <= 0:
            fps = 25.0
        ok, first_frame = cap.read()
        if not ok:
            cap.release()
            raise ValueError(f"Video source opened but returned no frames: {video_source.public_name}")
        height, width = first_frame.shape[:2]
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        out_dir = Path(self.config.output.directory).resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = video_source.stem
        video_path = out_dir / f"{stem}_annotated.mp4"
        encoded_video_path = out_dir / f"{stem}_annotated.mp4v.mp4"
        writer = None
        if self.config.output.save_video:
            writer = cv2.VideoWriter(
                str(encoded_video_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height)
            )
            if not writer.isOpened():
                cap.release()
                raise RuntimeError("Could not create the annotated video output")

        model = YOLO(self.runtime.model)
        tracks: dict[int, VehicleTrack] = {}
        frame_rows, crossing_rows, ticket_rows = [], [], []
        ticket_detector = TicketDetector(self.config.tickets, self.calibration.is_metric)
        ticket_dir = out_dir / f"{stem}_ticket_evidence"
        path_image = np.zeros((height, width, 3), dtype=np.uint8)
        frame_no, processed = 0, 0
        started = time.perf_counter()
        pending_frame = first_frame
        try:
            while True:
                if max_seconds is not None and frame_no / fps >= max_seconds:
                    break
                if pending_frame is not None:
                    frame, pending_frame = pending_frame, None
                    ok = True
                else:
                    ok, frame = cap.read()
                if not ok:
                    break
                frame_no += 1
                canvas = frame.copy()
                self._draw_regions(canvas)
                if self.runtime.frame_stride > 1 and (frame_no - 1) % self.runtime.frame_stride:
                    if writer:
                        writer.write(canvas)
                    continue
                processed += 1
                inference = {
                    "persist": True, "tracker": self.config.detection.tracker,
                    "conf": self.config.detection.confidence, "iou": self.config.detection.iou,
                    "imgsz": self.runtime.image_size, "classes": self.config.detection.vehicle_classes,
                    "device": self.runtime.device, "verbose": False,
                }
                # Avoid requesting a precision mode on runtimes that do not
                # support it; accelerated CUDA profiles can still opt in.
                if self.runtime.half_precision:
                    inference["half"] = True
                result = model.track(frame, **inference)[0]
                time_s = frame_no / fps
                if result.boxes.id is not None:
                    values = zip(result.boxes.id.int().tolist(), result.boxes.cls.int().tolist(),
                                 result.boxes.conf.tolist(), result.boxes.xyxy.tolist())
                    for track_id, class_id, confidence, box in values:
                        x1, y1, x2, y2 = box
                        # Bottom centre follows the road plane better than box centre.
                        center = ((x1 + x2) / 2, y2)
                        if not inside_roi(center, self.config.analytics.roi):
                            continue
                        class_name = model.names[class_id]
                        track = tracks.get(track_id)
                        if track is None:
                            track = VehicleTrack(track_id, class_name, frame_no, time_s, frame_no, time_s)
                            tracks[track_id] = track
                        speed = track.update(frame_no, time_s, center, self.calibration, self.config.state)
                        events = update_line_crossings(track, center, self.config.analytics.counting_lines, time_s)
                        for event in events:
                            crossing_rows.append({"track_id": track_id, "class": class_name, **event})
                        tickets = ticket_detector.evaluate(
                            track, events, time_s, frame_no, confidence, box
                        )
                        for ticket in tickets:
                            ticket_dir.mkdir(parents=True, exist_ok=True)
                            evidence = ticket_dir / f"{ticket['ticket_id']}.jpg"
                            evidence_frame = frame.copy()
                            cv2.rectangle(evidence_frame, (int(x1), int(y1)),
                                          (int(x2), int(y2)), (0, 0, 255), 3)
                            cv2.putText(evidence_frame, ticket["type"].replace("_", " ").upper(),
                                        (int(x1), max(28, int(y1) - 10)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                            cv2.imwrite(str(evidence), evidence_frame)
                            ticket["evidence"] = str(evidence)
                            ticket_rows.append(ticket)
                        frame_rows.append({
                            "frame": frame_no, "time_s": round(time_s, 3), "track_id": track_id,
                            "class": class_name, "confidence": round(confidence, 3),
                            "x1": int(x1), "y1": int(y1), "x2": int(x2), "y2": int(y2),
                            "speed_kmh": round(speed, 2), "state": track.state,
                        })
                        color = color_for(track_id)
                        pts = np.asarray(track.trail, dtype=np.int32)
                        if len(pts) > 1:
                            cv2.polylines(canvas, [pts], False, color, 2)
                            cv2.line(path_image, tuple(pts[-2]), tuple(pts[-1]), color, 2)
                        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
                        if self.config.output.draw_labels:
                            label = f"#{track_id} {class_name} {track.state} {speed:.1f} km/h"
                            cv2.putText(canvas, label, (int(x1), max(20, int(y1) - 7)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
                        if tickets:
                            cv2.putText(canvas, f"REVIEW: {tickets[-1]['type'].replace('_', ' ')}",
                                        (int(x1), min(height - 8, int(y2) + 24)),
                                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 255), 2)
                if writer:
                    writer.write(canvas)
                if frame_callback:
                    frame_callback(canvas, frame_no, time_s)
                if progress:
                    progress(frame_no, total_frames)
        finally:
            cap.release()
            if writer:
                writer.release()

        if writer:
            video_path = self._make_browser_video(encoded_video_path, video_path)

        summaries = [track.summary() for track in tracks.values()]
        self._write_csv(out_dir / f"{stem}_vehicles.csv", summaries)
        self._write_csv(out_dir / f"{stem}_crossings.csv", crossing_rows)
        self._write_csv(out_dir / f"{stem}_tickets.csv", ticket_rows)
        if self.config.output.save_frame_detections:
            self._write_csv(out_dir / f"{stem}_detections.csv", frame_rows)
        cv2.imwrite(str(out_dir / f"{stem}_paths.png"), path_image)
        state_counts = Counter(row["final_state"] for row in summaries)
        class_counts = Counter(row["class"] for row in summaries)
        report = {
            "source": video_source.public_name, "live_source": video_source.is_live,
            "frames": frame_no, "processed_frames": processed,
            "fps": fps, "vehicles": len(summaries), "classes": dict(class_counts),
            "states": dict(state_counts), "line_crossings": len(crossing_rows),
            "ticket_candidates": len(ticket_rows),
            "ticket_types": dict(ticket_detector.counts),
            "metric_calibration": self.calibration.is_metric,
            "runtime": self.runtime.__dict__, "elapsed_seconds": round(time.perf_counter() - started, 2),
        }
        (out_dir / f"{stem}_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        return {**report, "output_directory": str(out_dir), "video": str(video_path) if writer else None}

    @staticmethod
    def _make_browser_video(source: Path, destination: Path) -> Path:
        """Convert OpenCV's MPEG-4 output to browser-compatible H.264 when possible."""
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg:
            completed = subprocess.run(
                [
                    ffmpeg, "-y", "-loglevel", "error", "-i", str(source),
                    "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(destination),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode == 0 and destination.exists():
                source.unlink(missing_ok=True)
                return destination
        # Preserve a usable recording even on installations without FFmpeg.
        source.replace(destination)
        return destination

    def _draw_regions(self, canvas):
        if self.config.analytics.roi:
            cv2.polylines(canvas, [np.asarray(self.config.analytics.roi, np.int32)], True, (0, 255, 255), 2)
        for line in self.config.analytics.counting_lines:
            a, b = line["points"]
            cv2.line(canvas, tuple(a), tuple(b), (255, 255, 0), 2)
            cv2.putText(canvas, line.get("name", "count"), tuple(a), cv2.FONT_HERSHEY_SIMPLEX, .6, (255, 255, 0), 2)

    @staticmethod
    def _write_csv(path: Path, rows: list[dict]):
        if not rows:
            path.write_text("", encoding="utf-8")
            return
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)

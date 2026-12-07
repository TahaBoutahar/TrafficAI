from __future__ import annotations

import math

import cv2
import numpy as np


class RoadCalibration:
    """Maps image coordinates to a metric road plane when references exist."""

    def __init__(self, image_points=None, world_points=None, pixels_per_meter=100.0):
        self.pixels_per_meter = float(pixels_per_meter)
        self.matrix = None
        if image_points and world_points:
            if len(image_points) < 4 or len(image_points) != len(world_points):
                raise ValueError("Calibration needs at least four matching image/world points")
            self.matrix, _ = cv2.findHomography(
                np.asarray(image_points, dtype=np.float32),
                np.asarray(world_points, dtype=np.float32),
            )
            if self.matrix is None:
                raise ValueError("Could not calculate calibration homography")

    @property
    def is_metric(self) -> bool:
        return self.matrix is not None

    def map_point(self, point: tuple[float, float]) -> tuple[float, float]:
        if self.matrix is None:
            return point[0] / self.pixels_per_meter, point[1] / self.pixels_per_meter
        src = np.array([[[point[0], point[1]]]], dtype=np.float32)
        mapped = cv2.perspectiveTransform(src, self.matrix)[0, 0]
        return float(mapped[0]), float(mapped[1])

    def distance_m(self, a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.dist(self.map_point(a), self.map_point(b))

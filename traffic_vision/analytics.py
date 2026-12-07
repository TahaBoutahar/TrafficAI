from __future__ import annotations

import cv2
import numpy as np


def inside_roi(point: tuple[float, float], roi: list[list[int]]) -> bool:
    if not roi:
        return True
    polygon = np.asarray(roi, dtype=np.int32)
    return cv2.pointPolygonTest(polygon, point, False) >= 0


def _line_side(point, a, b) -> float:
    return (b[0] - a[0]) * (point[1] - a[1]) - (b[1] - a[1]) * (point[0] - a[0])


def update_line_crossings(track, point, lines, time_s) -> list[dict]:
    new_crossings = []
    for index, line in enumerate(lines):
        name = line.get("name", f"line_{index + 1}")
        a, b = line["points"]
        side = _line_side(point, a, b)
        old_side = track.line_sides.get(name)
        track.line_sides[name] = side
        if old_side is None or side == 0 or old_side == 0 or (side > 0) == (old_side > 0):
            continue
        direction = "A_to_B" if old_side < side else "B_to_A"
        event = {"line": name, "direction": direction, "time_s": round(time_s, 3)}
        track.crossings.append(event)
        new_crossings.append(event)
    return new_crossings


def color_for(track_id: int) -> tuple[int, int, int]:
    return (track_id * 37 % 200 + 55, track_id * 91 % 200 + 55, track_id * 173 % 200 + 55)

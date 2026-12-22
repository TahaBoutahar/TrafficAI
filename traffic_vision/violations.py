"""Violation candidates for the fixed 3x3 SUMO city, sampled every two seconds."""

import hashlib
import re
import sqlite3
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "traffic_vision/web"
STORE = ROOT / "outputs/city_reviews"
DEFAULT_RUN = "city_violations"
PRESETS = {
    "bologna": "Bologna, Italy",
    "cologne": "Cologne, Germany",
    "ingolstadt": "Ingolstadt, Germany",
    DEFAULT_RUN: "Mixed violations",
    "city_rush": "Rush hour",
    "city_normal": "Normal traffic",
    "violations": "Mixed violations · Original",
    "rush": "Rush hour · Original",
    "normal": "Normal traffic · Original",
}
KINDS = {"speeding": "Speeding", "red_light": "Red-light crossing"}
# FCD front bumper coordinates relative to city centre, positive y south.
CENTRES = (-240, 0, 240)
STOP_LINE = 7.2
START = 3599


def detect(frames):
    previous = {}
    flagged = set()
    cases = []
    for index, (_, cars) in enumerate(frames):
        t = 2 * index
        current = {}
        for car in cars:
            vehicle, x, y, speed, angle = car
            current[vehicle] = car
            old = previous.get(vehicle)
            if old is None:
                continue
            north_south = angle in (0, 180)
            direction = {180: "North", 0: "South", 270: "East", 90: "West"}.get(angle)
            if not direction:
                continue
            row = min(range(3), key=lambda n: abs(y - CENTRES[n]))
            col = min(range(3), key=lambda n: abs(x - CENTRES[n]))
            junction = 3 * row + col + 1
            kmh = round(speed * 3.6, 2)
            before = round(old[3] * 3.6, 2)
            if vehicle not in flagged and before > 55 and kmh > 55:
                flagged.add(vehicle)
                cases.append(
                    dict(
                        type="speeding",
                        id=vehicle,
                        time=t,
                        kmh=kmh,
                        previous=before,
                        limit=50,
                        junction=junction,
                        direction=direction,
                        status="review_required",
                    )
                )
            # All nine lights use the same 90 s plan (42 green, 3 yellow per axis).
            # Exclude ambiguous intervals touching a signal transition.
            phase = (START + t + (0 if north_south else 45)) % 90
            if phase < 47 or old[4] != angle:
                continue
            centre = CENTRES[row if north_south else col]
            sign = 1 if angle in (180, 90) else -1
            axis = 2 if north_south else 1
            prior = sign * (old[axis] - centre) + STOP_LINE
            after = sign * (car[axis] - centre) + STOP_LINE
            if prior < 0 and after > 0:
                cases.append(
                    dict(
                        type="red_light",
                        id=vehicle,
                        time=t,
                        kmh=kmh,
                        previous=before,
                        junction=junction,
                        direction=direction,
                        status="review_required",
                        before_line=round(-prior, 1),
                        past_line=round(after, 1),
                    )
                )
        previous = current
    return cases


def run_path(key):
    if key in PRESETS:
        return WEB / (key + ".gz")
    if re.fullmatch(r"[0-9a-f]{24}", key):
        return STORE / (key + ".gz")
    raise ValueError("Unknown simulation")


def save_run(content):
    key = hashlib.sha256(content).hexdigest()[:24]
    STORE.mkdir(parents=True, exist_ok=True)
    run_path(key).write_bytes(content)
    return key


def reviews(content, decision=None, directory=STORE):
    """Append-only local history. Identical vehicle IDs in different runs stay separate."""
    directory.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(content).hexdigest()
    with closing(sqlite3.connect(directory / "history.sqlite")) as db, db:
        db.execute(
            """CREATE TABLE IF NOT EXISTS reviews
                    (run TEXT, item INTEGER, outcome TEXT, reviewed_at TEXT DEFAULT CURRENT_TIMESTAMP)"""
        )
        if decision:
            item, outcome = decision
            if outcome not in ("Flagged", "Dismissed", "Pending"):
                raise ValueError("Invalid decision")
            db.execute(
                "INSERT INTO reviews(run,item,outcome) VALUES(?,?,?)",
                (key, item, outcome),
            )
        return dict(
            db.execute(
                "SELECT item,outcome FROM reviews WHERE run=? ORDER BY rowid", (key,)
            )
        )

"""Coordinate simulated traffic analytics, approach speed forecasts and CCTV review."""

import csv
from collections import deque
from pathlib import Path

import numpy as np


def checkpoint(root, name):
    root = Path(root)
    runs = sorted(root.glob(f"*/{name}"))
    path = runs[-1] if runs else root / name
    if not path.is_file():
        raise FileNotFoundError(f"Missing {name} under {root}")
    return path


def candidates(path):
    if path is None:
        return []
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames and not {"ticket_id", "type", "status"} <= set(
            reader.fieldnames
        ):
            raise ValueError("Expected a TrafficAI tickets CSV")
        return [row for row in reader if row["status"] == "review_required"]


class SpeedHistory:
    """Vehicle-second weighted approach speeds in consecutive 5-minute bins."""

    def __init__(self):
        self.history = deque(maxlen=12)
        self.count = np.zeros(4)
        self.total = np.zeros(4)

    def sample(self, connection):
        edge = connection.edge
        for i, direction in enumerate("NSEW"):
            key = direction + "in"
            n = edge.getLastStepVehicleNumber(key)
            if n:
                self.add(i, n, edge.getLastStepMeanSpeed(key))
        if connection.simulation.getTime() % 300 == 0:
            self.finish_bin()

    def add(self, index, count, mean_speed):
        self.count[index] += count
        self.total[index] += count * mean_speed

    def finish_bin(self):
        if self.count.min() > 0:
            self.history.append(self.total / self.count * 2.236936)
        else:
            self.history.clear()
        self.count.fill(0)
        self.total.fill(0)

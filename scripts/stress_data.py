"""Independent randomized SUMO runs for violation training and evaluation."""

import json
import random
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from traffic_vision.city import simulate

ROOT = Path("outputs/stress_violations")
SPLIT = dict(
    train=list(range(910, 926)),
    validation=list(range(930, 934)),
    test=list(range(940, 948)),
)


def generate(seed):
    rng = random.Random(seed)
    test = seed in SPLIT["test"]
    params = dict(
        spacing=rng.choice([225, 275, 345] if test else [235, 240, 260, 300, 320]),
        limit=rng.choice([35, 45, 55, 65] if test else [30, 40, 50, 60, 70]),
        signals={
            f"J{i}": (rng.randint(20, 60), rng.randint(20, 60), rng.randrange(40))
            for i in range(9)
        },
        volume=rng.randint(55, 135),
        fast=rng.randint(6, 25),
        red=rng.randint(12, 30),
        duration=rng.choice([0, 120]),
    )
    folder = ROOT / str(seed)
    simulate(
        folder, seed, training=True, record=True, violation_training=True, **params
    )
    (folder / "settings.json").write_text(json.dumps(params))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(generate, sum(SPLIT.values(), [])))

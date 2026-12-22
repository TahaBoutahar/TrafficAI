"""Independent SUMO runs for training and checking the event classifiers."""

from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from traffic_vision.city import simulate

ROOT = Path("outputs/violation_data")
SEEDS = list(range(801, 809))


def generate(seed):
    if seed == 42:
        simulate(
            ROOT / "demo", seed, volume=94, duration=120, fast=12, record=True, red=18
        )
    else:
        simulate(
            ROOT / str(seed),
            seed,
            volume=70 + seed % 5 * 7,
            duration=0,
            fast=8 + seed % 6,
            training=True,
            record=True,
            red=12 + seed % 10,
            violation_training=True,
        )
    print("Completed", seed, flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(generate, [42, *SEEDS]))

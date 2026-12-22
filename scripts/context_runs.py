"""Separate SUMO recordings for context-aware traffic analysis."""

from concurrent.futures import ThreadPoolExecutor
from scripts.network_runs import NETWORKS, ROOT, run

CONTEXT = ROOT / "context"
TRAIN = list(range(801, 809))
VALID = [901, 902]
TEST = list(range(1001, 1007))
DEMO = 401


def generate(task):
    run(task, context_root=CONTEXT)


if __name__ == "__main__":
    with ThreadPoolExecutor(5) as pool:
        list(
            pool.map(
                generate,
                [
                    (city, seed)
                    for seed in [DEMO] + TRAIN + VALID + TEST
                    for city in ("cologne", "ingolstadt", "bologna")
                ],
            )
        )

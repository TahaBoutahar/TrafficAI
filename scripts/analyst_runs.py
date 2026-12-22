"""Additional SUMO speed-only runs for the extended analyst comparison."""

from concurrent.futures import ThreadPoolExecutor
import numpy as np
from scripts.network_runs import ROOT, NETWORKS, run
from scripts.network_samples import network, series

EXTRA_TRAIN = list(range(501, 509))
EXTRA_VAL = [601, 602, 603]
FRESH = list(range(701, 707))


def build(task):
    city, seed = task
    folder = ROOT / city / str(seed)
    if (folder / "speeds.npy").exists():
        return
    run(task, speeds_only=True)
    _, sites, edges = network(city)
    x = series(folder, sites, edges)
    assert len(x) > 0
    np.save(folder / "speeds.npy", x)


if __name__ == "__main__":
    tasks = [("cologne", s) for s in EXTRA_TRAIN + EXTRA_VAL] + [
        (city, s) for s in FRESH for city in NETWORKS
    ]
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(build, tasks))

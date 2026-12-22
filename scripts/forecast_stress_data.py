"""Three-hour city scenarios. Noise affects inputs only, never forecast targets."""

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import numpy as np
from traffic_vision.city import simulate

ROOT = Path("outputs/forecast_stress")
SPLIT = dict(
    train=list(range(3210, 3226)),
    validation=list(range(3230, 3234)),
    test=list(range(3240, 3248)),
)


def generate(seed):
    folder = ROOT / str(seed)
    rng = random.Random(seed)
    test = seed in SPLIT["test"]
    params = dict(
        spacing=rng.choice([225, 275, 345] if test else [235, 240, 260, 300, 320]),
        limit=rng.choice([35, 45, 55, 65] if test else [30, 40, 50, 60, 70]),
        signals={
            f"J{i}": (rng.randint(20, 60), rng.randint(20, 60), rng.randrange(40))
            for i in range(9)
        },
        volume=rng.randint(65, 125),
        fast=rng.randint(6, 25),
        red=rng.randint(4, 24),
        duration=rng.choice([0, 120, 120]),
        training=True,
        forecast_seconds=10800,
    )
    x, _, blocks = simulate(folder, seed, **params)
    bins = x.reshape(-1, 10, 36, 5)
    w = bins[:, :, :, 1]
    clean = ((w * bins[:, :, :, 0]).sum(1) / w.sum(1).clip(min=1e-6) * 14 * 2.236936).T
    # Empty intervals have no ground truth. Exclude those targets, carry only past inputs.
    valid = w.sum(1).T > 0
    g = np.random.default_rng(seed + 50000)
    sigma = rng.uniform(0.6, 2.8)
    loss = rng.uniform(0.04, 0.16)
    faults = g.random(clean.shape) < 0.07
    noisy = np.clip(
        clean + g.normal(0, sigma, clean.shape) + faults * g.normal(0, 9, clean.shape),
        0,
        55,
    )
    missing = (g.random(clean.shape) < loss) | ~valid
    for a, mask in [(noisy, missing), (clean, ~valid)]:
        for t in range(a.shape[1]):
            a[mask[:, t], t] = a[mask[:, t], t - 1] if t else 0
    np.savez(
        folder / "speeds.npz",
        clean=clean,
        noisy=noisy.astype("float32"),
        valid=valid,
        missing=missing,
    )
    (folder / "settings.json").write_text(
        json.dumps(
            dict(params=params, incidents=len(blocks), sigma_mph=sigma, drop=loss),
            indent=2,
        )
    )
    print(seed, len(blocks), clean.mean(), valid.mean(), flush=True)


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(generate, sum(SPLIT.values(), [])))
